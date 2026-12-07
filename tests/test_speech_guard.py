from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
import threading
import types

import pytest

import voice2text.speech as speech  # calls gi.require_version("Gst", "1.0")

from gi.repository import Gst  # noqa: E402


# --------------------------------------------------------------------- helpers
def _stub_idle_add(monkeypatch) -> None:
    """GLib.idle_add defers to a main loop in production; run the callback synchronously."""

    def idle_add(func, *args):
        func(*args)
        return True

    monkeypatch.setattr(speech.GLib, "idle_add", idle_add)


def _fake_tts(monkeypatch, messages):
    """Replace speech.edge_tts with a Communicate stub that records ctor args
    and streams the canned edge-tts messages (edge_tts is None in this env)."""
    captured = {}

    class FakeCommunicate:
        def __init__(self, text, voice, rate):
            captured.update(text=text, voice=voice, rate=rate)

        def stream(self):
            async def _generate():
                for message in messages:
                    yield message

            return _generate()

    monkeypatch.setattr(speech, "edge_tts", types.SimpleNamespace(Communicate=FakeCommunicate))
    return captured


class _FakeAppsrc:
    """Records every emit() name and keeps the buffers pushed with push-buffer."""

    def __init__(self) -> None:
        self.emitted: list[str] = []
        self.buffers: list[Gst.Buffer] = []

    def emit(self, signal, *args):
        self.emitted.append(signal)
        if signal == "push-buffer":
            self.buffers.append(args[0])
        return Gst.FlowReturn.OK


def _buffer_data(buffer: Gst.Buffer) -> bytes:
    ok, info = buffer.map(Gst.MapFlags.READ)
    assert ok
    data = bytes(info.data)
    buffer.unmap(info)
    return data


class _FakePipeline:
    """playbin/appsrc stand-in: records set_state() calls instead of touching real media."""

    def __init__(self) -> None:
        self.states: list[Gst.State] = []

    def set_state(self, state):
        self.states.append(state)
        return Gst.StateChangeReturn.SUCCESS


def _service() -> speech.SpeechService:
    return speech.SpeechService()


# --------------------------------------------------------------------------- (a)
# rate -> edge-tts percent mapping and the default voice, pinned across the task's rates.
@pytest.mark.parametrize(
    ("rate", "percent"),
    [(180, "+0%"), (240, "+25%"), (300, "+50%"), (0, "-50%"), (120, "-25%")],
)
def test_rate_maps_to_edge_tts_percent_and_default_voice(monkeypatch, rate, percent) -> None:
    captured = _fake_tts(monkeypatch, [{"type": "audio", "data": b"chunk"}])
    service = _service()
    appsrc = _FakeAppsrc()
    service.appsrc = appsrc

    asyncio.run(
        service._push_natural_audio("hello", rate, "", appsrc, service.cancel_event, lambda: None)
    )

    assert captured["text"] == "hello"
    assert captured["rate"] == percent
    assert captured["voice"] == "en-US-AriaNeural"


def test_explicit_voice_is_passed_through(monkeypatch) -> None:
    captured = _fake_tts(monkeypatch, [{"type": "audio", "data": b"chunk"}])
    service = _service()
    appsrc = _FakeAppsrc()
    service.appsrc = appsrc

    asyncio.run(
        service._push_natural_audio(
            "hi", 200, "en-GB-SoniaNeural", appsrc, service.cancel_event, lambda: None
        )
    )

    assert captured["voice"] == "en-GB-SoniaNeural"


def test_only_nonempty_audio_messages_are_pushed(monkeypatch) -> None:
    _fake_tts(
        monkeypatch,
        [
            {"type": "text", "text": "word boundary"},
            {"type": "audio", "data": b""},
            {"type": "audio"},
            {"type": "audio", "data": b"aa"},
            {"type": "audio", "data": b"bb"},
        ],
    )
    service = _service()
    appsrc = _FakeAppsrc()
    service.appsrc = appsrc
    first_audio: list[int] = []

    asyncio.run(
        service._push_natural_audio(
            "hi", 180, "", appsrc, service.cancel_event, lambda: first_audio.append(1)
        )
    )

    assert [_buffer_data(buffer) for buffer in appsrc.buffers] == [b"aa", b"bb"]
    assert appsrc.emitted.count("push-buffer") == 2
    assert first_audio == [1]  # on_first_audio fires exactly once
    assert appsrc.emitted.count("end-of-stream") == 1


# --------------------------------------------------------------------------- (b)
# One-shot callback guards: started/done/error each fire at most once per speak().
def test_started_fires_exactly_once() -> None:
    service = _service()
    started: list[int] = []
    service._on_started = lambda: started.append(1)

    assert service._emit_started_for(service.cancel_event) is False
    assert service._emit_started_for(service.cancel_event) is False
    assert started == [1]


def test_error_fires_exactly_once_and_later_eos_is_dropped() -> None:
    service = _service()
    errors: list[str] = []
    done: list[int] = []
    service._on_error = lambda message: errors.append(message)
    service._on_done = lambda: done.append(1)

    service._emit_error_for("boom", service.cancel_event)
    service._emit_error_for("again", service.cancel_event)
    assert errors == ["boom"]
    assert service._finished is True

    # A late EOS after the error report must not fire on_done as well.
    service._on_eos(None, None, service.cancel_event)
    assert done == []


def test_done_fires_exactly_once_and_later_error_is_dropped() -> None:
    service = _service()
    errors: list[str] = []
    done: list[int] = []
    service._on_error = lambda message: errors.append(message)
    service._on_done = lambda: done.append(1)

    service._on_eos(None, None, service.cancel_event)
    service._on_eos(None, None, service.cancel_event)
    assert done == [1]
    assert service._finished is True

    # A late bus error after completion must not fire on_error as well.
    assert service._emit_error_for("boom", service.cancel_event) is False
    assert errors == []


def test_stale_or_finished_cancel_event_suppresses_all_callbacks() -> None:
    service = _service()
    fired: list[str] = []
    service._on_started = lambda: fired.append("started")
    service._on_done = lambda: fired.append("done")
    service._on_error = lambda message: fired.append("error")

    # A superseded speak()'s event: not service.cancel_event.
    superseded = threading.Event()
    assert service._emit_started_for(superseded) is False
    assert service._emit_error_for("x", superseded) is False
    service._on_eos(None, None, superseded)

    # A stale event after stop(): same object, but set.
    service.stop()
    assert service.cancel_event.is_set()
    assert service._emit_started_for(service.cancel_event) is False
    assert service._emit_error_for("x", service.cancel_event) is False
    service._on_eos(None, None, service.cancel_event)

    assert fired == []


def test_emit_error_for_sets_finished_and_tears_down_media() -> None:
    service = _service()
    pipeline = _FakePipeline()
    service.pipeline = pipeline
    handle = tempfile.NamedTemporaryFile(prefix="v2t-guard-", suffix=".wav", delete=False)
    handle.close()
    service.temp_path = handle.name
    errors: list[str] = []
    service._on_error = lambda message: errors.append(message)

    assert service._emit_error_for("boom", service.cancel_event) is False

    assert service._finished is True
    assert pipeline.states == [Gst.State.NULL]
    assert service.pipeline is None
    assert service.temp_path is None
    assert not os.path.exists(handle.name)
    assert errors == ["boom"]


# --------------------------------------------------------------------------- (c)
# The eSpeak NG offline fallback routes both failures through idle_add to on_error.
def test_offline_filenotfound_reports_espeak_missing(monkeypatch) -> None:
    _stub_idle_add(monkeypatch)

    def boom(*_args, **_kwargs):
        raise FileNotFoundError("espeak-ng")

    monkeypatch.setattr(speech.subprocess, "run", boom)
    service = _service()
    errors: list[str] = []
    service._on_error = lambda message: errors.append(message)

    service._synthesize_offline("hi", 180, service.cancel_event, "network down")

    assert errors == ["Natural voice failed (network down); eSpeak NG is not installed."]
    assert service._finished is True


def test_offline_calledprocess_error_truncates_stderr_to_200(monkeypatch) -> None:
    _stub_idle_add(monkeypatch)

    def boom(*_args, **_kwargs):
        raise subprocess.CalledProcessError(2, ["espeak-ng"], stderr=b"X" * 500)

    monkeypatch.setattr(speech.subprocess, "run", boom)
    service = _service()
    errors: list[str] = []
    service._on_error = lambda message: errors.append(message)

    service._synthesize_offline("hi", 180, service.cancel_event, "network down")

    assert errors == [
        f"Natural voice failed (network down); offline speech failed: {'X' * 200}"
    ]
    assert "X" * 201 not in errors[0]
