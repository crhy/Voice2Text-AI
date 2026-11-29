from __future__ import annotations

import sys
import types

import numpy as np

import voice2text.transcription as transcription
from voice2text.transcription import TranscriptionError, WhisperService, _cuda_compute_usable


def _fake_faster_whisper(monkeypatch, model_factory):
    """Install a stub faster_whisper module so _load's `from faster_whisper import WhisperModel`
    resolves to model_factory without ever touching the network, a GPU, or a real model."""
    module = types.ModuleType("faster_whisper")
    module.WhisperModel = model_factory
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return module


class _Segment:
    def __init__(self, text: str) -> None:
        self.text = text


class _RecordingModel:
    """Fake model whose transcribe() records the audio array and kwargs, then replips segments."""

    def __init__(self, texts) -> None:
        self._texts = texts
        self.audio = None
        self.kwargs = None
        self.args = None

    def transcribe(self, audio, **kwargs):
        self.audio = audio
        self.args = audio
        self.kwargs = kwargs
        return [_Segment(t) for t in self._texts], None


# --------------------------------------------------------------------------- (a)
def test_cuda_compute_usable_forced_true(monkeypatch) -> None:
    monkeypatch.setenv("VOICE2TEXT_FORCE_CUDA", "1")

    def boom(*_args, **_kwargs):
        raise AssertionError("CDLL must not be consulted when FORCE_CUDA=1")

    monkeypatch.setattr(transcription.ctypes, "CDLL", boom)
    assert _cuda_compute_usable() is True


def test_cuda_compute_usable_false_when_a_library_raises_oserror(monkeypatch) -> None:
    monkeypatch.delenv("VOICE2TEXT_FORCE_CUDA", raising=False)
    calls = []

    def fake_cdll(name):
        calls.append(name)
        raise OSError(f"cannot load {name}")

    monkeypatch.setattr(transcription.ctypes, "CDLL", fake_cdll)
    assert _cuda_compute_usable() is False
    # The very first compute library failing short-circuits to False.
    assert calls == ["libcublas.so.12"]


def test_cuda_compute_usable_true_when_both_libraries_load(monkeypatch) -> None:
    monkeypatch.delenv("VOICE2TEXT_FORCE_CUDA", raising=False)
    loaded = []

    def fake_cdll(name):
        loaded.append(name)
        return object()

    monkeypatch.setattr(transcription.ctypes, "CDLL", fake_cdll)
    assert _cuda_compute_usable() is True
    assert loaded == ["libcublas.so.12", "libcudart.so.12"]


# --------------------------------------------------------------------------- (b)
def test_transcribe_empty_bytes_returns_empty_string() -> None:
    service = WhisperService()
    assert service.transcribe(b"") == ""


def test_transcribe_without_model_raises_loading_error() -> None:
    service = WhisperService()
    assert service.ready is False
    try:
        service.transcribe(b"\x00\x40")
    except TranscriptionError as exc:
        assert "not finished loading" in str(exc)
    else:
        raise AssertionError("expected TranscriptionError")


# --------------------------------------------------------------------------- (c)
def test_transcribe_decodes_pcm_and_passes_vad_parameters() -> None:
    service = WhisperService()
    model = _RecordingModel([" hello ", "world", "   ", ""])
    service._model = model

    # Two little-endian int16 samples: 0x4000 -> 0.5, 0xC000 (=-16384) -> -0.5.
    result = service.transcribe(b"\x00\x40\x00\xc0", language="en")

    assert model.audio is not None
    assert model.audio.dtype == np.float32
    np.testing.assert_allclose(model.audio, [0.5, -0.5])
    assert model.kwargs["vad_filter"] is True
    assert model.kwargs["vad_parameters"] == {"min_silence_duration_ms": 350}
    assert model.kwargs["language"] == "en"
    # Blank/whitespace-only segments are dropped; the rest are stripped and joined.
    assert result == "hello world"


def test_transcribe_language_defaults_to_en() -> None:
    service = WhisperService()
    model = _RecordingModel(["ok"])
    service._model = model
    assert service.transcribe(b"\x00\x01") == "ok"
    assert model.kwargs["language"] == "en"


# --------------------------------------------------------------------------- (d)
def test_stale_generation_publishes_no_model_and_fires_no_callback(monkeypatch) -> None:
    seen = {}

    def make_model(*_args, **_kwargs):
        return object()

    _fake_faster_whisper(monkeypatch, make_model)
    monkeypatch.setattr(transcription, "_cuda_compute_usable", lambda: False)
    monkeypatch.delenv("VOICE2TEXT_DEVICE", raising=False)

    def on_ready(model_name, backend):
        seen["ready"] = (model_name, backend)

    def on_error(message):
        seen["error"] = message

    service = WhisperService()
    # Mirrors load_async's bookkeeping after two requests: generation 2 is current, 1 is superseded.
    service._load_generation = 2
    service._load("model-a", 1, on_ready, on_error)

    assert service._model is None
    assert service.model_name == ""
    assert "ready" not in seen
    assert "error" not in seen


def test_current_generation_publishes_model_and_reports_cpu_backend(monkeypatch) -> None:
    sentinel = object()
    _fake_faster_whisper(monkeypatch, lambda *_args, **_kwargs: sentinel)
    monkeypatch.setattr(transcription, "_cuda_compute_usable", lambda: False)
    monkeypatch.delenv("VOICE2TEXT_DEVICE", raising=False)

    seen = {}
    service = WhisperService()
    service._load_generation = 2
    service._load("model-a", 2, lambda name, backend: seen.update(ready=(name, backend)),
                  lambda message: seen.update(error=message))

    assert service._model is sentinel
    assert service.model_name == "model-a"
    assert service.ready is True
    assert seen.get("ready") == ("model-a", "cpu/int8")
    assert "error" not in seen


# --------------------------------------------------------------------------- (e)
def test_cpu_threads_clamped_to_range(monkeypatch) -> None:
    captured = []

    def make_model(*_args, **kwargs):
        captured.append(kwargs["cpu_threads"])
        return object()

    _fake_faster_whisper(monkeypatch, make_model)
    monkeypatch.setattr(transcription, "_cuda_compute_usable", lambda: False)
    monkeypatch.delenv("VOICE2TEXT_DEVICE", raising=False)

    expected = {}
    for affinity_size in (1, 4, 64):
        monkeypatch.setattr(transcription.os, "sched_getaffinity",
                            lambda *_args, _n=affinity_size: list(range(_n)))
        service = WhisperService()
        service._load_generation = 1
        service._load("model-a", 1, lambda *_a: None, lambda *_a: None)
        expected[affinity_size] = captured[-1]

    assert expected == {1: 1, 4: 4, 64: 8}


# --------------------------------------------------------------------------- (f)
def test_all_attempts_failing_raises_transcription_error_with_last_error(monkeypatch) -> None:
    attempts = {"n": 0}

    def make_model(model_name, *, device, compute_type, cpu_threads):
        attempts["n"] += 1
        raise ValueError(f"{device}-fail")

    _fake_faster_whisper(monkeypatch, make_model)
    # Force cuda availability so two attempts (cuda then cpu) run; the last one's error wins.
    monkeypatch.setattr(transcription, "_cuda_compute_usable", lambda: True)
    monkeypatch.delenv("VOICE2TEXT_DEVICE", raising=False)

    seen = {}
    service = WhisperService()
    service._load_generation = 1
    service._load("model-a", 1, lambda *a: seen.update(ready=True),
                  lambda message: seen.update(error=message))

    assert attempts["n"] == 2  # cuda and cpu both attempted
    assert service._model is None
    assert service.ready is False
    assert "ready" not in seen
    assert seen.get("error") == "cpu-fail"  # the LAST error, not the first
    assert "cuda-fail" not in seen.get("error", "")
