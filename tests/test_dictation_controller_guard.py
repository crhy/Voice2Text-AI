from __future__ import annotations

import threading
import time

import pytest

from voice2text import dictation as d

LOUD_PCM = b"\x00\x10" * 2000  # 4000 bytes of loud PCM
QUIET_PCM = b"\x00\x00" * 2000


class FakeWhisper:
    def __init__(self, result: str | None = "dictated", error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[bytes, str]] = []

    def transcribe(self, segment: bytes, language: str) -> str | None:
        self.calls.append((segment, language))
        if self.error is not None:
            raise self.error
        return self.result


def make_controller(whisper: FakeWhisper | None = None, **kwargs) -> tuple[d.DictationController, dict]:
    events: dict[str, list] = {"texts": [], "statuses": [], "auto_stops": [], "errors": []}
    controller = d.DictationController(
        whisper or FakeWhisper(),
        language=kwargs.get("language", "en"),
        threshold=kwargs.get("threshold", 500),
        silence_ms=kwargs.get("silence_ms", 50),
        max_segment_seconds=kwargs.get("max_segment_seconds", 5.0),
        on_text=events["texts"].append,
        on_status=events["statuses"].append,
        on_auto_stop=lambda: events["auto_stops"].append(True),
        on_error=events["errors"].append,
    )
    return controller, events


def test_controller_shape_constants_and_queue() -> None:
    controller, _ = make_controller()
    assert d.DictationController.IDLE_TIMEOUT_SECONDS == 15.0
    assert controller.IDLE_TIMEOUT_SECONDS == 15.0
    assert controller.queue.maxsize == 80
    assert isinstance(controller.stop_event, threading.Event)
    assert not controller.stop_event.is_set()
    assert controller.thread is None


def test_feed_is_a_noop_after_stop_event_is_set() -> None:
    controller, _ = make_controller()
    controller.stop_event.set()
    controller.feed(LOUD_PCM, 1000.0)
    assert controller.queue.qsize() == 0


def test_feed_overflow_drops_oldest_and_stays_bounded() -> None:
    controller, _ = make_controller()
    for i in range(200):
        controller.feed(QUIET_PCM, float(i))
    assert controller.queue.qsize() <= 80
    kept = [controller.queue.get_nowait() for _ in range(controller.queue.qsize())]
    assert kept[0][1] == 120.0  # the 120 oldest items were dropped
    assert kept[-1][1] == 199.0  # the newest item survives


def test_stop_sets_event_and_queues_sentinel() -> None:
    controller, _ = make_controller()
    controller.stop()
    assert controller.stop_event.is_set()
    assert controller.queue.get_nowait() is None


def test_stop_swallows_queue_full() -> None:
    controller, _ = make_controller()
    for _ in range(80):
        controller.feed(QUIET_PCM, 0.0)
    assert controller.queue.qsize() == 80
    controller.stop()  # the sentinel put would hit queue.Full; must not raise
    assert controller.stop_event.is_set()


def test_flush_empty_segment_emits_no_status() -> None:
    controller, events = make_controller()
    controller._flush(b"")
    assert events["statuses"] == []
    assert events["texts"] == []
    assert events["errors"] == []


def test_flush_nonempty_routes_transcription_to_callbacks() -> None:
    whisper = FakeWhisper("hello world")
    controller, events = make_controller(whisper)
    controller._flush(b"\x01\x02" * 10)
    assert events["statuses"] == ["Transcribing…"]
    assert events["texts"] == ["hello world"]
    assert whisper.calls == [(b"\x01\x02" * 10, "en")]
    assert events["errors"] == []


def test_flush_falsy_transcription_emits_no_text() -> None:
    controller, events = make_controller(FakeWhisper(""))
    controller._flush(b"\x03\x04" * 10)
    assert events["statuses"] == ["Transcribing…"]
    assert events["texts"] == []
    assert events["errors"] == []


def test_flush_transcribe_failure_routes_error_not_raise() -> None:
    controller, events = make_controller(FakeWhisper(error=ValueError("model down")))
    controller._flush(b"\x05\x06" * 10)  # the worker boundary must not re-raise
    assert events["statuses"] == ["Transcribing…"]
    assert events["errors"] == ["model down"]
    assert events["texts"] == []


def test_on_idle_timeout_reports_status_and_auto_stops() -> None:
    controller, events = make_controller()
    controller._on_idle_timeout()
    assert events["statuses"] == ["No speech detected; dictation stopped."]
    assert events["auto_stops"] == [True]


def test_start_feed_stop_worker_loop_flushes_segment() -> None:
    whisper = FakeWhisper("dictated text")
    controller, events = make_controller(whisper, silence_ms=50)
    for _ in range(6):  # 0.75 s of loud PCM, above the min-content floor
        controller.feed(LOUD_PCM, 1000.0)
    for _ in range(4):  # a silence gap of quiet PCM below the threshold
        controller.feed(QUIET_PCM, 0.0)
    controller.stop_event.set()  # start() must clear this before the worker runs
    controller.start()
    assert not controller.stop_event.is_set()  # start clears it
    assert controller.thread is not None
    assert controller.thread.daemon

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not events["texts"]:
        time.sleep(0.05)
    controller.stop()
    controller.thread.join(timeout=2)
    assert not controller.thread.is_alive()

    assert "Transcribing…" in events["statuses"]
    assert events["texts"] == ["dictated text"]
    assert events["errors"] == []
    assert whisper.calls and whisper.calls[0][1] == "en"


def test_worker_loop_idle_timeout_auto_stops() -> None:
    controller, events = make_controller(silence_ms=50)
    controller.IDLE_TIMEOUT_SECONDS = 0.3  # instance override: never sleep on the real 15 s timer
    controller.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not events["auto_stops"]:
        time.sleep(0.05)
    controller.stop()
    controller.thread.join(timeout=2)
    assert not controller.thread.is_alive()
    assert events["statuses"] == ["No speech detected; dictation stopped."]
    assert events["auto_stops"] == [True]
    assert events["texts"] == []


if __name__ == "__main__":
    pytest.main([__file__])
