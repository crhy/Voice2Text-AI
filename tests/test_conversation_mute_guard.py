from __future__ import annotations

import pytest

from voice2text.conversation import ConversationController


class FakeWhisper:
    """ConversationController.__init__ only stores its whisper objects; none
    of the guarded paths may call into them (no transcription loop runs)."""

    def transcribe(self, segment: bytes, language: str) -> str:
        raise AssertionError("transcribe must not run in offline mute guards")


def make_controller(**overrides) -> ConversationController:
    kwargs: dict = {
        "wake_whisper": FakeWhisper(),
        "prompt_whisper": FakeWhisper(),
        "language": "en",
        "wake_word": "computer",
        "threshold": 500,
        "silence_ms": 500,
        "max_segment_seconds": 10.0,
        "on_woken": lambda: None,
        "on_prompt": lambda _text: None,
        "on_status": lambda _text: None,
        "on_error": lambda _text: None,
    }
    kwargs.update(overrides)
    return ConversationController(**kwargs)


def test_fresh_controller_starts_unmuted_and_unarmed() -> None:
    controller = make_controller()
    assert controller.muted is False
    assert controller.waiting_for_prompt is False
    assert not controller.stop_event.is_set()
    assert controller.thread is None
    assert controller.queue.maxsize == 80


def test_mute_then_unmute_flips_muted() -> None:
    controller = make_controller()
    controller.mute()
    assert controller.muted is True
    controller.unmute()
    assert controller.muted is False


def test_mute_twice_stays_muted() -> None:
    controller = make_controller()
    controller.mute()
    controller.mute()
    assert controller.muted is True


def test_unmute_repeats_and_unmute_before_mute_stay_unmuted() -> None:
    controller = make_controller()
    controller.unmute()  # unmute first: nothing to unmute, stays unmuted
    assert controller.muted is False
    controller.mute()
    controller.unmute()
    controller.unmute()
    assert controller.muted is False


def test_arm_prompt_skips_the_wake_word() -> None:
    controller = make_controller()
    assert controller.waiting_for_prompt is False
    controller.arm_prompt()
    assert controller.waiting_for_prompt is True


def test_stop_sets_event_clears_prompt_and_puts_sentinel() -> None:
    controller = make_controller()
    controller.arm_prompt()
    controller.stop()
    assert controller.stop_event.is_set()
    assert controller.waiting_for_prompt is False
    assert controller.queue.get_nowait() is None


def test_stop_swallows_queue_full_when_sending_sentinel() -> None:
    controller = make_controller()
    for _ in range(controller.queue.maxsize):
        controller.queue.put_nowait((b"\x00\x00", 0.0))
    controller.stop()  # the sentinel put now hits queue.Full: must not raise
    assert controller.stop_event.is_set()
    assert controller.queue.qsize() == controller.queue.maxsize


if __name__ == "__main__":
    pytest.main([__file__])
