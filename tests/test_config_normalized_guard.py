"""Offline guards for Settings.normalized() in voice2text/config.py.

No branch of tests/ ever referenced `normalized` directly; tests/test_config.py
only guards ConfigStore load/save/defaults. config.py is stdlib-only and
imports offline (no GTK, no network), so everything here runs with no GUI.
Every asserted value is what the code measures at this tip (probes re-run in
the task notes); config.py is NOT edited to match a new expectation.
"""

from __future__ import annotations

import pytest

from voice2text.config import Settings

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


def norm(**kwargs) -> Settings:
    return Settings(**kwargs).normalized()


def test_tts_rate_clamps_low_and_high_sides() -> None:
    assert norm(tts_rate=40).tts_rate == 80  # low side clamps to 80
    assert norm(tts_rate=0).tts_rate == 80
    assert norm(tts_rate=400).tts_rate == 350  # high side clamps to 350
    assert norm(tts_rate=80).tts_rate == 80  # boundaries stay
    assert norm(tts_rate=350).tts_rate == 350
    assert norm(tts_rate=180).tts_rate == 180  # in-range kept


def test_tts_rate_coerces_numeric_string_via_int() -> None:
    assert norm(tts_rate="120", ollama_url="", wake_word="computer").tts_rate == 120


def test_silence_ms_clamps_low_and_high_sides() -> None:
    assert norm(silence_ms=100).silence_ms == 300  # low side clamps to 300
    assert norm(silence_ms=9999).silence_ms == 4000  # high side clamps to 4000
    assert norm(silence_ms=300).silence_ms == 300  # boundaries stay
    assert norm(silence_ms=4000).silence_ms == 4000
    assert norm(silence_ms=900).silence_ms == 900  # in-range kept


def test_voice_threshold_clamps_low_and_high_sides() -> None:
    assert norm(voice_threshold=10).voice_threshold == 50  # low side clamps to 50
    assert norm(voice_threshold=9999).voice_threshold == 5000  # high side to 5000
    assert norm(voice_threshold=50).voice_threshold == 50  # boundaries stay
    assert norm(voice_threshold=5000).voice_threshold == 5000
    assert norm(voice_threshold=450).voice_threshold == 450  # in-range kept


def test_max_segment_seconds_clamps_low_and_high_sides() -> None:
    assert norm(max_segment_seconds=1.0).max_segment_seconds == 2.0  # low side to 2.0
    assert norm(max_segment_seconds=99.0).max_segment_seconds == 20.0  # high side to 20.0
    assert norm(max_segment_seconds=2.0).max_segment_seconds == 2.0  # boundaries stay
    assert norm(max_segment_seconds=20.0).max_segment_seconds == 20.0
    assert norm(max_segment_seconds=6.0).max_segment_seconds == 6.0  # in-range kept
    assert isinstance(norm(max_segment_seconds=1).max_segment_seconds, float)


def test_appearance_invalid_value_falls_back_to_system() -> None:
    assert norm(appearance="pink").appearance == "system"
    assert norm(appearance="sepia").appearance == "system"


def test_appearance_valid_values_are_kept() -> None:
    for value in ("system", "light", "dark"):
        assert norm(appearance=value).appearance == value


def test_tts_voice_empty_falls_back_and_value_is_stripped() -> None:
    assert norm(tts_voice="").tts_voice == "en-US-AriaNeural"  # empty -> default
    assert norm(tts_voice=" de ").tts_voice == "de"  # stripped, kept
    # the default-or fires BEFORE strip: "  " is truthy, so strip leaves "" (pinned)
    assert norm(tts_voice=" ").tts_voice == ""


def test_language_strips_then_truncates_to_16_without_final_or() -> None:
    assert norm(language="  fr  ").language == "fr"  # strip only, no truncation needed
    assert norm(language="x" * 20).language == "x" * 16  # [:16] truncation
    assert len(norm(language="x" * 20).language) == 16
    assert norm(language="").language == "en"  # empty -> or-default
    # NO final `or` (unlike wake_word): all-blank strips to "" and STAYS ""
    assert norm(language=" ").language == ""


def test_wake_word_strips_then_final_or_gives_default_and_truncates_to_32() -> None:
    assert norm(wake_word=" computer ").wake_word == "computer"  # stripped
    assert norm(wake_word="").wake_word == "computer"  # empty -> or-default
    # all-blank: truthy so or-default skips, strip gives "", final `or` -> default
    assert norm(wake_word=" " * 5).wake_word == "computer"
    assert norm(wake_word="  " + "a" * 40 + "  ").wake_word == "a" * 32  # [:32] after strip
    assert norm(wake_word="b" * 32).wake_word == "b" * 32  # exactly 32 kept


def test_ollama_url_rstrips_slashes_then_or_default() -> None:
    assert norm(ollama_url="http://x/").ollama_url == "http://x"  # trailing "/" trimmed
    assert norm(ollama_url="http://x/a/").ollama_url == "http://x/a"  # only trailing "/"
    assert norm(ollama_url="/").ollama_url == DEFAULT_OLLAMA_URL  # "/" -> "" -> default
    assert norm(ollama_url="").ollama_url == DEFAULT_OLLAMA_URL  # empty -> default
    assert norm(ollama_url=DEFAULT_OLLAMA_URL).ollama_url == DEFAULT_OLLAMA_URL


def test_normalized_mutates_in_place_and_returns_the_same_object() -> None:
    settings = Settings(tts_rate=40, appearance="pink")
    returned = settings.normalized()
    assert returned is settings  # returns self, not a copy
    assert settings.tts_rate == 80  # mutated in place
    assert settings.appearance == "system"


def test_defaults_survive_normalization() -> None:
    settings = Settings().normalized()
    assert settings.tts_rate == 180
    assert settings.silence_ms == 900
    assert settings.voice_threshold == 450
    assert settings.max_segment_seconds == 6.0
    assert settings.ollama_url == DEFAULT_OLLAMA_URL
    assert settings.language == "en"
    assert settings.wake_word == "computer"
    assert settings.appearance == "system"
    assert settings.tts_voice == "en-US-AriaNeural"


def test_probe_low_side_clamps_and_fallbacks() -> None:
    settings = Settings(
        tts_rate=40,
        appearance="pink",
        tts_voice="",
        silence_ms=100,
        voice_threshold=10,
        max_segment_seconds=1.0,
        ollama_url="http://x/",
        language="  fr  ",
        wake_word=" computer ",
    ).normalized()
    assert (
        settings.tts_rate,
        settings.appearance,
        settings.tts_voice,
        settings.silence_ms,
        settings.voice_threshold,
        settings.max_segment_seconds,
        settings.ollama_url,
        settings.language,
        settings.wake_word,
    ) == (80, "system", "en-US-AriaNeural", 300, 50, 2.0, "http://x", "fr", "computer")


def test_probe_high_side_clamps_and_truncations() -> None:
    settings = Settings(
        tts_rate=400,
        appearance="dark",
        tts_voice=" de ",
        silence_ms=9999,
        voice_threshold=9999,
        max_segment_seconds=99.0,
        ollama_url="/",
        language="x" * 20,
        wake_word=" " * 5,
    ).normalized()
    assert (
        settings.tts_rate,
        settings.appearance,
        settings.tts_voice,
        settings.silence_ms,
        settings.voice_threshold,
        settings.max_segment_seconds,
        settings.ollama_url,
        settings.language,
        settings.wake_word,
    ) == (350, "dark", "de", 4000, 5000, 20.0, DEFAULT_OLLAMA_URL, "x" * 16, "computer")


if __name__ == "__main__":
    pytest.main([__file__])
