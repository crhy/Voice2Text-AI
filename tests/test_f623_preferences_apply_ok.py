from __future__ import annotations

import dataclasses

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Adw", "1")
gi.require_version("Gtk", "4.0")

from gi.repository import Gtk  # noqa: E402

from voice2text.audio import AudioDevice  # noqa: E402
from voice2text.config import Settings  # noqa: E402
from voice2text.window import MainWindow  # noqa: E402


class FakeConfigStore:
    def __init__(self) -> None:
        self.saved: list[Settings] = []

    def save(self, settings: Settings) -> None:
        self.saved.append(settings)


class FakeToastOverlay:
    def __init__(self) -> None:
        self.titles: list[str] = []

    def add_toast(self, toast) -> None:
        self.titles.append(toast.get_title())


class FakePiButton:
    def __init__(self) -> None:
        self.sensitivities: list[bool] = []

    def set_sensitive(self, value: bool) -> None:
        self.sensitivities.append(value)


def make_window() -> MainWindow:
    # The widget-tree-free pattern from test_memory.py: build the settings
    # surface show_preferences needs, never the whole MainWindow.
    window = MainWindow.__new__(MainWindow)
    window.settings = Settings(
        microphone_id="mic-1",
        microphone_name="First mic",
        whisper_model="small",
        ollama_model="llama3",
        appearance="system",
        auto_speak=True,
        wake_word="computer",
    )
    window.devices = [
        AudioDevice(identifier="mic-1", name="First mic", device=None),
        AudioDevice(identifier="mic-2", name="Second mic", device=None),
    ]
    window.ollama_models = ["llama3"]
    window._hardware_summary = ""
    window._platform_summary = ""
    window.config_store = FakeConfigStore()
    window.pi_button = FakePiButton()
    window.toast_overlay = FakeToastOverlay()
    window._apply_appearance = lambda: None
    window._load_whisper = lambda name: setattr(window.settings, "whisper_model", name)
    window._refresh_ollama_models = lambda: None
    return window


def test_apply_persists_the_chosen_microphone_and_keeps_the_dialog_open() -> None:
    window = make_window()
    dialog, apply_button, _ok, rows = window._build_preferences_dialog()
    closed: list[bool] = []
    dialog.connect("closed", lambda *_: closed.append(True))
    rows["mic"].set_selected(1)
    rows["endpoint"].set_text("http://localhost:11434")
    apply_button.emit("clicked")
    assert window.settings.microphone_id == "mic-2"
    assert window.settings.microphone_name == "Second mic"
    assert window.settings.ollama_url == "http://localhost:11434"
    assert window.config_store.saved
    assert not closed


def test_apply_confirms_with_a_toast() -> None:
    window = make_window()
    _dialog, apply_button, _ok, _rows = window._build_preferences_dialog()
    apply_button.emit("clicked")
    assert window.toast_overlay.titles
    assert "Preferences saved" in window.toast_overlay.titles[0]


def test_ok_persists_and_closes() -> None:
    window = make_window()
    dialog, _apply, ok_button, rows = window._build_preferences_dialog()
    dialog.present(Gtk.Window())
    closed: list[bool] = []
    dialog.connect("closed", lambda *_: closed.append(True))
    rows["mic"].set_selected(1)
    ok_button.emit("clicked")
    assert closed == [True]
    assert window.settings.microphone_id == "mic-2"
    assert window.settings.microphone_name == "Second mic"
    assert window.config_store.saved


def test_closing_without_pressing_a_button_still_saves() -> None:
    window = make_window()
    dialog, _apply, _ok, rows = window._build_preferences_dialog()
    rows["mic"].set_selected(1)
    dialog.emit("closed")
    assert window.settings.microphone_id == "mic-2"
    assert window.settings.microphone_name == "Second mic"
    assert window.config_store.saved


def test_apply_and_closed_paths_produce_identical_settings() -> None:
    window_apply = make_window()
    _dialog, apply_button, _ok, rows_apply = window_apply._build_preferences_dialog()
    rows_apply["mic"].set_selected(1)
    rows_apply["wake_word"].set_text("strata")
    apply_button.emit("clicked")
    snapshot_apply = dataclasses.asdict(window_apply.settings)

    window_close = make_window()
    dialog, _apply, _ok, rows_close = window_close._build_preferences_dialog()
    rows_close["mic"].set_selected(1)
    rows_close["wake_word"].set_text("strata")
    dialog.emit("closed")
    snapshot_close = dataclasses.asdict(window_close.settings)

    assert snapshot_apply == snapshot_close


class FakeComboRow:
    def __init__(self, selected: int) -> None:
        self._selected = selected

    def get_selected(self) -> int:
        return self._selected


class FakeEntryRow:
    def __init__(self, text: str) -> None:
        self._text = text

    def get_text(self) -> str:
        return self._text


class FakeSwitchRow:
    def __init__(self, active: bool) -> None:
        self._active = active

    def get_active(self) -> bool:
        return self._active


class FakeSpinRow:
    def __init__(self, value: float) -> None:
        self._value = value

    def get_value(self) -> float:
        return self._value


def test_the_save_core_reads_every_row_without_a_display() -> None:
    # The gi-free pattern from audio.py's select_device: the shared save core
    # runs on plain row-lookalikes, no widgets, no display, no audio backend.
    window = make_window()
    rows = {
        "appearance": FakeComboRow(2),
        "whisper": FakeComboRow(4),
        "mic": FakeComboRow(1),
        "ai": FakeComboRow(0),
        "endpoint": FakeEntryRow("  http://local.test:11434  "),
        "auto_speak": FakeSwitchRow(False),
        "wake_word": FakeEntryRow("  computer  "),
        "voice": FakeComboRow(1),
        "rate": FakeSpinRow(220),
        "enabled": FakeSwitchRow(True),
        "auto": FakeSwitchRow(True),
        "project": FakeEntryRow("  ~/work  "),
        "dirs": FakeEntryRow("  /a : /b  "),
        "model": FakeEntryRow("  strata  "),
        "provider": FakeEntryRow("  local  "),
    }
    window._commit_preferences(rows)
    assert window.settings.appearance == "dark"
    assert window.settings.whisper_model == "large-v3"
    assert window.settings.microphone_id == "mic-2"
    assert window.settings.microphone_name == "Second mic"
    assert window.settings.ollama_url == "http://local.test:11434"
    assert window.settings.auto_speak is False
    assert window.settings.wake_word == "computer"
    assert window.settings.tts_voice == "en-US-JennyNeural"
    assert window.settings.tts_rate == 220
    assert window.settings.pi_enabled is True
    assert window.settings.pi_auto_run is True
    assert window.settings.pi_project == "~/work"
    assert window.settings.pi_allowed_dirs == ["/a", "/b"]
    assert window.settings.pi_model == "strata"
    assert window.settings.pi_provider == "local"
    assert window.config_store.saved
    assert window.pi_button.sensitivities == [True]