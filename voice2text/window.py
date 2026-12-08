from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable

import gi

gi.require_version("Adw", "1")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk, Pango  # noqa: E402

from .actions import (  # noqa: E402
    Action,
    ActionConflict,
    ActionError,
    ActionStore,
    AppInstall,
    Match,
    actions_for,
    allowed,
    available_apps,
    availability_text,
    describe,
    grant,
    granted,
    granted_text,
    match_action,
    plan,
)
from .audio import AudioCapture, AudioDevice, select_device  # noqa: E402
from .catalog import CatalogUnavailable, load_catalog, refresh_and_cache, refresh_due  # noqa: E402
from .config import ConfigStore  # noqa: E402
from .conversation import ConversationController  # noqa: E402
from .diagnostics import speed_sentence  # noqa: E402
from .dictation import DictationController  # noqa: E402
from .hardware import (  # noqa: E402
    GpuUsage,
    MODEL_CATALOG,
    context_tokens,
    detect_available_model_memory_gb,
    hardware_limit,
    sample_gpu_usage,
    suggest_models,
)
from .installer import InstallerError, install_ollama  # noqa: E402
from .memory import MemoryStore  # noqa: E402
from .ollama import GenerationStats, OllamaClient, OllamaError, strip_reasoning  # noqa: E402
from .pi_agent import (  # noqa: E402
    AuditLog,
    PiAgentError,
    PlanStore,
    continuation_argv,
    parse_reply_text,
    project_allowed,
    read_only_status,
    run_continuation,
    suggested_next_actions,
)
from .platform_support import audio_backends, classify, os_release_search_paths, read_os_release, support_sentence  # noqa: E402
from .speech import SpeechService  # noqa: E402
from .transcription import WhisperService  # noqa: E402

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3", "turbo"]
# Conversation mode's wake-word phase runs continuously in the background, so
# it always uses this small model instead of whichever (possibly much
# larger) model the user picked for real dictation — that one only has to
# run once per turn, after the wake word is actually heard.
WAKE_WHISPER_MODEL = "tiny"
GPU_POLL_INTERVAL_SECONDS = 0.75
APPEARANCE_VALUES = ["system", "light", "dark"]
APPEARANCE_LABELS = ["System", "Light", "Dark"]
TTS_VOICES = [
    ("Aria — US female", "en-US-AriaNeural"),
    ("Jenny — US female", "en-US-JennyNeural"),
    ("Guy — US male", "en-US-GuyNeural"),
    ("Sonia — UK female", "en-GB-SoniaNeural"),
    ("Ryan — UK male", "en-GB-RyanNeural"),
]
# A few turns of history keeps the model aware of what was just said without
# letting a long hands-free session grow the prompt unboundedly.
CONVERSATION_HISTORY_MESSAGES = 24
CONVERSATION_SYSTEM_PROMPT = (
    "You are a hands-free voice assistant on the user's desktop. Keep answers "
    "short and conversational — one or two sentences — since they are spoken aloud."
)
# Barge-in: loud sustained speech while a reply is being read interrupts it.
# A short grace period ignores the TTS itself starting, and the streak
# requirement keeps a cough from killing the reply.
BARGE_IN_GRACE_SECONDS = 0.6
BARGE_IN_STREAK = 3
# pi continuation: one supervised run at a time, time-bounded, and only
# ever inside the directories the user listed in Preferences.
PI_RUN_TIMEOUT_SECONDS = 600.0


def idle(callback: Callable, *args) -> None:
    GLib.idle_add(callback, *args)


def string_item_factory(*, wrap: bool, width_chars: int) -> Gtk.SignalListItemFactory:
    """Create readable labels for long Gtk.StringList entries."""
    factory = Gtk.SignalListItemFactory()

    def setup(_factory, list_item) -> None:
        label = Gtk.Label(xalign=0)
        label.set_hexpand(True)
        label.set_halign(Gtk.Align.FILL)
        label.set_width_chars(width_chars)
        label.set_max_width_chars(90)
        label.set_wrap(wrap)
        if wrap:
            label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        else:
            label.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        list_item.set_child(label)

    def bind(_factory, list_item) -> None:
        item = list_item.get_item()
        label = list_item.get_child()
        text = item.get_string() if item is not None else ""
        label.set_text(text)
        label.set_tooltip_text(text)

    factory.connect("setup", setup)
    factory.connect("bind", bind)
    return factory


class MainWindow(Adw.ApplicationWindow):
    def __init__(self, application: Adw.Application) -> None:
        super().__init__(application=application)
        self.set_title("Voice2Text AI")
        self.set_default_size(1080, 720)
        self.set_size_request(700, 520)

        self.config_store = ConfigStore()
        self.settings = self.config_store.load()
        self.action_store = ActionStore()
        self.actions = self.action_store.load()
        # The programmable action launched most recently, so a command that
        # fails on the way out (a missing player, an unreachable stream) can
        # be reported instead of failing silently behind the microphone.
        self._action_process: subprocess.Popen | None = None
        # What was said on earlier occasions, kept only while the user opts in
        # (settings.memory_enabled). Retrieval adds context to a prompt; it
        # never trains or changes anything.
        self.memory = MemoryStore(enabled=self.settings.memory_enabled)
        if self.memory.enabled:
            # Retention is part of the consent: remembered turns age out.
            try:
                self.memory.prune(self.settings.memory_retention_days)
            except Exception as exc:  # noqa: BLE001 - memory must never block startup
                logging.debug("memory: startup prune failed: %s", exc)
        self.style_manager = Adw.StyleManager.get_default()
        self._apply_appearance()
        self.whisper = WhisperService()
        self.wake_whisper = WhisperService()
        self.audio = AudioCapture()
        self.speech = SpeechService()
        self.dictation: DictationController | None = None
        self.listening = False
        self.conversation: ConversationController | None = None
        self.conversation_active = False
        # Earlier turns of the current hands-free conversation, sent to the
        # model as a chat message list so it can follow the thread.
        self._conversation_history: deque[dict[str, str]] = deque(
            maxlen=CONVERSATION_HISTORY_MESSAGES
        )
        # Barge-in bookkeeping: when the reply started being spoken (0 = not
        # speaking) and how many recent level ticks were loud enough to count.
        self._speaking_since = 0.0
        self._barge_in_streak = 0
        # The conversation turn whose user message was just pushed, so a stale
        # finish/error callback can't untangle history built by a newer turn.
        self._pending_user_generation: int | None = None
        self.query_cancel = threading.Event()
        self.devices: list[AudioDevice] = []
        self.ollama_models: list[str] = []
        self._progress_source = 0
        self._level_source = 0
        self._latest_level = 0.0
        self._query_generation = 0
        self._hardware_summary = "Detecting your hardware…"
        self._platform_summary = "Detecting your platform…"
        self._suggested_models: list[str] = []
        self._install_cancel = threading.Event()
        self._installing = False
        self._has_gpu = False
        self._gpu_poll_stop: threading.Event | None = None
        self._model_combo_updating = False
        # Memory figure and source once hardware detection reports them (None
        # until then, so nothing is sized against a guess), plus the per-model
        # weight sizes Ollama reports, used to size the context in ask_ai.
        self._available_gb: float | None = None
        self._memory_source = ""
        self._model_sizes: dict[str, int] = {}
        # pi continuation state: the plan/checkpoint store, the audit
        # log, and the kill switch for the one supervised run at a time.
        self.pi_plan = PlanStore()
        self.pi_audit = AuditLog()
        self.pi_stop: threading.Event | None = None
        self._pi_running = False
        self._pi_paused = False
        self._pi_status_generation = 0
        # Part 6 of issue #23: which registry apps are installed, and which
        # desktop actions the user has actually granted. Nothing is ever run
        # here; the status strip only reports the state.
        self._available_apps: list[AppInstall] = []

        self._build_ui()
        self._install_actions()
        self._refresh_devices()
        self._refresh_ollama_models()
        self._detect_hardware_async()
        self._refresh_available_apps()
        self._load_whisper(self.settings.whisper_model)
        self._load_wake_whisper()

    def _load_wake_whisper(self) -> None:
        # Runs quietly in the background: conversation mode falls back to the
        # main model (see start_conversation_mode) if this isn't ready yet,
        # so a slow or failed load here should never block anything.
        self.wake_whisper.load_async(
            WAKE_WHISPER_MODEL,
            lambda _name, _backend: None,
            lambda error: idle(self._toast, f"Wake-word model failed to load: {error}"),
        )

    def _build_ui(self) -> None:
        self.toast_overlay = Adw.ToastOverlay()
        toolbar = Adw.ToolbarView()
        self.set_content(toolbar)

        header = Adw.HeaderBar()
        header.set_title_widget(Adw.WindowTitle(title="Voice2Text AI", subtitle="Dictation and local AI"))
        toolbar.add_top_bar(header)

        self.record_button = Gtk.ToggleButton(label="Dictate")
        self.record_button.set_tooltip_text("Start or stop dictation (Ctrl+R)")
        self.record_button.connect("toggled", self._on_record_toggled)
        header.pack_start(self.record_button)

        self.conversation_button = Gtk.ToggleButton(label="Conversation")
        self.conversation_button.set_tooltip_text(
            "Actively listen for the wake word, then transcribe and ask AI automatically (Ctrl+Shift+R)"
        )
        self.conversation_button.connect("toggled", self._on_conversation_toggled)
        header.pack_start(self.conversation_button)

        menu = Gio.Menu()
        menu.append("Preferences", "win.preferences")
        menu.append("Keyboard Shortcuts", "win.shortcuts")
        menu.append("pi status", "win.pi-status")
        menu.append("pi continue", "win.pi-continue")
        menu.append("About Voice2Text AI", "app.about")
        menu_button = Gtk.MenuButton(icon_name="open-menu-symbolic", menu_model=menu)
        header.pack_end(menu_button)

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.toast_overlay.set_child(root)
        toolbar.set_content(self.toast_overlay)

        self.progress = Gtk.ProgressBar()
        self.progress.set_visible(False)
        root.append(self.progress)

        self.status_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.status_box.add_css_class("status-strip")
        self.status_box.set_margin_top(10)
        self.status_box.set_margin_bottom(8)
        self.status_box.set_margin_start(18)
        self.status_box.set_margin_end(18)
        self.status_spinner = Adw.Spinner()
        self.status_spinner.set_visible(False)
        self.status_label = Gtk.Label(label="Starting…", xalign=0)
        self.status_label.set_hexpand(True)
        self.level = Gtk.LevelBar()
        self.level.set_min_value(0)
        self.level.set_max_value(4000)
        self.level.set_value(0)
        self.level.set_size_request(150, -1)
        self.level.set_tooltip_text("Microphone level")

        self.gpu_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.gpu_box.set_visible(False)
        gpu_caption = Gtk.Label(label="GPU")
        gpu_caption.add_css_class("dim-label")
        self.gpu_level = Gtk.LevelBar()
        self.gpu_level.set_min_value(0)
        self.gpu_level.set_max_value(100)
        self.gpu_level.set_size_request(80, -1)
        self.gpu_label = Gtk.Label(label="0%")
        self.gpu_label.set_width_chars(4)
        self.gpu_box.append(gpu_caption)
        self.gpu_box.append(self.gpu_level)
        self.gpu_box.append(self.gpu_label)

        self.model_combo = Gtk.DropDown()
        self.model_combo.set_visible(False)
        self.model_combo.add_css_class("model-select")
        self.model_combo.set_tooltip_text("Ollama model used by Ask AI")
        self.model_combo.connect("notify::selected", self._on_model_selected)

        self.apps_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.apps_box.set_visible(False)
        apps_caption = Gtk.Label(label="Apps")
        apps_caption.add_css_class("dim-label")
        self.apps_label = Gtk.Label(label="")
        self.apps_label.set_width_chars(26)
        self.apps_label.set_max_width_chars(60)
        self.apps_label.set_ellipsize(Pango.EllipsizeMode.END)
        self.apps_button = Gtk.Button(label="Confirm…")
        self.apps_button.add_css_class("flat")
        self.apps_button.set_tooltip_text(
            "Ask about one desktop action at a time before it is ever allowed"
        )
        self.apps_button.connect("clicked", self._offer_next_action)
        self.apps_box.append(apps_caption)
        self.apps_box.append(self.apps_label)
        self.apps_box.append(self.apps_button)

        self.status_box.append(self.status_spinner)
        self.status_box.append(self.status_label)
        self.status_box.append(self.gpu_box)
        self.status_box.append(self.model_combo)
        self.status_box.append(self.apps_box)
        self.status_box.append(self.level)
        root.append(self.status_box)
        self._install_status_css()

        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
        paned.set_wide_handle(True)
        paned.set_position(525)
        paned.set_vexpand(True)
        paned.set_start_child(self._build_editor("Transcript", editable=True, transcript=True))
        paned.set_end_child(self._build_editor("AI response", editable=False, transcript=False))
        root.append(paned)

        action_bar = Gtk.ActionBar()
        action_bar.set_revealed(True)
        toolbar.add_bottom_bar(action_bar)

        self.copy_button = Gtk.Button(label="Copy")
        self.copy_button.set_tooltip_text("Copy the transcript (Ctrl+Shift+C)")
        self.copy_button.connect("clicked", lambda *_: self.copy_transcript())
        action_bar.pack_start(self.copy_button)

        self.copy_response_button = Gtk.Button(label="Copy Reply")
        self.copy_response_button.set_tooltip_text("Copy the AI response")
        self.copy_response_button.connect("clicked", lambda *_: self.copy_response())
        action_bar.pack_start(self.copy_response_button)

        self.clear_button = Gtk.Button(label="Clear")
        self.clear_button.connect("clicked", lambda *_: self.clear_all())
        action_bar.pack_start(self.clear_button)

        self.ask_button = Gtk.Button(label="Ask AI")
        self.ask_button.add_css_class("suggested-action")
        self.ask_button.connect("clicked", lambda *_: self.ask_ai())
        action_bar.pack_end(self.ask_button)

        self.speak_button = Gtk.Button(label="Speak")
        self.speak_button.connect("clicked", lambda *_: self.speak_response())
        action_bar.pack_end(self.speak_button)

        self.stop_button = Gtk.Button(label="Stop")
        self.stop_button.connect("clicked", lambda *_: self.stop_current_work())
        action_bar.pack_end(self.stop_button)

        self.pi_button = Gtk.Button(label="pi")
        self.pi_button.set_tooltip_text(
            "Run one supervised pi continuation in the allowed project"
        )
        self.pi_button.set_sensitive(self.settings.pi_enabled)
        self.pi_button.connect("clicked", lambda *_: self.continue_with_pi())
        action_bar.pack_end(self.pi_button)

    def _build_editor(self, title: str, *, editable: bool, transcript: bool) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        box.set_margin_top(6)
        box.set_margin_bottom(12)
        box.set_margin_start(12)
        box.set_margin_end(12)

        heading = Gtk.Label(label=title, xalign=0)
        heading.add_css_class("heading")
        box.append(heading)

        view = Gtk.TextView()
        view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        view.set_editable(editable)
        view.set_cursor_visible(editable)
        view.set_top_margin(12)
        view.set_bottom_margin(12)
        view.set_left_margin(12)
        view.set_right_margin(12)
        view.add_css_class("card")
        view.add_css_class("document")
        view.set_vexpand(True)
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        scroller.set_child(view)
        scroller.set_vexpand(True)
        box.append(scroller)

        if transcript:
            self.transcript_view = view
        else:
            self.response_view = view
        return box

    def _install_actions(self) -> None:
        actions = {
            "preferences": self.show_preferences,
            "shortcuts": self.show_shortcuts,
            "record": self.toggle_recording,
            "conversation": self.toggle_conversation,
            "ask": self.ask_ai,
            "copy": self.copy_transcript,
            "copy-response": self.copy_response,
            "clear": self.clear_all,
            "pi-status": self.show_pi_status,
            "pi-continue": self.continue_with_pi,
        }
        for name, callback in actions.items():
            action = Gio.SimpleAction.new(name, None)
            action.connect("activate", lambda _a, _p, cb=callback: cb())
            self.add_action(action)
        app = self.get_application()
        app.set_accels_for_action("win.record", ["<Control>r"])
        app.set_accels_for_action("win.conversation", ["<Control><Shift>r"])
        app.set_accels_for_action("win.ask", ["<Control>Return"])
        app.set_accels_for_action("win.copy", ["<Control><Shift>c"])
        app.set_accels_for_action("win.copy-response", ["<Control><Shift>v"])
        app.set_accels_for_action("win.clear", ["<Control>l"])
        app.set_accels_for_action("win.preferences", ["<Control>comma"])

    def _install_status_css(self) -> None:
        display = Gdk.Display.get_default()
        if display is None:
            return
        provider = Gtk.CssProvider()
        provider.load_from_data(
            b"""
            .status-strip { background-color: @window_bg_color; }
            .model-select { min-width: 170px; }
            """
        )
        Gtk.StyleContext.add_provider_for_display(
            display,
            provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
        )
        self._status_css_provider = provider

    def _set_status(self, text: str, busy: bool = False) -> None:
        if self.status_label.get_text() != text:
            self.status_label.set_text(text)
        if self.status_spinner.get_visible() != busy:
            self.status_spinner.set_visible(busy)
        self.status_box.queue_draw()

    def _toast(self, text: str) -> None:
        self.toast_overlay.add_toast(
            Adw.Toast(title=GLib.markup_escape_text(text), timeout=4)
        )

    def _start_progress(self) -> None:
        self.progress.set_visible(True)
        if self._progress_source:
            GLib.source_remove(self._progress_source)
        self._progress_source = GLib.timeout_add(100, self._pulse_progress)

    def _pulse_progress(self) -> bool:
        self.progress.pulse()
        return True

    def _stop_progress(self) -> None:
        if self._progress_source:
            GLib.source_remove(self._progress_source)
            self._progress_source = 0
        self.progress.set_fraction(0)
        self.progress.set_visible(False)

    def _refresh_devices(self) -> None:
        try:
            self.devices = self.audio.list_devices()
            if self.devices:
                selection = select_device(
                    self.devices,
                    self.settings.microphone_id,
                    self.settings.microphone_name,
                )
                if selection is None:
                    # Only ever fall back to the first device when nothing was
                    # ever chosen. A saved choice that matches nothing is most
                    # likely a microphone that is away, not a stale profile:
                    # overwriting it would silently send capture somewhere else
                    # (and on a PipeWire desktop, nowhere good). The stored
                    # choice is left untouched instead, so a later launch can
                    # match it again once the device returns.
                    if not self.settings.microphone_id and not self.settings.microphone_name:
                        selection = self.devices[0]
                    else:
                        self._toast("Your chosen microphone is not available. Pick one from the list.")
                        return
                if (
                    self.settings.microphone_id != selection.identifier
                    or self.settings.microphone_name != selection.name
                ):
                    self.settings.microphone_id = selection.identifier
                    self.settings.microphone_name = selection.name
                    self.config_store.save(self.settings)
        except Exception as exc:  # noqa: BLE001 - platform boundary
            self._toast(f"Microphone scan failed: {exc}")

    def _refresh_ollama_models(self) -> None:
        def worker() -> None:
            try:
                infos = OllamaClient(self.settings.ollama_url).list_models_detailed()
            except OllamaError as exc:
                idle(self._set_status, "Ollama is offline. Dictation is still available.")
                idle(self._toast, str(exc))
                return
            # Sizes travel with the names so ask_ai can size the context to the
            # model actually selected; the combo box still only needs names.
            idle(
                self._apply_ollama_models,
                [info.name for info in infos],
                {info.name: info.size_bytes for info in infos},
            )

        threading.Thread(target=worker, name="ollama-models", daemon=True).start()

    def _detect_hardware_async(self) -> None:
        def worker() -> None:
            available_gb, source = detect_available_model_memory_gb()
            # Show something immediately from the built-in or cached catalog,
            # so the suggestion never waits on the network.
            catalog = load_catalog()
            idle(
                self._apply_hardware_summary,
                available_gb,
                source,
                suggest_models(available_gb, catalog=catalog),
            )
            if not refresh_due():
                return
            try:
                refreshed = refresh_and_cache()
            except CatalogUnavailable:
                return  # Offline, or the registry is down; the cache still stands.
            if refreshed != catalog:
                idle(
                    self._apply_hardware_summary,
                    available_gb,
                    source,
                    suggest_models(available_gb, catalog=refreshed),
                )

        threading.Thread(target=worker, name="hardware-detect", daemon=True).start()

    def _apply_hardware_summary(self, available_gb: float, source: str, suggestions: list) -> bool:
        self._suggested_models = [model.name for model in suggestions]
        self._available_gb = available_gb
        self._memory_source = source
        names = ", ".join(self._suggested_models)
        self._hardware_summary = f"Suggested for this machine (~{available_gb:.0f} GB {source}): {names}"
        # Name the platform the app is really on, and how far support reaches
        # there, instead of implying the Flatpak baseline covers everything.
        self._platform_summary = support_sentence(
            classify(read_os_release(os_release_search_paths()), audio_backends())
        )
        self._has_gpu = source == "GPU VRAM"
        # Keep the gauge live for the app's lifetime once a GPU is detected,
        # not only while an Ollama query is in flight.
        if not self.is_destroyed():
            self._start_gpu_monitor()
        return False

    def _start_gpu_monitor(self) -> None:
        # Runs for the window's lifetime once hardware detection finds a
        # GPU; the guard below keeps repeated calls (from both detection
        # and ask_ai) from spawning a second poller.
        if not self._has_gpu or self._gpu_poll_stop is not None:
            return
        stop_event = threading.Event()
        self._gpu_poll_stop = stop_event

        def worker() -> None:
            # Sample immediately (off the UI thread) so the gauge doesn't sit
            # at 0% for a full interval before its first real reading.
            while True:
                usage = sample_gpu_usage()
                if usage is not None and not stop_event.is_set():
                    idle(self._apply_gpu_usage, usage)
                if stop_event.wait(GPU_POLL_INTERVAL_SECONDS):
                    break

        threading.Thread(target=worker, name="gpu-monitor", daemon=True).start()
        self.gpu_box.set_visible(True)

    def _stop_gpu_monitor(self) -> None:
        if self._gpu_poll_stop is not None:
            self._gpu_poll_stop.set()
            self._gpu_poll_stop = None
        self.gpu_box.set_visible(False)
        self.gpu_level.set_value(0)

    def _apply_gpu_usage(self, usage: GpuUsage) -> bool:
        self.gpu_level.set_value(usage.utilization_percent)
        self.gpu_label.set_text(f"{usage.utilization_percent:.0f}%")
        self.gpu_box.set_tooltip_text(
            f"{usage.utilization_percent:.0f}% utilization — "
            f"{usage.memory_used_gb:.1f} / {usage.memory_total_gb:.1f} GB VRAM"
        )
        return False

    def _apply_ollama_models(self, models: list[str], sizes: dict[str, int] | None = None) -> bool:
        self.ollama_models = models
        if sizes is not None:
            self._model_sizes = sizes
        else:
            # Pull and delete refresh the names only: keep the sizes already
            # measured and forget any model that is no longer on disk.
            self._model_sizes = {
                name: size for name, size in self._model_sizes.items() if name in models
            }
        if models and self.settings.ollama_model not in models:
            self.settings.ollama_model = models[0]
            self.config_store.save(self.settings)
        self._apply_model_combo(models)
        return False

    def _apply_model_combo(self, models: list[str]) -> None:
        if not models:
            self.model_combo.set_visible(False)
            return
        selected = (
            models.index(self.settings.ollama_model)
            if self.settings.ollama_model in models
            else 0
        )
        self._model_combo_updating = True
        self.model_combo.set_model(Gtk.StringList.new(models))
        self.model_combo.set_selected(selected)
        self.model_combo.set_visible(True)
        self._model_combo_updating = False

    def _on_model_selected(self, _combo: Gtk.DropDown, _property: str) -> None:
        # Programmatic set_model/set_selected also emit this signal; the flag
        # above skips that pass so only real user picks are persisted.
        if self._model_combo_updating or not self.ollama_models:
            return
        selected = min(self.model_combo.get_selected(), len(self.ollama_models) - 1)
        model = self.ollama_models[selected]
        if model != self.settings.ollama_model:
            self.settings.ollama_model = model
            self.config_store.save(self.settings)
            self._set_status(f"Asking with {model} from now on.")

    def _refresh_available_apps(self) -> None:
        # Reading Flatpak metadata and .desktop files is a subprocess plus a
        # handful of stat calls, so it runs off the UI thread like the other
        # launch-time probes. Nothing is launched, installed or configured.
        threading.Thread(target=self._scan_apps, name="apps-scan", daemon=True).start()

    def _scan_apps(self) -> None:
        apps = available_apps()
        idle(self._apply_apps, apps)

    def _apply_apps(self, apps: list[AppInstall]) -> bool:
        if self.is_destroyed():
            return False
        self._available_apps = apps
        self.apps_box.set_visible(bool(apps))
        self._refresh_actions_status()
        return False

    def _pending_actions(self) -> list[Action]:
        # Registry actions belonging to an app that is actually installed and
        # that the user has not named yet. Unknown ids never reach this list.
        pending: list[Action] = []
        for app in self._available_apps:
            for action in actions_for(app.app_id):
                if granted(self.settings, action.action_id) is None:
                    pending.append(action)
        return pending

    def _actions_summary(self) -> str:
        return f"{availability_text(self._available_apps)} - {granted_text(self.settings)}"

    def _actions_tooltip(self) -> str:
        lines = [
            f"Apps: {availability_text(self._available_apps)}",
            f"Allowed: {granted_text(self.settings)}",
        ]
        for action in allowed(self.settings):
            lines.append(describe(action))
        pending = self._pending_actions()
        if pending:
            lines.append(f"{len(pending)} action(s) are still denied; Confirm… asks about one.")
        else:
            lines.append("No desktop action is waiting for a decision.")
        return "\n".join(lines)

    def _refresh_actions_status(self) -> None:
        self.apps_label.set_text(self._actions_summary())
        self.apps_box.set_tooltip_text(self._actions_tooltip())

    def _offer_next_action(self, *_args) -> None:
        pending = self._pending_actions()
        if not pending:
            self._toast("No desktop action is waiting for a decision.")
            return
        self._confirm_action(pending[0])

    def _confirm_action(self, action: Action) -> None:
        # Same shape as _confirm_delete_model: a destructive action is only ever
        # named in the settings after the user has been shown what it does and
        # what it would need. Granting it does not run anything.
        confirm = Adw.AlertDialog(
            heading=f"{action.title}?",
            body=f"{action.detail}\n\nThis would need: {action.permission}",
        )
        confirm.add_response("cancel", "Keep it denied")
        confirm.add_response("allow", "Allow it")
        confirm.set_response_appearance(
            "allow",
            Adw.ResponseAppearance.DESTRUCTIVE
            if action.destructive
            else Adw.ResponseAppearance.SUGGESTED,
        )
        confirm.set_default_response("cancel")
        confirm.set_close_response("cancel")

        def on_response(_dialog, response: str) -> None:
            if response != "allow":
                # The status strip keeps showing what is granted; a toast says
                # the answer was "no" without overwriting the dictation status.
                self._toast(f"{action.title} stays denied.")
                return
            if not grant(self.settings, action.action_id):
                self._toast(f"{action.action_id} is not in this build's registry.")
                return
            self.config_store.save(self.settings)
            self._refresh_actions_status()
            self._toast(f"{action.title} is allowed. Nothing runs until the tools layer exists.")

        confirm.connect("response", on_response)
        confirm.present(self)

    @staticmethod
    def _scroll_to_end(view: Gtk.TextView) -> None:
        buffer = view.get_buffer()
        end_iter = buffer.get_end_iter()
        mark = buffer.create_mark(None, end_iter, False)
        view.scroll_to_mark(mark, 0.0, False, 0.0, 0.0)
        buffer.delete_mark(mark)

    def _start_ollama_install(self) -> None:
        if self._installing:
            self._toast("Ollama installation is already running.")
            return
        self._installing = True
        cancel_event = threading.Event()
        self._install_cancel = cancel_event

        dialog = Adw.Dialog(title="Installing Ollama", content_width=560, content_height=420)
        toolbar = Adw.ToolbarView()
        dialog.set_child(toolbar)
        toolbar.add_top_bar(Adw.HeaderBar(show_end_title_buttons=False))

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        box.set_margin_top(12)
        box.set_margin_bottom(12)
        box.set_margin_start(12)
        box.set_margin_end(12)
        toolbar.set_content(box)

        info = Gtk.Label(
            label="This downloads the official installer from ollama.com and runs it as "
            "root. You'll be asked for your password.",
            wrap=True,
            xalign=0,
        )
        box.append(info)

        log_view = Gtk.TextView(editable=False, cursor_visible=False, monospace=True)
        log_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        scroller.set_vexpand(True)
        scroller.set_child(log_view)
        box.append(scroller)

        cancel_button = Gtk.Button(label="Cancel", halign=Gtk.Align.END)
        box.append(cancel_button)

        def append_log(line: str) -> bool:
            buffer = log_view.get_buffer()
            buffer.insert(buffer.get_end_iter(), line + "\n")
            self._scroll_to_end(log_view)
            return False

        def on_cancel(*_args) -> None:
            cancel_event.set()
            cancel_button.set_sensitive(False)
            cancel_button.set_label("Stopping…")

        cancel_button.connect("clicked", on_cancel)
        dialog.connect("closed", lambda *_: cancel_event.set())
        dialog.present(self)

        def worker() -> None:
            try:
                exit_code = install_ollama(
                    on_output=lambda line: idle(append_log, line),
                    cancel_event=cancel_event,
                )
            except InstallerError as exc:
                idle(self._on_install_finished, dialog, False, str(exc))
                return
            if cancel_event.is_set():
                idle(self._on_install_finished, dialog, False, "Installation cancelled.")
            elif exit_code == 0:
                idle(self._on_install_finished, dialog, True, "Ollama installed successfully.")
            else:
                idle(self._on_install_finished, dialog, False, f"Installer exited with status {exit_code}.")

        threading.Thread(target=worker, name="ollama-install", daemon=True).start()

    def _on_install_finished(self, dialog: Adw.Dialog, success: bool, message: str) -> bool:
        self._installing = False
        dialog.close()
        self._toast(message)
        if success:
            self._refresh_ollama_models()
        return False

    def _show_model_manager(self) -> None:
        dialog = Adw.Dialog(title="Manage Ollama Models", content_width=560, content_height=520)
        toolbar = Adw.ToolbarView()
        dialog.set_child(toolbar)
        toolbar.add_top_bar(Adw.HeaderBar())

        page = Adw.PreferencesPage()
        scroller = Gtk.ScrolledWindow(vexpand=True)
        scroller.set_child(page)
        toolbar.set_content(scroller)

        installed_group = Adw.PreferencesGroup(title="Installed")
        page.add(installed_group)
        installed_rows: dict[str, Adw.ActionRow] = {}
        if self.ollama_models:
            for name in self.ollama_models:
                row = Adw.ActionRow(title=name, subtitle="Calculating size…")
                delete_button = Gtk.Button(icon_name="user-trash-symbolic", valign=Gtk.Align.CENTER)
                delete_button.add_css_class("flat")
                delete_button.set_tooltip_text(f"Remove {name}")
                delete_button.connect(
                    "clicked", lambda _btn, model=name: self._confirm_delete_model(dialog, model)
                )
                row.add_suffix(delete_button)
                installed_rows[name] = row
                installed_group.add(row)
        else:
            installed_group.add(Adw.ActionRow(title="No models installed yet"))

        def apply_sizes(infos: list) -> bool:
            for info in infos:
                row = installed_rows.get(info.name)
                if row is not None:
                    row.set_subtitle(f"{info.size_bytes / (1024**3):.1f} GB")
            return False

        def fetch_sizes() -> None:
            try:
                infos = OllamaClient(self.settings.ollama_url).list_models_detailed()
            except OllamaError:
                return
            idle(apply_sizes, infos)

        if installed_rows:
            threading.Thread(target=fetch_sizes, name="ollama-sizes", daemon=True).start()

        pull_group = Adw.PreferencesGroup(
            title="Pull a model",
            description="Enter any Ollama model tag, or pick a suggestion for this machine.",
        )
        page.add(pull_group)

        pull_row = Adw.EntryRow(title="Model name")
        pull_button = Gtk.Button(label="Pull", valign=Gtk.Align.CENTER)
        pull_button.add_css_class("suggested-action")
        pull_row.add_suffix(pull_button)
        pull_group.add(pull_row)

        progress_bar = Gtk.ProgressBar(visible=False, show_text=True)
        pull_group.add(progress_bar)

        if self._suggested_models:
            suggestion_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            suggestion_box.set_margin_top(4)
            suggestion_box.set_margin_bottom(8)
            suggestion_box.set_margin_start(12)
            suggestion_box.set_margin_end(12)
            for name in self._suggested_models:
                chip = Gtk.Button(label=name)
                chip.connect("clicked", lambda _btn, model=name: pull_row.set_text(model))
                suggestion_box.append(chip)
            pull_group.add(suggestion_box)

        def set_pulling(active: bool) -> None:
            pull_button.set_sensitive(not active)
            pull_row.set_sensitive(not active)
            progress_bar.set_visible(active)
            if not active:
                progress_bar.set_fraction(0)
                progress_bar.set_text("")

        def on_progress(status: str, completed: int, total: int) -> bool:
            if total > 0:
                progress_bar.set_fraction(min(1.0, completed / total))
                progress_bar.set_text(f"{status} — {completed / (1024**2):.0f} / {total / (1024**2):.0f} MB")
            else:
                progress_bar.set_fraction(0.0)
                progress_bar.set_text(status)
            return False

        def on_pull_finished(success: bool, message: str) -> bool:
            set_pulling(False)
            self._toast(message)
            if success:
                dialog.close()
                self._show_model_manager()
            return False

        def start_pull(*_args) -> None:
            name = pull_row.get_text().strip()
            if not name:
                self._toast("Enter a model name first.")
                return
            set_pulling(True)
            cancel_event = threading.Event()
            client = OllamaClient(self.settings.ollama_url)

            def worker() -> None:
                try:
                    client.pull_model(
                        name,
                        cancel_event=cancel_event,
                        on_progress=lambda status, completed, total: idle(
                            on_progress, status, completed, total
                        ),
                    )
                    try:
                        models = client.list_models()
                    except OllamaError:
                        models = self.ollama_models
                    idle(self._apply_ollama_models, models)
                    idle(on_pull_finished, True, f"Pulled {name}.")
                except OllamaError as exc:
                    idle(on_pull_finished, False, str(exc))

            threading.Thread(target=worker, name="ollama-pull", daemon=True).start()

        pull_button.connect("clicked", start_pull)
        dialog.present(self)

    def _confirm_delete_model(self, parent_dialog: Adw.Dialog, model: str) -> None:
        confirm = Adw.AlertDialog(
            heading=f"Remove {model}?",
            body="This deletes the downloaded model from disk. You can pull it again later.",
        )
        confirm.add_response("cancel", "Cancel")
        confirm.add_response("delete", "Remove")
        confirm.set_response_appearance("delete", Adw.ResponseAppearance.DESTRUCTIVE)
        confirm.set_default_response("cancel")
        confirm.set_close_response("cancel")

        def on_response(_dialog, response: str) -> None:
            if response != "delete":
                return
            endpoint = self.settings.ollama_url

            def worker() -> None:
                try:
                    OllamaClient(endpoint).delete_model(model)
                    try:
                        models = OllamaClient(endpoint).list_models()
                    except OllamaError:
                        models = [name for name in self.ollama_models if name != model]
                    idle(self._apply_ollama_models, models)
                    idle(self._on_model_deleted, parent_dialog, True, f"Removed {model}.")
                except OllamaError as exc:
                    idle(self._on_model_deleted, parent_dialog, False, str(exc))

            threading.Thread(target=worker, name="ollama-delete", daemon=True).start()

        confirm.connect("response", on_response)
        confirm.present(parent_dialog)

    def _on_model_deleted(self, parent_dialog: Adw.Dialog, success: bool, message: str) -> bool:
        self._toast(message)
        if success:
            parent_dialog.close()
            self._show_model_manager()
        return False

    def _load_whisper(self, model_name: str) -> None:
        self.settings.whisper_model = model_name
        self.config_store.save(self.settings)
        self._set_status(f"Loading Whisper {model_name}…", busy=True)
        self._start_progress()
        self.whisper.load_async(
            model_name,
            lambda name, backend: idle(self._on_whisper_ready, name, backend),
            lambda error: idle(self._on_whisper_error, error),
        )

    def _on_whisper_ready(self, name: str, backend: str) -> bool:
        self._stop_progress()
        self._set_status(f"Ready — Whisper {name} on {backend}")
        return False

    def _on_whisper_error(self, error: str) -> bool:
        self._stop_progress()
        self._set_status("Whisper could not be loaded.")
        self._toast(error)
        return False

    def _on_record_toggled(self, button: Gtk.ToggleButton) -> None:
        if button.get_active() and not self.listening:
            self.start_recording()
        elif not button.get_active() and self.listening:
            self.stop_recording()

    def toggle_recording(self) -> None:
        self.record_button.set_active(not self.record_button.get_active())

    def start_recording(self) -> None:
        if not self.whisper.ready:
            self.record_button.set_active(False)
            self._toast("Whisper is still loading.")
            return
        if not self.devices:
            self.record_button.set_active(False)
            self._toast("No microphone is available.")
            return
        if self.conversation_active:
            self.stop_conversation_mode()

        self.dictation = DictationController(
            self.whisper,
            language=self.settings.language,
            threshold=self.settings.voice_threshold,
            silence_ms=self.settings.silence_ms,
            max_segment_seconds=self.settings.max_segment_seconds,
            on_text=lambda text: idle(self._append_transcript, text),
            on_status=lambda text: idle(self._on_dictation_status, text),
            on_auto_stop=lambda: idle(self._auto_stop_recording),
            on_error=lambda text: idle(self._toast, text),
        )
        self.dictation.start()
        try:
            self.audio.start(
                self.settings.microphone_id,
                self.dictation.feed,
                self._queue_level,
                lambda error: idle(self._capture_error, error),
                device_name=self.settings.microphone_name,
            )
        except Exception as exc:  # noqa: BLE001 - platform boundary
            self.dictation.stop()
            self.dictation = None
            self.record_button.set_active(False)
            self._toast(str(exc))
            return

        self.listening = True
        self._latest_level = 0.0
        self._start_level_updates()
        self.record_button.set_label("Stop")
        self.record_button.add_css_class("destructive-action")
        self.conversation_button.set_sensitive(False)
        self._set_status("Listening…", busy=True)

    def stop_recording(self) -> None:
        self.audio.stop()
        if self.dictation is not None:
            self.dictation.stop()
            self.dictation = None
        self.listening = False
        self._stop_level_updates()
        self.record_button.set_label("Dictate")
        self.record_button.remove_css_class("destructive-action")
        if self.record_button.get_active():
            self.record_button.set_active(False)
        self.conversation_button.set_sensitive(True)
        self.level.set_value(0)
        self._set_status("Ready")

    def _auto_stop_recording(self) -> bool:
        if self.listening:
            self.stop_recording()
        # The one automatic hook: a transcript that finished by itself can
        # hand its next step to pi. Needs both switches on, and still
        # passes every allowlist check a manual press passes.
        self._maybe_auto_continue()
        return False

    def _capture_error(self, error: str) -> bool:
        self.stop_recording()
        self._toast(f"Microphone error: {error}")
        return False

    def _on_conversation_toggled(self, button: Gtk.ToggleButton) -> None:
        if button.get_active() and not self.conversation_active:
            self.start_conversation_mode()
        elif not button.get_active() and self.conversation_active:
            self.stop_conversation_mode()

    def toggle_conversation(self) -> None:
        self.conversation_button.set_active(not self.conversation_button.get_active())

    def start_conversation_mode(self) -> None:
        if not self.whisper.ready:
            self.conversation_button.set_active(False)
            self._toast("Whisper is still loading.")
            return
        if not self.devices:
            self.conversation_button.set_active(False)
            self._toast("No microphone is available.")
            return
        if self.listening:
            self.stop_recording()

        self.conversation = ConversationController(
            wake_whisper=self.wake_whisper if self.wake_whisper.ready else self.whisper,
            prompt_whisper=self.whisper,
            language=self.settings.language,
            wake_word=self.settings.wake_word,
            threshold=self.settings.voice_threshold,
            silence_ms=self.settings.silence_ms,
            max_segment_seconds=self.settings.max_segment_seconds,
            on_woken=lambda: idle(self._on_conversation_woken),
            on_prompt=lambda text: idle(self._on_conversation_prompt, text),
            on_status=lambda text: idle(self._set_status, text, True),
            on_error=lambda text: idle(self._toast, text),
            on_exit=lambda kind: idle(self._on_conversation_exit, kind),
        )
        self.conversation.start()
        try:
            self.audio.start(
                self.settings.microphone_id,
                self.conversation.feed,
                self._queue_level,
                lambda error: idle(self._conversation_capture_error, error),
                device_name=self.settings.microphone_name,
            )
        except Exception as exc:  # noqa: BLE001 - platform boundary
            self.conversation.stop()
            self.conversation = None
            self.conversation_button.set_active(False)
            self._toast(str(exc))
            return

        self.conversation_active = True
        self._latest_level = 0.0
        self._start_level_updates()
        self.conversation_button.set_label("Stop listening")
        self.conversation_button.add_css_class("destructive-action")
        self.record_button.set_sensitive(False)
        self._set_status(f"Conversation mode — say “{self.settings.wake_word}” to begin", busy=True)

    def stop_conversation_mode(self) -> None:
        self.audio.stop()
        if self.conversation is not None:
            self.conversation.stop()
            self.conversation.unmute()
            self.conversation = None
        self.conversation_active = False
        # A reply may still be playing: speech.stop() fires no callbacks, so
        # the mute/barge-in state is reset explicitly here.
        self.speech.stop()
        self._speaking_since = 0.0
        self._barge_in_streak = 0
        if self._pending_user_generation is not None and self._conversation_history:
            self._conversation_history.pop()
        self._pending_user_generation = None
        self.query_cancel.set()
        self._query_generation += 1
        self._stop_level_updates()
        self.conversation_button.set_label("Conversation")
        self.conversation_button.remove_css_class("destructive-action")
        if self.conversation_button.get_active():
            self.conversation_button.set_active(False)
        self.record_button.set_sensitive(True)
        self.level.set_value(0)
        self._set_status("Ready")

    def _conversation_capture_error(self, error: str) -> bool:
        self.stop_conversation_mode()
        self._toast(f"Microphone error: {error}")
        return False

    def _on_conversation_woken(self) -> bool:
        self._toast(f"Heard “{self.settings.wake_word}” — listening…")
        self._set_status("Listening for your request…", busy=True)
        return False

    def _on_conversation_prompt(self, text: str) -> bool:
        if not text:
            return False
        try:
            match = match_action(text, self.actions)
        except ActionConflict as exc:
            # Two triggers were equally specific: say so rather than guess.
            self._toast(f"Ambiguous: {exc}")
            self._set_status(self._conversation_idle_status())
            return False
        if match is not None:
            self._run_action(match)
            return False
        self.ask_ai(text)
        return False

    def _run_action(self, match: Match) -> None:
        # plan() is the reversible test mode: it returns the argv an action would
        # run without running anything, so a confirm-gated action can show its
        # exact command line before the user agrees to it.
        try:
            argv = plan(match.action, match.text)
        except (ActionError, ActionConflict) as exc:
            self._toast(str(exc))
            self._set_status(self._conversation_idle_status())
            return
        if match.action.confirm:
            self._confirm_programmed_action(match, argv)
            return
        self._execute_action(match, argv)

    def _execute_action(self, match: Match, argv: list[str]) -> None:
        try:
            # argv is a list, never a shell string: nothing heard from the
            # microphone is ever re-parsed by a shell.
            self._action_process = subprocess.Popen(
                argv,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            self._toast(f"Could not start {argv[0]}: {exc.strerror}")
            self._set_status(self._conversation_idle_status())
            return
        self._set_status(f"Action {match.action.id} — {argv[0]}")
        GLib.timeout_add_seconds(2, self._report_action_process, 6)

    def _report_action_process(self, remaining: int) -> bool:
        process = self._action_process
        if process is None:
            return False
        if process.poll() is None:
            if remaining > 1:
                GLib.timeout_add_seconds(1, self._report_action_process, remaining - 1)
            return False
        if process.returncode:
            self._toast(f"{process.args[0]} exited with status {process.returncode}.")
        self._action_process = None
        self._set_status(self._conversation_idle_status())
        return False

    def _confirm_programmed_action(self, match: Match, argv: list[str]) -> None:
        command = GLib.markup_escape_text(" ".join(argv))
        said = GLib.markup_escape_text(match.text)
        confirm = Adw.AlertDialog(
            heading=f"Run {match.action.id}?",
            body=(
                f"“{said}” would run {command}. "
                "This action is marked as one to confirm before it happens."
            ),
        )
        confirm.add_response("cancel", "Cancel")
        confirm.add_response("run", "Run it")
        confirm.set_response_appearance("run", Adw.ResponseAppearance.DESTRUCTIVE)
        confirm.set_default_response("cancel")
        confirm.set_close_response("cancel")

        def on_response(_dialog, response: str) -> None:
            if response != "run":
                return
            self._execute_action(match, argv)

        confirm.connect("response", on_response)
        confirm.present(self)

    def _on_conversation_exit(self, kind: str) -> bool:
        # The user ended the exchange by voice: cancel any in-flight request,
        # make the mic available again, and either drop back to listening for
        # the wake word ("cancel") or leave conversation mode ("goodbye").
        self.query_cancel.set()
        self._query_generation += 1
        if self._pending_user_generation is not None and self._conversation_history:
            self._conversation_history.pop()
        self._pending_user_generation = None
        if self.conversation is not None:
            self.conversation.unmute()
        self.speech.stop()
        self._speaking_since = 0.0
        self._barge_in_streak = 0
        if kind == "goodbye":
            self.stop_conversation_mode()
            self._set_status("Goodbye!")
        else:
            self._set_status(self._conversation_idle_status())
        return False

    def _conversation_speak(self, text: str) -> None:
        if self.conversation is not None:
            self.conversation.mute()
        self._speaking_since = time.monotonic()
        self._barge_in_streak = 0
        self._set_status("Speaking…", busy=True)
        self.speech.speak(
            text,
            self.settings.tts_rate,
            self.settings.tts_voice,
            on_started=lambda: idle(self._set_status, "Speaking…", True),
            on_done=lambda: idle(self._on_conversation_speech_done),
            on_error=lambda error: idle(self._on_conversation_speech_error, error),
        )

    def _conversation_idle_status(self) -> str:
        return (
            f"Listening — say “{self.settings.wake_word}” to ask something"
            if self.conversation_active
            else "Ready"
        )

    def _on_conversation_speech_done(self) -> bool:
        if self.conversation is not None:
            self.conversation.unmute()
        self._speaking_since = 0.0
        self._barge_in_streak = 0
        self._set_status(self._conversation_idle_status())
        return False

    def _on_conversation_speech_error(self, error: str) -> bool:
        if self.conversation is not None:
            self.conversation.unmute()
        self._speaking_since = 0.0
        self._barge_in_streak = 0
        self._toast(error)
        self._set_status(self._conversation_idle_status())
        return False

    def _on_dictation_status(self, text: str) -> bool:
        # Keep the label stable while recording. Rapid label replacement caused
        # stale glyph fragments with GTK 4 on some NVIDIA/X11/Compiz desktops.
        if self.listening and text == "Transcribing…":
            return False
        self._set_status(text, busy=self.listening)
        return False

    def _queue_level(self, value: float) -> None:
        # GStreamer's callback runs outside the GTK main loop. Store only the
        # newest level instead of adding an unbounded series of idle callbacks.
        self._latest_level = max(0.0, min(4000.0, value))

    def _start_level_updates(self) -> None:
        if not self._level_source:
            self._level_source = GLib.timeout_add(50, self._flush_level)

    def _flush_level(self) -> bool:
        # Both dictation and conversation mode run the live level meter; in
        # conversation mode this also samples for barge-in.
        if not self.listening and not self.conversation_active:
            self._level_source = 0
            return False
        self.level.set_value(self._latest_level)
        self.status_box.queue_draw()
        self._maybe_barge_in()
        return True

    def _barge_in_target_level(self) -> float:
        # Speech over the assistant's own voice: well above the plain
        # voice-detection threshold so background noise never interrupts.
        return max(self.settings.voice_threshold * 1.4, self.settings.voice_threshold + 350)

    def _maybe_barge_in(self) -> None:
        """Interrupt a spoken reply when the user talks over it.

        The mic keeps reporting levels while muted, so sustained loud speech
        here means the user interrupted: stop the reply, unmute, and let the
        very next utterance become a prompt without the wake word.
        """
        if not self.conversation_active or self.conversation is None or not self.conversation.muted:
            self._barge_in_streak = 0
            return
        if self._speaking_since <= 0.0:
            return
        if time.monotonic() - self._speaking_since < BARGE_IN_GRACE_SECONDS:
            self._barge_in_streak = 0
            return
        if self._latest_level <= self._barge_in_target_level():
            self._barge_in_streak = 0
            return
        self._barge_in_streak += 1
        if self._barge_in_streak < BARGE_IN_STREAK:
            return
        self._barge_in_streak = 0
        self._speaking_since = 0.0
        self.speech.stop()
        self.conversation.unmute()
        self.conversation.arm_prompt()
        self._toast("Interrupted — go ahead.")
        self._set_status("Listening for your request…", busy=True)

    def _stop_level_updates(self) -> None:
        if self._level_source:
            GLib.source_remove(self._level_source)
            self._level_source = 0
        self._latest_level = 0.0
        self.level.set_value(0)
        self.status_box.queue_draw()

    def _append_transcript(self, text: str) -> bool:
        buffer = self.transcript_view.get_buffer()
        end = buffer.get_end_iter()
        prefix = "" if buffer.get_char_count() == 0 else " "
        buffer.insert(end, prefix + text.strip())
        self._scroll_to_end(self.transcript_view)
        self._set_status("Listening…" if self.listening else "Ready", busy=self.listening)
        return False

    def _get_text(self, view: Gtk.TextView) -> str:
        buffer = view.get_buffer()
        return buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True).strip()

    def _set_text(self, view: Gtk.TextView, text: str) -> None:
        view.get_buffer().set_text(text)

    def _stop_dictation_for_action(self) -> None:
        """Stop microphone capture before actions that consume or replace text.

        Skipped while conversation mode owns the shared ``self.audio``
        pipeline (dictation and conversation mode are mutually exclusive, so
        there is never a dictation session to stop in that case) — otherwise
        this would tear down the mic capture conversation mode itself needs,
        since ``ask_ai`` runs this on every automatic conversation turn.
        Otherwise it must run unconditionally: a dictation session can
        already be producing results while ``self.listening`` is not yet
        set. ``stop_recording`` is idempotent, so an idle call is harmless.
        """
        if not self.conversation_active:
            self.stop_recording()

    def _copy_view_text(self, view: Gtk.TextView, *, empty_message: str, done_message: str) -> None:
        text = self._get_text(view)
        if not text:
            self._toast(empty_message)
            return
        display = Gdk.Display.get_default()
        if display is None:
            self._toast("The clipboard is unavailable.")
            return
        display.get_clipboard().set(text)
        self._toast(done_message)

    def copy_transcript(self) -> None:
        self._stop_dictation_for_action()
        self._copy_view_text(
            self.transcript_view,
            empty_message="There is no transcript to copy.",
            done_message="Transcript copied.",
        )

    def copy_response(self) -> None:
        self._copy_view_text(
            self.response_view,
            empty_message="There is no AI response to copy.",
            done_message="Response copied.",
        )

    def clear_all(self) -> None:
        self._stop_dictation_for_action()
        self.stop_current_work()
        # A fresh start includes forgetting the conversation thread: the model
        # shouldn't carry context from a cleared transcript into the next turn.
        self._conversation_history.clear()
        self._pending_user_generation = None
        self._set_text(self.transcript_view, "")
        self._set_text(self.response_view, "")
        self._set_status("Ready")

    def _model_size_gb(self, model: str) -> float:
        # Weight size of the selected model: Ollama's own figure when it is
        # reachable, the catalog's estimate when it is not. An unknown model
        # sizes as 0.0, which only ever makes the context more generous, never
        # tighter, and hardware_limit then stays silent rather than guessing.
        size_bytes = self._model_sizes.get(model)
        if size_bytes:
            return size_bytes / 1024**3
        wanted = model.casefold()
        for entry in MODEL_CATALOG:
            if entry.name.casefold() == wanted:
                return entry.approx_gb
        return 0.0

    def ask_ai(self, prompt: str | None = None) -> None:
        self._stop_dictation_for_action()
        if prompt is None:
            prompt = self._get_text(self.transcript_view)
        else:
            if self.conversation_active:
                # Keep the exchange visible while talking hands-free: each new
                # question adds a line instead of wiping the conversation.
                existing = self._get_text(self.transcript_view)
                self._set_text(self.transcript_view, f"{existing}\n{prompt}" if existing else prompt)
            else:
                self._set_text(self.transcript_view, prompt)
        if not prompt:
            self._toast("Speak or type something first.")
            return
        if not self.settings.ollama_model:
            self._refresh_ollama_models()
            self._toast("No Ollama model is selected.")
            return

        self.query_cancel.set()
        cancel_event = threading.Event()
        self.query_cancel = cancel_event
        self._query_generation += 1
        generation = self._query_generation

        # In conversation mode the question joins the running thread of turns;
        # a plain dictation/typed question stays a single-shot prompt.
        if self.conversation_active:
            if not self._conversation_history:
                self._conversation_history.append({"role": "system", "content": CONVERSATION_SYSTEM_PROMPT})
            self._conversation_history.append({"role": "user", "content": prompt})
            messages: list[dict[str, str]] | None = list(self._conversation_history)
            # Consent is the setting, so context_for returns nothing while
            # memory_enabled is off; when it does return something, the remembered
            # turns join the chat as extra context ahead of the live thread.
            try:
                remembered = self.memory.context_for(prompt)
            except Exception as exc:  # noqa: BLE001 - memory must never break a reply
                logging.debug("memory: retrieval failed: %s", exc)
                remembered = []
            if remembered:
                messages = [*remembered, *messages]
            self._pending_user_generation = generation
        else:
            messages = None
            self._pending_user_generation = None

        model = self.settings.ollama_model
        endpoint = self.settings.ollama_url
        # Size the context to the machine instead of accepting Ollama's own
        # default, and state the hardware limit before the request starts rather
        # than after it crawls. Nothing is sized until detection reports a real
        # memory figure, and no latency figure is claimed: none was measured.
        model_gb = self._model_size_gb(model)
        num_ctx: int | None = None
        limit: str | None = None
        if self._available_gb is not None:
            num_ctx = context_tokens(self._available_gb, model_gb)
            limit = hardware_limit(
                self._available_gb,
                self._memory_source,
                model,
                model_gb,
                self._suggested_models,
            )
        self._set_text(self.response_view, "")
        self.ask_button.set_sensitive(False)
        status = f"Asking {model}…"
        if limit is not None:
            self._toast(limit)
            status = f"{status} {limit}"
        self._set_status(status, busy=True)
        self._start_gpu_monitor()

        # Batch streamed chunks so the main loop schedules at most one idle
        # callback per batch instead of one per token chunk.
        pending_chunks: list[str] = []

        def flush_chunks() -> None:
            if pending_chunks:
                batch = "".join(pending_chunks)
                pending_chunks.clear()
                idle(self._append_response, batch, generation, cancel_event)

        def on_chunk(chunk: str) -> None:
            pending_chunks.append(chunk)
            if len(pending_chunks) >= 8:
                flush_chunks()

        # The server reports its own token count and durations on the last
        # stream event; keep them so a finished answer can say how fast it
        # was written instead of staying silent about speed.
        stats_seen: list[GenerationStats] = []

        def worker() -> None:
            try:
                client = OllamaClient(endpoint)
                answer = client.generate_stream(
                    model=model,
                    prompt=prompt,
                    cancel_event=cancel_event,
                    on_chunk=on_chunk,
                    messages=messages,
                    num_ctx=num_ctx,
                    keep_alive_seconds=300.0,
                    on_stats=stats_seen.append,
                )
                flush_chunks()
                idle(
                    self._on_query_finished,
                    answer,
                    generation,
                    cancel_event,
                    speed_sentence(stats_seen[-1] if stats_seen else None),
                )
            except OllamaError as exc:
                flush_chunks()
                idle(self._on_query_error, str(exc), generation, cancel_event)

        threading.Thread(target=worker, name=f"ollama-query-{generation}", daemon=True).start()

    def _query_is_current(self, generation: int, cancel_event: threading.Event) -> bool:
        return generation == self._query_generation and cancel_event is self.query_cancel

    def _append_response(self, batch: str, generation: int, cancel_event: threading.Event) -> bool:
        if not self._query_is_current(generation, cancel_event) or cancel_event.is_set():
            return False
        buffer = self.response_view.get_buffer()
        buffer.insert(buffer.get_end_iter(), batch)
        self._scroll_to_end(self.response_view)
        return False

    def _on_query_finished(
        self,
        answer: str,
        generation: int,
        cancel_event: threading.Event,
        speed: str = "",
    ) -> bool:
        if not self._query_is_current(generation, cancel_event):
            return False
        self.ask_button.set_sensitive(True)
        if (
            self.conversation_active
            and self._conversation_history
            and self._pending_user_generation == generation
        ):
            # This turn was abandoned (a spoken "cancel" or the Stop button),
            # or its answer was lost: undo the user turn pushed when it started
            # so the model's history stays coherent.
            self._conversation_history.pop()
        self._pending_user_generation = None
        if cancel_event.is_set():
            self._set_status("AI request stopped.")
            return False
        self._set_status(f"AI response complete — {speed}" if speed else "AI response complete.")
        # A thinking model streams its scratchpad in with the reply. Replace
        # what was streamed with just the answer, so the chain of thought is
        # neither left on screen nor read aloud in conversation mode.
        spoken = strip_reasoning(answer)
        if spoken != answer:
            buffer = self.response_view.get_buffer()
            buffer.set_text(spoken)
            self._scroll_to_end(self.response_view)
        if spoken and self.conversation_active:
            self._conversation_history.append({"role": "assistant", "content": spoken})
            self._conversation_speak(spoken)
            self._remember_turn(spoken)
        elif answer and self.settings.auto_speak:
            self.speak_response()
        return False

    def _remember_turn(self, reply: str) -> None:
        # The opt-in memory of what was said: the question is still the last
        # user turn in the history when the answer lands. record() itself is
        # silent while memory_enabled is off, and never raises out of here.
        prompt = ""
        for entry in reversed(self._conversation_history):
            if entry.get("role") == "user":
                prompt = entry.get("content", "")
                break
        if not prompt:
            return
        try:
            self.memory.record(
                prompt,
                reply,
                kind="conversation",
                provenance={"channel": "conversation", "model": self.settings.ollama_model},
            )
        except Exception as exc:  # noqa: BLE001 - memory must never break a reply
            logging.debug("memory: could not record the turn: %s", exc)

    def _on_query_error(
        self, error: str, generation: int, cancel_event: threading.Event
    ) -> bool:
        if not self._query_is_current(generation, cancel_event) or cancel_event.is_set():
            return False
        self.ask_button.set_sensitive(True)
        if (
            self.conversation_active
            and self._conversation_history
            and self._pending_user_generation == generation
        ):
            # The turn produced no usable answer, so it must not sit in the
            # conversation history as an unanswered question with no reply.
            self._conversation_history.pop()
        self._pending_user_generation = None
        self._toast(error)
        self._set_status(self._conversation_idle_status() if self.conversation_active else "AI request failed.")
        return False

    def speak_response(self) -> None:
        text = self._get_text(self.response_view) or self._get_text(self.transcript_view)
        if not text:
            self._toast("There is no text to speak.")
            return
        self._set_status("Starting speech…", busy=True)
        self.speech.speak(
            text,
            self.settings.tts_rate,
            self.settings.tts_voice,
            on_started=lambda: idle(self._set_status, "Speaking…", True),
            on_done=lambda: idle(self._set_status, "Ready"),
            on_error=lambda error: idle(self._speech_error, error),
        )

    def _speech_error(self, error: str) -> bool:
        self._set_status("Speech playback failed.")
        self._toast(error)
        return False

    # --- pi continuation -------------------------------------------------

    def show_pi_status(self) -> None:
        """Read-only pi status plus suggested next actions.

        The only commands this can run are git's own inspection commands, and
        only for a project inside the allowlist; the result is text in the
        response pane, never an action on the project.
        """
        if self._pi_running:
            self._toast("A pi run is already in progress.")
            return
        project = self.settings.pi_project
        if not project:
            self._set_text(
                self.response_view,
                "pi continuation is off: no project is set.\n"
                "Pick one in Preferences → pi continuation, together with the directories it may work in.",
            )
            self._set_status("pi status: no project set.")
            return
        if not project_allowed(project, self.settings.pi_allowed_dirs):
            allowed = ", ".join(self.settings.pi_allowed_dirs) or "(none)"
            self._set_text(
                self.response_view,
                f"pi: {project} is not inside an allowed directory.\n"
                f"Allowed directories: {allowed}\n"
                "Nothing was run.",
            )
            self._set_status("pi status: project not allowed.")
            self.pi_audit.record("status-refused", detail=f"project={project}")
            return

        self._set_status("Checking pi status…", busy=True)
        self._pi_status_generation += 1
        generation = self._pi_status_generation
        transcript = self._get_text(self.transcript_view)
        allowed_dirs = list(self.settings.pi_allowed_dirs)

        def worker() -> None:
            status = read_only_status(project, allowed_dirs=allowed_dirs)
            suggestions = suggested_next_actions(status, transcript)
            idle(self._apply_pi_status, status, suggestions, generation)

        threading.Thread(target=worker, name="pi-status", daemon=True).start()

    def _apply_pi_status(self, status, suggestions: list[str], generation: int) -> bool:
        if generation != self._pi_status_generation:
            return False
        lines = [f"Project: {status.project}"]
        if status.error:
            lines.append(f"Status: {status.error}")
        else:
            lines.append(f"Branch: {status.branch or '(no commits yet)'}")
            if status.dirty:
                lines.append(f"Changes: {len(status.changed_files)} uncommitted file(s)")
            else:
                lines.append("Changes: clean")
            if status.recent_commits:
                lines.append("Recent commits:")
                lines.extend(f"  - {commit}" for commit in status.recent_commits)
            if status.diffstat:
                lines.append(f"Unstaged diff: {status.diffstat.splitlines()[-1]}")
        lines.append("")
        lines.append("Suggested next actions:")
        lines.extend(f"  - {line}" for line in suggestions)
        self._set_text(self.response_view, "\n".join(lines))
        self._set_status("pi status ready (read-only).")
        self.pi_audit.record("status", detail=f"project={status.project}")
        return False

    def continue_with_pi(self, *, auto: bool = False) -> None:
        """Run one supervised continuation of the project through the pi CLI.

        Gated twice: the feature must be enabled, and the project must sit
        inside the allowlist. The automatic hook (``auto``) additionally needs
        the auto-run switch. Either way the run is killable, time-bounded,
        audited, checkpointed, and never trusts project-local files.
        """
        if auto and not self.settings.pi_auto_run:
            return
        if not self.settings.pi_enabled:
            if not auto:
                self._toast("pi continuation is off — turn it on in Preferences → pi continuation first.")
                self._set_status("pi continuation is off.")
            return
        if self._pi_running:
            if not auto:
                self._toast("A pi run is already in progress.")
            return

        project = self.settings.pi_project
        allowed_dirs = list(self.settings.pi_allowed_dirs)
        if not project or not project_allowed(project, allowed_dirs):
            if not auto:
                self._toast("The pi project is not inside an allowed directory — nothing was run.")
            self._set_status("pi continuation refused: project not allowed.")
            self.pi_audit.record("run-refused", detail=f"project={project or '(unset)'}")
            return

        message = self._get_text(self.transcript_view)
        if not message:
            if not auto:
                self._toast("Say or type the next step first.")
            return

        stop_event = threading.Event()
        self.pi_stop = stop_event
        self._pi_running = True
        self._pi_paused = False
        self.pi_button.set_sensitive(False)

        plan = self.pi_plan.load()
        steps = plan.get("steps") or [message]
        session = plan.get("session_id", "")
        self.pi_plan.save(project=project, steps=steps, session_id=session)

        # pi has no ``--dir``: the working directory ``run_continuation`` sets
        # is what places the run inside the allowed project. The run is also
        # ephemeral (``--no-session``), so pi's own context is not carried over
        # between steps — the plan file is what remembers them, and the session
        # id of each run is still recorded for traceability.
        argv = continuation_argv(
            message,
            provider=self.settings.pi_provider,
            model=self.settings.pi_model,
        )
        self.pi_audit.record("run", argv=argv, detail=f"project={project}")
        self._set_text(self.response_view, "")
        self._set_status("pi running…", busy=True)

        def worker() -> None:
            try:
                result = run_continuation(
                    argv,
                    cwd=project,
                    timeout=PI_RUN_TIMEOUT_SECONDS,
                    stop_event=stop_event,
                    allowed_dirs=allowed_dirs,
                )
            except PiAgentError as exc:
                idle(self._on_pi_error, str(exc), message)
                return
            idle(self._on_pi_finished, result, message)

        threading.Thread(target=worker, name="pi-continuation", daemon=True).start()

    def _maybe_auto_continue(self) -> None:
        """Automatic hook: it only ever calls the fully gated continuation."""
        self.continue_with_pi(auto=True)

    def _on_pi_finished(self, result, step: str) -> bool:
        self._pi_running = False
        self.pi_stop = None
        self._pi_paused = False
        self.pi_button.set_sensitive(True)

        if result.stopped:
            outcome = "stopped"
            self._set_status("pi paused.")
            self._toast("Paused — nothing runs again until you press pi.")
        elif result.timed_out:
            outcome = "timed-out"
            self._set_status("pi run timed out.")
        elif result.returncode != 0:
            outcome = "failed"
            self._set_status("pi run failed.")
        else:
            outcome = "finished"
            self._set_status("pi run complete.")

        body = parse_reply_text(result.stdout)
        if result.stderr:
            body = f"{body}\n{result.stderr}".strip() if body else result.stderr
        self._set_text(self.response_view, body or "(pi produced no output)")

        self.pi_plan.checkpoint(
            project=self.settings.pi_project,
            step=step,
            session_id=result.session_id,
            status=outcome,
        )
        self.pi_audit.record(
            outcome,
            detail=f"exit={result.returncode} session={result.session_id or '(none)'}",
        )
        return False

    def _on_pi_error(self, error: str, step: str) -> bool:
        self._pi_running = False
        self.pi_stop = None
        self.pi_button.set_sensitive(True)
        self._toast(error)
        self._set_text(self.response_view, f"pi did not run.\n{error}")
        self._set_status("pi continuation failed.")
        self.pi_plan.checkpoint(
            project=self.settings.pi_project, step=step, status="error"
        )
        self.pi_audit.record("error", detail=error[:120])
        return False

    def stop_current_work(self) -> None:
        if self.listening:
            self.stop_recording()
        if self.conversation_active:
            self.stop_conversation_mode()
        if self._installing:
            self._install_cancel.set()
        # Pause also kills the supervised pi run: the child process is
        # terminated, and the status line says "Paused" rather than pretending
        # the work finished.
        if self._pi_running and self.pi_stop is not None:
            self.pi_stop.set()
            self._pi_paused = True
        self.query_cancel.set()
        self._query_generation += 1
        self.speech.stop()
        self.ask_button.set_sensitive(True)
        self._set_status("Paused." if self._pi_paused else "Stopped.")

    @staticmethod
    def _gtk_theme_prefers_dark() -> bool:
        gtk_settings = Gtk.Settings.get_default()
        if gtk_settings is None:
            return False
        if gtk_settings.find_property("gtk-application-prefer-dark-theme") is not None:
            if bool(gtk_settings.get_property("gtk-application-prefer-dark-theme")):
                return True
        if gtk_settings.find_property("gtk-theme-name") is not None:
            theme_name = str(gtk_settings.get_property("gtk-theme-name") or "")
            return "dark" in theme_name.casefold()
        return False

    def _apply_appearance(self) -> None:
        appearance = self.settings.appearance
        if appearance == "dark":
            scheme = Adw.ColorScheme.FORCE_DARK
        elif appearance == "light":
            scheme = Adw.ColorScheme.FORCE_LIGHT
        elif self.style_manager.get_system_supports_color_schemes():
            scheme = Adw.ColorScheme.PREFER_LIGHT
        elif self._gtk_theme_prefers_dark():
            scheme = Adw.ColorScheme.PREFER_DARK
        else:
            scheme = Adw.ColorScheme.PREFER_LIGHT
        self.style_manager.set_color_scheme(scheme)

    def _build_preferences_dialog(
        self,
    ) -> tuple[Adw.PreferencesDialog, Gtk.Button, Gtk.Button, dict[str, Gtk.Widget]]:
        dialog = Adw.PreferencesDialog()
        dialog.set_title("Preferences")
        if hasattr(dialog, "set_content_width"):
            dialog.set_content_width(820)
        else:
            dialog.set_size_request(820, -1)

        # One page per topic so settings don't share one long crammed column:
        # the dialog renders a sidebar with a row per page.
        appearance_page = Adw.PreferencesPage(title="Appearance", icon_name="color-select-symbolic")
        appearance_page.set_description("How the window looks on your desktop.")
        appearance_group = Adw.PreferencesGroup()
        appearance_page.add(appearance_group)
        appearance_row = Adw.ComboRow(
            title="Color scheme",
            subtitle="Follow the desktop or choose an explicit light or dark appearance",
        )
        appearance_row.set_model(Gtk.StringList.new(APPEARANCE_LABELS))
        appearance_row.set_selected(APPEARANCE_VALUES.index(self.settings.appearance))
        appearance_group.add(appearance_row)
        dialog.add(appearance_page)

        speech_page = Adw.PreferencesPage(title="Speech recognition", icon_name="microphone-sensitivity-high-symbolic")
        speech_page.set_description("How spoken input is transcribed.")
        speech_group = Adw.PreferencesGroup()
        speech_page.add(speech_group)

        whisper_row = Adw.ComboRow(title="Whisper model", subtitle="Smaller models use less memory and start faster")
        whisper_model = Gtk.StringList.new(WHISPER_MODELS)
        whisper_row.set_model(whisper_model)
        try:
            whisper_row.set_selected(WHISPER_MODELS.index(self.settings.whisper_model))
        except ValueError:
            whisper_row.set_selected(1)
        speech_group.add(whisper_row)

        mic_names = [device.name for device in self.devices] or ["Default microphone"]
        selected_mic = next(
            (index for index, device in enumerate(self.devices) if device.identifier == self.settings.microphone_id),
            0,
        )
        mic_row = Adw.ComboRow(
            title="Microphone source",
            subtitle=mic_names[selected_mic],
        )
        mic_row.set_model(Gtk.StringList.new(mic_names))
        mic_row.set_factory(string_item_factory(wrap=False, width_chars=42))
        mic_row.set_list_factory(string_item_factory(wrap=True, width_chars=68))
        mic_row.set_selected(selected_mic)
        mic_row.set_tooltip_text(mic_names[selected_mic])

        def update_mic_description(row, _property) -> None:
            index = min(row.get_selected(), len(mic_names) - 1)
            full_name = mic_names[index]
            row.set_subtitle(full_name)
            row.set_tooltip_text(full_name)

        mic_row.connect("notify::selected", update_mic_description)
        speech_group.add(mic_row)
        dialog.add(speech_page)

        ai_page = Adw.PreferencesPage(title="Local AI", icon_name="system-run-symbolic")
        ai_page.set_description("The Ollama server that answers questions on this machine.")
        ai_group = Adw.PreferencesGroup()
        ai_page.add(ai_group)
        model_names = self.ollama_models or ["No models found"]
        ai_row = Adw.ComboRow(
            title="Ollama model",
            subtitle=f"{self._hardware_summary}\n{self._platform_summary}",
        )
        ai_row.set_model(Gtk.StringList.new(model_names))
        if self.settings.ollama_model in model_names:
            ai_row.set_selected(model_names.index(self.settings.ollama_model))
        ai_group.add(ai_row)

        endpoint_row = Adw.EntryRow(title="Ollama address")
        endpoint_row.set_text(self.settings.ollama_url)
        ai_group.add(endpoint_row)

        auto_speak_row = Adw.SwitchRow(title="Speak AI responses automatically")
        auto_speak_row.set_active(self.settings.auto_speak)
        ai_group.add(auto_speak_row)

        install_row = Adw.ActionRow(
            title="Install or update Ollama",
            subtitle="Downloads the latest installer from ollama.com and runs it with a password prompt",
        )
        install_button = Gtk.Button(label="Install", valign=Gtk.Align.CENTER)
        install_button.connect("clicked", lambda *_: self._start_ollama_install())
        install_row.add_suffix(install_button)
        ai_group.add(install_row)

        manage_row = Adw.ActionRow(title="Pull or remove models")
        manage_button = Gtk.Button(label="Manage models…", valign=Gtk.Align.CENTER)
        manage_button.connect("clicked", lambda *_: self._show_model_manager())
        manage_row.add_suffix(manage_button)
        ai_group.add(manage_row)
        dialog.add(ai_page)

        pi_page = Adw.PreferencesPage(title="pi continuation", icon_name="system-run-symbolic")
        pi_page.set_description(
            "Hand one supervised step of a project to the pi coding agent. Off by default."
        )
        pi_group = Adw.PreferencesGroup(
            description=(
                "Runs stay inside the directories you allow, are written to an audit log, "
                "can be paused at any time, and never trust project-local files."
            ),
        )
        pi_page.add(pi_group)

        enabled_row = Adw.SwitchRow(
            title="Continue projects with pi",
            subtitle="Off means no pi run can start",
        )
        enabled_row.set_active(self.settings.pi_enabled)
        pi_group.add(enabled_row)

        auto_row = Adw.SwitchRow(
            title="Continue automatically when a transcript finishes",
            subtitle="Needs the switch above too, and still only inside the allowed directories",
        )
        auto_row.set_active(self.settings.pi_auto_run)
        pi_group.add(auto_row)

        project_row = Adw.EntryRow(title="Project to continue")
        project_row.set_text(self.settings.pi_project)
        pi_group.add(project_row)

        dirs_row = Adw.EntryRow(title="Allowed project directories")
        # Adw.EntryRow has no subtitle property (measured on libadwaita 1.10),
        # so the separator hint lives in the tooltip.
        dirs_row.set_tooltip_text("Separated by ':' — an empty list means nothing may be touched")
        dirs_row.set_text(os.pathsep.join(self.settings.pi_allowed_dirs))
        pi_group.add(dirs_row)

        model_row = Adw.EntryRow(title="pi model")
        model_row.set_tooltip_text("as pi names it — blank uses its default")
        model_row.set_text(self.settings.pi_model)
        pi_group.add(model_row)

        provider_row = Adw.EntryRow(title="pi provider")
        provider_row.set_tooltip_text("only needed when the model name is ambiguous")
        provider_row.set_text(self.settings.pi_provider)
        pi_group.add(provider_row)
        dialog.add(pi_page)

        conversation_page = Adw.PreferencesPage(title="Conversation mode", icon_name="microphone-sensitivity-muted-symbolic")
        conversation_page.set_description("Hands-free exchanges: say the wake word, then your question.")
        conversation_group = Adw.PreferencesGroup(
            description="Say the wake word to start talking, then ask something — it's transcribed and sent to the Ollama model automatically.",
        )
        conversation_page.add(conversation_group)
        wake_word_row = Adw.EntryRow(title="Wake word")
        wake_word_row.set_text(self.settings.wake_word)
        conversation_group.add(wake_word_row)
        dialog.add(conversation_page)

        voice_page = Adw.PreferencesPage(title="Speech output", icon_name="audio-volume-high-symbolic")
        voice_page.set_description("The voice that reads AI responses aloud.")
        voice_group = Adw.PreferencesGroup()
        voice_page.add(voice_group)
        voice_row = Adw.ComboRow(
            title="Voice",
            subtitle="Natural online voice with automatic offline fallback",
        )
        voice_row.set_model(Gtk.StringList.new([label for label, _voice in TTS_VOICES]))
        voice_ids = [voice_id for _label, voice_id in TTS_VOICES]
        voice_row.set_selected(
            voice_ids.index(self.settings.tts_voice) if self.settings.tts_voice in voice_ids else 0
        )
        voice_group.add(voice_row)
        rate_row = Adw.SpinRow.new_with_range(80, 350, 5)
        rate_row.set_title("Speaking rate")
        rate_row.set_value(self.settings.tts_rate)
        voice_group.add(rate_row)
        dialog.add(voice_page)

        # Adw.PreferencesDialog has no button bar of its own (measured on
        # libadwaita 1.10: no response API, only close()), so the explicit
        # Apply/OK live in a trailing page, same ActionRow+suffix pattern as
        # the Install and Manage rows above.
        actions_page = Adw.PreferencesPage(title="Actions", icon_name="document-save-symbolic")
        actions_page.set_description("Apply saves the choices and keeps this window open; OK saves and closes it.")
        actions_group = Adw.PreferencesGroup()
        actions_page.add(actions_group)
        save_row = Adw.ActionRow(
            title="Save your changes",
            subtitle="Closing the window also saves",
        )
        apply_button = Gtk.Button(label="Apply", valign=Gtk.Align.CENTER)
        ok_button = Gtk.Button(label="OK", valign=Gtk.Align.CENTER)
        save_row.add_suffix(apply_button)
        save_row.add_suffix(ok_button)
        actions_group.add(save_row)
        dialog.add(actions_page)

        rows: dict[str, Gtk.Widget] = {
            "appearance": appearance_row,
            "whisper": whisper_row,
            "mic": mic_row,
            "ai": ai_row,
            "endpoint": endpoint_row,
            "auto_speak": auto_speak_row,
            "wake_word": wake_word_row,
            "voice": voice_row,
            "rate": rate_row,
            "enabled": enabled_row,
            "auto": auto_row,
            "project": project_row,
            "dirs": dirs_row,
            "model": model_row,
            "provider": provider_row,
        }

        def apply_preferences(_button) -> None:
            self._commit_preferences(rows)
            self._toast("Preferences saved.")

        def ok_preferences(_button) -> None:
            self._commit_preferences(rows)
            dialog.close()

        apply_button.connect("clicked", apply_preferences)
        ok_button.connect("clicked", ok_preferences)
        dialog.connect("closed", self._save_preferences, rows)
        return dialog, apply_button, ok_button, rows

    def show_preferences(self) -> None:
        dialog, _apply_button, _ok_button, _rows = self._build_preferences_dialog()
        dialog.present(self)

    def _save_preferences(self, _dialog, rows) -> None:
        self._commit_preferences(rows)

    def _commit_preferences(self, rows) -> None:
        new_whisper = WHISPER_MODELS[rows["whisper"].get_selected()]
        if self.devices:
            device = self.devices[min(rows["mic"].get_selected(), len(self.devices) - 1)]
            self.settings.microphone_id = device.identifier
            self.settings.microphone_name = device.name
        if self.ollama_models:
            self.settings.ollama_model = self.ollama_models[min(rows["ai"].get_selected(), len(self.ollama_models) - 1)]
        self.settings.ollama_url = rows["endpoint"].get_text().strip()
        self.settings.auto_speak = rows["auto_speak"].get_active()
        self.settings.wake_word = rows["wake_word"].get_text().strip()
        self.settings.appearance = APPEARANCE_VALUES[rows["appearance"].get_selected()]
        self.settings.tts_voice = TTS_VOICES[rows["voice"].get_selected()][1]
        self.settings.tts_rate = int(rows["rate"].get_value())
        self.settings.pi_enabled = rows["enabled"].get_active()
        self.settings.pi_auto_run = rows["auto"].get_active()
        self.settings.pi_project = rows["project"].get_text().strip()
        self.settings.pi_allowed_dirs = [
            part.strip() for part in rows["dirs"].get_text().split(os.pathsep) if part.strip()
        ]
        self.settings.pi_model = rows["model"].get_text().strip()
        self.settings.pi_provider = rows["provider"].get_text().strip()
        self.config_store.save(self.settings)
        self._apply_appearance()
        self.pi_button.set_sensitive(self.settings.pi_enabled)
        if new_whisper != self.settings.whisper_model:
            self._load_whisper(new_whisper)
        self._refresh_ollama_models()

    def show_shortcuts(self) -> None:
        builder = Gtk.Builder.new_from_string(
            """
            <interface>
              <object class="GtkShortcutsWindow" id="shortcuts">
                <property name="modal">true</property>
                <child>
                  <object class="GtkShortcutsSection">
                    <property name="section-name">general</property>
                    <property name="title">General</property>
                    <child>
                      <object class="GtkShortcutsGroup">
                        <property name="title">Actions</property>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Start or stop dictation</property><property name="accelerator">&lt;Control&gt;r</property></object></child>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Start or stop conversation mode</property><property name="accelerator">&lt;Control&gt;&lt;Shift&gt;r</property></object></child>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Ask AI</property><property name="accelerator">&lt;Control&gt;Return</property></object></child>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Copy transcript</property><property name="accelerator">&lt;Control&gt;&lt;Shift&gt;c</property></object></child>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Copy AI response</property><property name="accelerator">&lt;Control&gt;&lt;Shift&gt;v</property></object></child>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Clear</property><property name="accelerator">&lt;Control&gt;l</property></object></child>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Preferences</property><property name="accelerator">&lt;Control&gt;comma</property></object></child>
                      </object>
                    </child>
                  </object>
                </child>
              </object>
            </interface>
            """,
            -1,
        )
        window = builder.get_object("shortcuts")
        window.set_transient_for(self)
        window.present()

    def do_close_request(self) -> bool:
        self.stop_current_work()
        self._stop_gpu_monitor()
        self.audio.stop()
        self.config_store.save(self.settings)
        return False
