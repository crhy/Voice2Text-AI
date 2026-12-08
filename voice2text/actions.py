

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any, Protocol

SCHEMA_VERSION = 1

# Safe adapters: open a page, play a stream, search for a phrase.
ADAPTERS = ("open-url", "play-url", "search-text")
# Privileged adapters: recognised by the schema, never run without an opt-in.
PRIVILEGED_ADAPTERS = ("send-text", "delete-path", "spend-credit")
KNOWN_ADAPTERS = ADAPTERS + PRIVILEGED_ADAPTERS

PARAM_TYPES = ("url", "bookmark", "text")

# A placeholder captures one word, so this cap only guards fixed values.
MAX_PARAM_CHARS = 200

# Named bookmarks shipped with the app. The issue's "Bossanovaville" nickname
# is Soma FM's bossa-nova stream, served as an https playlist mpv can follow.
BOOKMARKS: dict[str, str] = {
    "bossnova": "https://somafm.com/m3u/bossa.m3u",
    "bossanovaville": "https://somafm.com/m3u/bossa.m3u",
    "ollama": "https://ollama.com/library",
    "github": "https://github.com/crhy/Voice2Text-AI",
}

_OPENER = "xdg-open"
_PLAYER = "mpv"
# Destructive actions go to the desktop trash, which is reversible: this module
# never builds a command that erases anything permanently.
_TRASH = ("gio", "trash", "--")


class ActionError(ValueError):
    """An action, phrase, parameter or stored payload is not usable."""


class ActionConflict(ActionError):
    """Two enabled triggers matched equally well; guessing is never correct."""


class _NeverExecuted:
    """Sentinel handed to plan(): it reports having run nothing, ever."""

    returncode = 0

    def poll(self) -> int:
        return self.returncode


_NEVER_EXECUTED = _NeverExecuted()


@dataclass(frozen=True, slots=True)
class Param:
    """A typed parameter of a trigger phrase.

    ``value`` is set for a fixed parameter baked into the action (the Bossanovaville
    stream URL, say); a ``<name>`` placeholder in the phrase captures the value
    from what the user said instead.
    """

    name: str
    type: str = "text"
    value: str = ""


@dataclass(frozen=True, slots=True)
class ActionSpec:
    """One programmable action: trigger phrase, parameters, adapter, policy."""

    id: str
    phrase: str
    params: tuple[Param, ...] = ()
    adapter: str = "open-url"
    confirm: bool = False
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class Match:
    """The result of matching an utterance against an action."""

    action: ActionSpec
    text: str
    params: dict[str, str]
    exact: bool = False


class _Placeholder(str):
    """Marks a phrase token that captures one spoken word."""

    __slots__ = ()


_PLACEHOLDER = re.compile(r"<\s*([a-z0-9_]+)\s*>")
_PUNCT = re.compile(r"[^\w\s]+")
_SPACES = re.compile(r"\s+")


def normalize_phrase(text: str) -> str:
    """Casefold, drop punctuation, collapse whitespace.

    ``<name>`` placeholders survive as single tokens; every other punctuation
    character becomes a space.
    """

    text = text.casefold()
    parts: list[str] = []
    pos = 0
    for match in _PLACEHOLDER.finditer(text):
        head = text[pos:match.start()]
        parts.append(_PUNCT.sub(" ", head))
        parts.append(f" <{match.group(1)}> ")
        pos = match.end()
    parts.append(_PUNCT.sub(" ", text[pos:]))
    return _SPACES.sub(" ", "".join(parts)).strip()


def _phrase_tokens(phrase: str) -> tuple[str, ...]:
    tokens: list[str] = []
    for token in normalize_phrase(phrase).split():
        if len(token) > 2 and token.startswith("<") and token.endswith(">"):
            tokens.append(_Placeholder(token[1:-1]))
        else:
            tokens.append(token)
    return tuple(tokens)


def _capture(action: ActionSpec, text: str) -> dict[str, str] | None:
    """Match the action's phrase against text, returning captured parameters."""

    tokens = _phrase_tokens(action.phrase)
    words = normalize_phrase(text).split()
    if not tokens or not words:
        return None

    params: dict[str, str] = {}
    index = 0
    for position, token in enumerate(tokens):
        if isinstance(token, _Placeholder):
            if position == len(tokens) - 1:
                # A trailing placeholder takes the rest of the utterance, so
                # "search for <text>" can capture a whole question.
                if index >= len(words):
                    return None
                params[str(token)] = " ".join(words[index:])
                index = len(words)
            else:
                if index >= len(words):
                    return None
                params[str(token)] = words[index]
                index += 1
        else:
            if index >= len(words) or words[index] != token:
                return None
            index += 1
    if index != len(words):
        # Words the phrase does not account for: this action does not match.
        return None
    return params


def _specificity(action: ActionSpec) -> tuple[int, int]:
    """How specific a trigger is: literal words first, then total length."""

    tokens = _phrase_tokens(action.phrase)
    literals = sum(1 for token in tokens if not isinstance(token, _Placeholder))
    return (literals, len(tokens))


def match_action(text: str, actions: Iterable[ActionSpec]) -> Match | None:
    """Return the single best enabled action for text, or None.

    An exact normalized phrase wins outright; otherwise the longest (most
    specific) matching trigger wins. Two triggers of equal specificity that both
    match raise ActionConflict instead of picking one.
    """

    candidates = [action for action in actions if action.enabled]
    if not candidates:
        return None

    normalized = normalize_phrase(text)
    if not normalized:
        return None

    exact = [action for action in candidates if normalize_phrase(action.phrase) == normalized]
    if len(exact) > 1:
        raise ActionConflict(
            f"actions {', '.join(sorted(action.id for action in exact))} share the trigger {normalized!r}"
        )
    if exact:
        action = exact[0]
        return Match(action, text, _capture(action, text) or {}, exact=True)

    scored = []
    for action in candidates:
        captured = _capture(action, text)
        if captured is not None:
            scored.append((_specificity(action), action, captured))
    if not scored:
        return None

    best = max(scored, key=lambda entry: entry[0])
    tied = [entry for entry in scored if entry[0] == best[0]]
    if len(tied) > 1:
        raise ActionConflict(
            "actions "
            + ", ".join(sorted(entry[1].id for entry in tied))
            + f" match {normalized!r} with equal specificity"
        )
    return Match(best[1], text, best[2])


def _clean(value: str, name: str) -> str:
    value = _SPACES.sub(" ", value).strip()
    if not value or len(value) > MAX_PARAM_CHARS or any(ord(char) < 32 for char in value):
        raise ActionError(f"parameter {name} must be 1-{MAX_PARAM_CHARS} printable characters")
    return value


def _http_url(url: str, name: str) -> str:
    if not url.startswith(("http://", "https://")):
        raise ActionError(f"{name} must be an http or https URL, got {url!r}")
    return url


def _quote(text: str) -> str:
    # Escapes everything a URL query cannot carry literally, so a spoken search
    # phrase cannot smuggle extra query parameters into the URL.
    return re.sub(r"[^A-Za-z0-9._~-]", lambda match: f"%{ord(match.group(0)):02X}", text)


def _resolve(action: ActionSpec, params: dict[str, str]) -> dict[str, str]:
    """Apply each declared parameter's type to the value it carries."""

    resolved: dict[str, str] = {}
    for param in action.params:
        raw = params.get(param.name, param.value)
        if not raw:
            raise ActionError(f"action {action.id} is missing parameter {param.name}")
        value = _clean(raw, param.name)
        if param.type == "url":
            value = _http_url(value, f"action {action.id} parameter {param.name}")
        elif param.type == "bookmark":
            if value not in BOOKMARKS:
                raise ActionError(f"action {action.id} names unknown bookmark {value!r}")
            value = _http_url(BOOKMARKS[value], f"bookmark {value}")
        resolved[param.name] = value
    return resolved


def _adapter_input(action: ActionSpec, resolved: dict[str, str], required: str) -> str:
    """Pick the value an adapter consumes, by name or by being the only one."""

    value = resolved.get(required)
    if value is None and len(resolved) == 1:
        value = next(iter(resolved.values()))
    if not value:
        raise ActionError(f"adapter {action.adapter} needs a {required} parameter")
    return value


def argv_for(
    action: ActionSpec,
    params: dict[str, str],
    *,
    allow_privileged: bool = False,
) -> list[str]:
    """Build the argv list for an action: a list, never a shell string, never run."""

    if action.adapter in PRIVILEGED_ADAPTERS:
        if not allow_privileged:
            raise ActionError(
                f"action {action.id} uses privileged adapter {action.adapter}; it runs only "
                "when the caller explicitly permits privileged actions"
            )
        if not action.confirm:
            raise ActionError(f"privileged action {action.id} must require confirmation")
        resolved = _resolve(action, params)
        if action.adapter == "delete-path":
            target = _clean(resolved.get("path", ""), "path")
            if target.startswith(("/", "~")) or ".." in target.split("/"):
                raise ActionError(f"path {target!r} must stay inside the user's own files")
            return [*_TRASH, target]
        if action.adapter == "send-text":
            base = _http_url(resolved.get("url", ""), f"action {action.id} parameter url")
            body = _clean(resolved.get("text", ""), "text")
            return [_OPENER, f"{base}?text={_quote(body)}"]
        raise ActionError(f"privileged adapter {action.adapter} has no executable adapter here")

    resolved = _resolve(action, params)
    if action.adapter == "open-url":
        return [_OPENER, _http_url(_adapter_input(action, resolved, "url"), "url")]
    if action.adapter == "play-url":
        return [_PLAYER, "--no-terminal", _http_url(_adapter_input(action, resolved, "url"), "url")]
    if action.adapter == "search-text":
        return [_OPENER, f"https://duckduckgo.com/?q={_quote(_adapter_input(action, resolved, 'text'))}"]
    raise ActionError(f"unknown adapter {action.adapter!r}")


def plan(
    action: ActionSpec,
    text: str,
    *,
    process: Any = _NEVER_EXECUTED,
    allow_privileged: bool = False,
) -> list[str]:
    """Reversible test mode: the argv that *would* run, with nothing executed.

    ``process`` defaults to a sentinel that reports having started nothing; a
    live process handle is rejected, so a dry run stays observable and inert.
    """

    captured = _capture(action, text)
    if captured is None:
        raise ActionError(f"{text!r} does not trigger {action.id}")
    argv = argv_for(action, captured, allow_privileged=allow_privileged)
    if process.poll() is None:
        raise ActionError("plan() never executes: it reports argv, it does not run it")
    return argv


def starter_actions() -> list[ActionSpec]:
    """The small safe starter set shipped with the app."""

    return [
        ActionSpec(
            id="play-bossnova",
            phrase="play bossnova",
            params=(Param("url", "url", BOOKMARKS["bossnova"]),),
            adapter="play-url",
        ),
        ActionSpec(
            id="open-bookmark",
            phrase="open <bookmark>",
            params=(Param("bookmark", "bookmark"),),
            adapter="open-url",
        ),
        ActionSpec(
            id="search-text",
            phrase="search for <text>",
            params=(Param("text", "text"),),
            adapter="search-text",
        ),
    ]


def _entry_of(action: ActionSpec) -> dict[str, Any]:
    return {
        "id": action.id,
        "phrase": action.phrase,
        "params": [
            {"name": param.name, "type": param.type, "value": param.value}
            for param in action.params
        ],
        "adapter": action.adapter,
        "confirm": action.confirm,
        "enabled": action.enabled,
    }


class ActionStore:
    """Versioned action registry in ``$XDG_CONFIG_HOME/voice2text-ai/actions.json``."""

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
            path = base / "voice2text-ai" / "actions.json"
        self.path = path
        self.actions: list[ActionSpec] = []

    def load(self) -> list[ActionSpec]:
        self.actions = self.parse(self._read_file())
        return self.actions

    def _read_file(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def parse(self, payload: dict[str, Any]) -> list[ActionSpec]:
        """Validate a payload (from disk or from an export) into action specs."""

        schema = payload.get("schema", SCHEMA_VERSION)
        if schema != SCHEMA_VERSION:
            raise ActionError(f"actions schema {schema!r} is not supported")

        raw_actions = payload.get("actions", [])
        if not isinstance(raw_actions, list):
            raise ActionError("actions must be a list")

        actions = [self._action_from_entry(entry) for entry in raw_actions]
        self._check_ids(actions)
        return actions

    def import_json(self, payload: Any, *, replace: bool = False) -> list[ActionSpec]:
        """Merge an exported payload into the registry, refusing id clashes."""

        if isinstance(payload, str):
            payload = json.loads(payload)
        incoming = self.parse(payload if isinstance(payload, dict) else {})
        if replace:
            self.actions = incoming
        else:
            existing = {action.id for action in self.actions}
            clash = sorted(action.id for action in incoming if action.id in existing)
            if clash:
                raise ActionError(
                    f"actions already defined: {', '.join(clash)}; pass replace=True to overwrite"
                )
            self.actions = [*self.actions, *incoming]
        self.validate(self.actions)
        return self.actions

    def export_json(self, actions: list[ActionSpec] | None = None) -> str:
        actions = list(actions) if actions is not None else self.actions
        self.validate(actions)
        payload = {"schema": SCHEMA_VERSION, "actions": [_entry_of(action) for action in actions]}
        return json.dumps(payload, indent=2, sort_keys=True)

    def create(self, action: ActionSpec) -> list[ActionSpec]:
        if any(existing.id == action.id for existing in self.actions):
            raise ActionError(f"action id {action.id} already exists")
        self.validate([*self.actions, action])
        self.actions = [*self.actions, action]
        self.save(self.actions)
        return self.actions

    def edit(self, action_id: str, **changes: Any) -> list[ActionSpec]:
        """Change an action's wording or policy — never whether it is live."""

        if "enabled" in changes:
            raise ActionError("use enable() or disable() to change whether an action is live")
        allowed = {"phrase", "params", "adapter", "confirm"}
        unknown = set(changes) - allowed
        if unknown:
            raise ActionError(f"cannot change: {', '.join(sorted(unknown))}")

        updated: list[ActionSpec] = []
        for action in self.actions:
            if action.id != action_id:
                updated.append(action)
                continue
            fields = {
                "id": action.id,
                "phrase": changes.get("phrase", action.phrase),
                "params": changes.get("params", action.params),
                "adapter": changes.get("adapter", action.adapter),
                "confirm": changes.get("confirm", action.confirm),
                "enabled": action.enabled,
            }
            updated.append(ActionSpec(**fields))
        if not any(action.id == action_id for action in updated):
            raise ActionError(f"no action {action_id}")
        self.validate(updated)
        self.actions = updated
        self.save(self.actions)
        return self.actions

    def disable(self, action_id: str) -> list[ActionSpec]:
        return self._set_enabled(action_id, False)

    def enable(self, action_id: str) -> list[ActionSpec]:
        return self._set_enabled(action_id, True)

    def _set_enabled(self, action_id: str, enabled: bool) -> list[ActionSpec]:
        if not any(action.id == action_id for action in self.actions):
            raise ActionError(f"no action {action_id}")
        self.actions = [
            dc_replace(action, enabled=enabled) if action.id == action_id else action
            for action in self.actions
        ]
        self.save(self.actions)
        return self.actions

    def save(self, actions: list[ActionSpec] | None = None) -> None:
        actions = list(actions) if actions is not None else self.actions
        self.validate(actions)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_suffix(".tmp")
        temp_path.write_text(self.export_json(actions) + "\n", encoding="utf-8")
        temp_path.replace(self.path)
        self.actions = actions

    def validate(self, actions: list[ActionSpec]) -> None:
        self._check_ids(actions)
        for action in actions:
            if not action.id or not normalize_phrase(action.phrase):
                raise ActionError("every action needs an id and a non-empty trigger phrase")
            if not _phrase_tokens(action.phrase):
                raise ActionError(f"action {action.id} has a trigger phrase with no words")
            if action.adapter not in KNOWN_ADAPTERS:
                raise ActionError(f"action {action.id} uses unknown adapter {action.adapter!r}")
            if action.adapter in PRIVILEGED_ADAPTERS and not action.confirm:
                raise ActionError(f"privileged action {action.id} must require confirmation")
            placeholders = {
                str(token)
                for token in _phrase_tokens(action.phrase)
                if isinstance(token, _Placeholder)
            }
            names: set[str] = set()
            for param in action.params:
                if param.name in names:
                    raise ActionError(f"action {action.id} repeats parameter {param.name}")
                names.add(param.name)
                if param.type not in PARAM_TYPES:
                    raise ActionError(f"action {action.id} parameter {param.name} has bad type")
                if param.name not in placeholders and not param.value:
                    raise ActionError(
                        f"action {action.id} parameter {param.name} is neither a placeholder in "
                        "the phrase nor a fixed value"
                    )
                if param.value:
                    value = _clean(param.value, param.name)
                    if param.type == "url":
                        _http_url(value, f"action {action.id} parameter {param.name}")
                    elif param.type == "bookmark" and value not in BOOKMARKS:
                        raise ActionError(f"action {action.id} references unknown bookmark {value!r}")

    def _check_ids(self, actions: list[ActionSpec]) -> None:
        seen: set[str] = set()
        for action in actions:
            if action.id in seen:
                raise ActionError(f"duplicate action id {action.id}")
            seen.add(action.id)

    def _action_from_entry(self, entry: Any) -> ActionSpec:
        if not isinstance(entry, dict):
            raise ActionError("each action must be an object")
        accepted = {"id", "phrase", "params", "adapter", "confirm", "enabled"}
        unknown = set(entry) - accepted
        if unknown:
            raise ActionError(f"unknown action keys: {', '.join(sorted(unknown))}")

        action_id = str(entry.get("id", "")).strip()
        phrase = str(entry.get("phrase", ""))
        if not action_id:
            raise ActionError("every action needs an id")
        if not normalize_phrase(phrase):
            raise ActionError(f"action {action_id} has an empty trigger phrase")

        adapter = str(entry.get("adapter", ""))
        if adapter not in KNOWN_ADAPTERS:
            raise ActionError(f"action {action_id} uses unknown adapter {adapter!r}")

        params: list[Param] = []
        for raw_param in entry.get("params", []):
            if not isinstance(raw_param, dict):
                raise ActionError(f"action {action_id} has a malformed parameter")
            name = str(raw_param.get("name", "")).strip()
            kind = str(raw_param.get("type", "text"))
            value = str(raw_param.get("value", ""))
            if not name:
                raise ActionError(f"action {action_id} has a parameter with no name")
            if kind not in PARAM_TYPES:
                raise ActionError(f"action {action_id} parameter {name} has bad type")
            if value:
                value = _clean(value, name)
                if kind == "url":
                    _http_url(value, f"action {action_id} parameter {name}")
                elif kind == "bookmark" and value not in BOOKMARKS:
                    raise ActionError(f"action {action_id} references unknown bookmark {value!r}")
            params.append(Param(name, kind, value))

        confirm = bool(entry.get("confirm", False))
        if adapter in PRIVILEGED_ADAPTERS and not confirm:
            raise ActionError(f"privileged action {action_id} must set confirm to true")

        return ActionSpec(
            id=action_id,
            phrase=phrase,
            params=tuple(params),
            adapter=adapter,
            confirm=confirm,
            enabled=bool(entry.get("enabled", True)),
        )


# ======================================================================
# The permissioned desktop-app registry (issue #23, part 6).
# ======================================================================


# The four apps the issue names. Availability is checked for these and only
# these; anything else installed on the desktop stays out of the registry.
APP_IDS: tuple[str, ...] = (
    "org.gimp.GIMP",
    "org.blender.Blender",
    "org.freecad.FreeCAD",
    "org.libreoffice.LibreOffice",
)

APP_NAMES: dict[str, str] = {
    "org.gimp.GIMP": "GIMP",
    "org.blender.Blender": "Blender",
    "org.freecad.FreeCAD": "FreeCAD",
    "org.libreoffice.LibreOffice": "LibreOffice",
}

# Every action that involves the other app has to start it, which for a Flatpak
# means the host-spawn permission the manifest already declares. Folder access
# is the part the user has to choose, so it is spelled as the bind flag itself.
LAUNCH_PERMISSION = "--talk-name=org.freedesktop.Flatpak"


def _permission(*flags: str) -> str:
    return " ".join((LAUNCH_PERMISSION, *flags))


@dataclass(slots=True, frozen=True)
class Action:
    app_id: str
    action_id: str
    title: str
    detail: str
    permission: str
    destructive: bool = False


# Read-only or export-only actions. Nothing here edits a project in place: the
# worst an export action may do is replace a file the user already named, and
# those are the only ones flagged ``destructive`` so the app can ask first.
ACTIONS: tuple[Action, ...] = (
    Action(
        "org.gimp.GIMP",
        "gimp.open-project",
        "Open this project file in GIMP",
        "Opens the image or .xcf you name so GIMP shows it while you dictate. "
        "GIMP only reads the file; nothing is written back.",
        _permission("--ro-bind=<GIMP project folder>"),
    ),
    Action(
        "org.gimp.GIMP",
        "gimp.export-caption",
        "Write the transcript as a new caption file",
        "Saves the transcript next to the image as a caption file that does not "
        "exist yet, so GIMP can place it later.",
        _permission("--bind=<GIMP export folder>"),
    ),
    Action(
        "org.gimp.GIMP",
        "gimp.overwrite-caption",
        "Replace an existing GIMP caption file",
        "Overwrites a caption file that is already in the export folder. The old "
        "text is gone afterwards, which is why this one is asked about first.",
        _permission("--bind=<GIMP export folder>"),
        destructive=True,
    ),
    Action(
        "org.blender.Blender",
        "blender.open-project",
        "Open this .blend file in Blender",
        "Opens the .blend you name so Blender shows the scene while you dictate. "
        "The file is only read.",
        _permission("--ro-bind=<Blender project folder>"),
    ),
    Action(
        "org.blender.Blender",
        "blender.list-project-files",
        "List the .blend files in a folder",
        "Reads a folder's names so you can dictate about the right scene without "
        "opening any of them.",
        _permission("--ro-bind=<Blender project folder>"),
    ),
    Action(
        "org.blender.Blender",
        "blender.export-notes",
        "Write the transcript as new notes beside the scene",
        "Saves the transcript as a new text file in the project's blend files "
        "folder, so the notes travel with the scene.",
        _permission("--bind=<Blender notes folder>"),
    ),
    Action(
        "org.freecad.FreeCAD",
        "freecad.open-project",
        "Open this .FCStd file in FreeCAD",
        "Opens the FreeCAD document you name so it is on screen while you dictate. "
        "The file is only read.",
        _permission("--ro-bind=<FreeCAD project folder>"),
    ),
    Action(
        "org.freecad.FreeCAD",
        "freecad.export-model",
        "Export the open model to a new STEP file",
        "Writes the model you are looking at to a STEP file that does not exist "
        "yet, so the geometry leaves the app without the app being touched again.",
        _permission("--bind=<FreeCAD export folder>"),
    ),
    Action(
        "org.freecad.FreeCAD",
        "freecad.export-transcript",
        "Write the transcript as a new file in the project folder",
        "Saves the transcript as a new text file beside the .FCStd, so the "
        "dictation and the model stay together.",
        _permission("--bind=<FreeCAD project folder>"),
    ),
    Action(
        "org.libreoffice.LibreOffice",
        "libreoffice.open-document",
        "Open this document in LibreOffice",
        "Opens the document you name so LibreOffice shows it while you dictate. "
        "The file is only read.",
        _permission("--ro-bind=<document folder>"),
    ),
    Action(
        "org.libreoffice.LibreOffice",
        "libreoffice.send-transcript",
        "Send the transcript to LibreOffice as a new document",
        "Saves the transcript as a new .odt you name, so it can be edited and "
        "printed from LibreOffice afterwards.",
        _permission("--bind=<document folder>"),
    ),
    Action(
        "org.libreoffice.LibreOffice",
        "libreoffice.overwrite-document",
        "Replace an existing LibreOffice document with the transcript",
        "Overwrites a document that already exists. Whatever was in it is gone "
        "afterwards, so this is confirmed before it is ever allowed.",
        _permission("--bind=<document folder>"),
        destructive=True,
    ),
)

_BY_ID: dict[str, Action] = {action.action_id: action for action in ACTIONS}
ACTION_IDS: frozenset[str] = frozenset(_BY_ID)


class SettingsLike(Protocol):
    """Anything with an ``allowed_actions`` list; ``config.Settings`` satisfies it."""

    allowed_actions: list[str]


@dataclass(slots=True, frozen=True)
class AppInstall:
    app_id: str
    name: str
    source: str  # "flatpak" or "desktop"


def _flatpak_applications() -> set[str]:
    """Application ids Flatpak already knows about, or an empty set.

    ``flatpak list`` only reads metadata that is already on disk: it never
    launches, installs or updates anything. A missing Flatpak, or one that
    answers nothing, simply means "fall back to the .desktop files".

    The import stays inside the function: the programmable-action layer above
    promises this module never carries a subprocess handle at import time.
    """
    import subprocess

    try:
        result = subprocess.run(
            ["flatpak", "list", "--columns=application"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    return _parse_flatpak_list(result.stdout)


def _parse_flatpak_list(output: str) -> set[str]:
    return {line.strip() for line in output.splitlines() if line.strip()}


def _desktop_dirs() -> tuple[Path, ...]:
    # The two application directories any non-Flatpak package installs into,
    # plus the Flatpak export trees: a Flatpak-installed app's .desktop file
    # lives there rather than in ~/.local/share/applications, so the fallback
    # has to look there too or it reports nothing on exactly the machines
    # this app ships to.
    return (
        Path("/usr/share/applications"),
        Path.home() / ".local/share/applications",
        Path("/var/lib/flatpak/exports/share/applications"),
        Path.home() / ".local/share/flatpak/exports/share/applications",
    )


def available_apps(
    *,
    flatpak_output: str | None = None,
    desktop_dirs: Sequence[Path] | None = None,
) -> list[AppInstall]:
    """Which of the four registry apps are installed, without launching anything.

    ``flatpak_output`` lets a caller (or a test) hand over the text of
    ``flatpak list --columns=application`` instead of running it; ``desktop_dirs``
    replaces the searched application directories.
    """
    installed_ids = _parse_flatpak_list(flatpak_output) if flatpak_output is not None else _flatpak_applications()
    dirs = tuple(desktop_dirs) if desktop_dirs is not None else _desktop_dirs()

    found: list[AppInstall] = []
    for app_id in APP_IDS:
        if app_id in installed_ids:
            found.append(AppInstall(app_id, APP_NAMES[app_id], "flatpak"))
            continue
        for directory in dirs:
            # Exact file name only: org.libreoffice.LibreOffice.base.desktop
            # is a different app's launcher, not evidence of LibreOffice's
            # registry entry, and org.blender.Blender.Codecs is a module.
            if (directory / f"{app_id}.desktop").is_file():
                found.append(AppInstall(app_id, APP_NAMES[app_id], "desktop"))
                break
    return found


def normalize_ids(values: object) -> list[str]:
    """Keep only ids this registry knows, deduplicated and sorted.

    A hand-edited or older config.json can hold anything under this key, so a
    value that is not a list of strings is treated as "nothing granted".
    """
    if isinstance(values, str) or not isinstance(values, (list, tuple)):
        return []
    clean = {item.strip() for item in values if isinstance(item, str)}
    return sorted(clean & ACTION_IDS)


def allowed_ids(settings: SettingsLike) -> tuple[str, ...]:
    """The granted ids, in registry order, unknown ones dropped."""
    return tuple(normalize_ids(getattr(settings, "allowed_actions", ())))


def allowed(settings: SettingsLike) -> list[Action]:
    """The actions the user has named, sorted by id. Empty unless granted."""
    return [_BY_ID[action_id] for action_id in allowed_ids(settings)]


def granted(settings: SettingsLike, action_id: str) -> Action | None:
    """The action behind a granted id, or None. Unknown ids are never accepted."""
    if action_id not in ACTION_IDS:
        return None
    if action_id not in allowed_ids(settings):
        return None
    return _BY_ID[action_id]


def grant(settings: SettingsLike, action_id: str) -> bool:
    """Name an action in the settings. Refuses ids the registry does not know."""
    if action_id not in ACTION_IDS:
        return False
    settings.allowed_actions = normalize_ids([*settings.allowed_actions, action_id])
    return True


def revoke(settings: SettingsLike, action_id: str) -> bool:
    """Drop a previously named action."""
    if action_id not in ACTION_IDS:
        return False
    settings.allowed_actions = normalize_ids(
        [item for item in settings.allowed_actions if item.strip() != action_id]
    )
    return True


def actions_for(app_id: str) -> list[Action]:
    """Every action belonging to one app, granted or not."""
    return [action for action in ACTIONS if action.app_id == app_id]


def availability_text(apps: Sequence[AppInstall]) -> str:
    return ", ".join(app.name for app in apps) or "none detected"


def granted_text(settings: SettingsLike) -> str:
    return ", ".join(action.action_id for action in allowed(settings)) or "none granted"


def describe(action: Action) -> str:
    """One line for the status area's tooltip: what it does and what it needs."""
    flag = "destructive — " if action.destructive else ""
    return f"{action.title} [{action.app_id}] {flag}{action.detail} needs {action.permission}"
