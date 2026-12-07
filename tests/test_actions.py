from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from voice2text import actions
from voice2text.actions import (
    Action,
    ActionConflict,
    ActionError,
    ActionSpec,
    ActionStore,
    Match,
    Param,
    argv_for,
    available_apps,
    match_action,
    normalize_phrase,
    plan,
    starter_actions,
)
from voice2text.config import ConfigStore, Settings


def test_normalize_phrase_drops_case_punctuation_and_whitespace() -> None:
    assert normalize_phrase("  Play   Bossnova!!  ") == "play bossnova"
    assert normalize_phrase("Open <Bookmark>, please") == "open <bookmark> please"
    assert normalize_phrase("don't — do this") == "don t do this"


def test_matching_is_case_and_punctuation_insensitive() -> None:
    actions_list = starter_actions()
    for text in ("play bossnova", "Play Bossnova!", "  PLAY   bossnova  "):
        match = match_action(text, actions_list)
        assert match is not None
        assert match.action.id == "play-bossnova"
        assert match.exact is True


def test_placeholder_captures_one_spoken_word() -> None:
    match = match_action("Open GitHub.", starter_actions())
    assert match is not None
    assert match.action.id == "open-bookmark"
    assert match.params == {"bookmark": "github"}
    assert match.exact is False


def test_placeholder_captures_the_rest_of_a_search_phrase() -> None:
    match = match_action("search for how far is the moon", starter_actions())
    assert match is not None
    assert match.params == {"text": "how far is the moon"}


def test_unrelated_speech_matches_nothing() -> None:
    assert match_action("hello there", starter_actions()) is None
    # A sentence that merely mentions a trigger must not fire it.
    assert match_action("ask me about opening github", starter_actions()) is None
    assert match_action("", starter_actions()) is None


def _similar_pair(*, enabled: bool = True) -> list[ActionSpec]:
    return [
        ActionSpec(id="open-site", phrase="open <site>", adapter="open-url", enabled=enabled),
        ActionSpec(id="open-page", phrase="open <page>", adapter="open-url", enabled=enabled),
    ]


def test_equal_specificity_conflicts_instead_of_guessing() -> None:
    with pytest.raises(ActionConflict):
        match_action("open docs", _similar_pair())


def test_disabled_actions_never_match() -> None:
    assert match_action("open docs", _similar_pair(enabled=False)) is None


def test_longest_matching_trigger_wins() -> None:
    broad = ActionSpec(id="play-thing", phrase="play <thing>", adapter="play-url")
    narrow = ActionSpec(id="play-today", phrase="play <thing> today", adapter="play-url")
    match = match_action("play bossnova today", [broad, narrow])
    assert match is not None and match.action.id == "play-today"
    # The broader trigger still answers on its own, and no conflict is raised.
    assert match_action("play bossnova", [broad, narrow]).action.id == "play-thing"


def test_starter_set_answers_the_issue_phrases() -> None:
    bossnova = match_action("play bossnova", starter_actions())
    assert bossnova is not None
    assert argv_for(bossnova.action, bossnova.params) == [
        "mpv",
        "--no-terminal",
        "https://somafm.com/m3u/bossa.m3u",
    ]

    bookmark = match_action("open github", starter_actions())
    assert bookmark is not None
    assert argv_for(bookmark.action, bookmark.params) == [
        "xdg-open",
        "https://github.com/crhy/Voice2Text-AI",
    ]


def test_argv_is_a_list_and_never_a_shell_string() -> None:
    match = match_action("search for rm -rf /; echo hi", starter_actions())
    assert match is not None
    argv = argv_for(match.action, match.params)
    assert isinstance(argv, list)
    assert all(isinstance(part, str) for part in argv)
    assert argv[0] == "xdg-open"
    # The dangerous words are percent-encoded inside one query argument.
    assert len(argv) == 2
    assert ";" not in argv[1] and " " not in argv[1]


def test_unknown_bookmark_is_refused_rather_than_opened() -> None:
    match = match_action("open not-a-bookmark", starter_actions())
    assert match is not None
    with pytest.raises(ActionError, match="unknown bookmark"):
        argv_for(match.action, match.params)


def test_the_module_itself_never_touches_a_subprocess() -> None:
    assert "subprocess" not in vars(actions)


def test_plan_is_a_reversible_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    class _NoShell:
        def __getattr__(self, name: str):
            raise AssertionError(f"plan() touched {name}")

    monkeypatch.setattr(actions, "subprocess", _NoShell(), raising=False)
    action = starter_actions()[0]
    argv = plan(action, "play bossnova")
    assert argv[0] == "mpv"
    assert "somafm.com" in argv[-1]


def test_plan_rejects_a_live_process_handle() -> None:
    class _LiveProcess:
        def poll(self) -> None:
            return None

    with pytest.raises(ActionError, match="never executes"):
        plan(starter_actions()[0], "play bossnova", process=_LiveProcess())


def test_plan_refuses_text_that_does_not_trigger_the_action() -> None:
    with pytest.raises(ActionError, match="does not trigger"):
        plan(starter_actions()[0], "play something else")


def test_privileged_actions_need_explicit_permission() -> None:
    destructive = ActionSpec(
        id="trash-file",
        phrase="trash <path>",
        params=(Param("path", "text"),),
        adapter="delete-path",
        confirm=True,
    )
    with pytest.raises(ActionError, match="privileged adapter"):
        argv_for(destructive, {"path": "notes/old.md"})

    argv = argv_for(destructive, {"path": "notes/old.md"}, allow_privileged=True)
    assert argv == ["gio", "trash", "--", "notes/old.md"]

    # Even when permitted, the path stays inside the user's own files.
    with pytest.raises(ActionError, match="user's own files"):
        argv_for(destructive, {"path": "/etc/passwd"}, allow_privileged=True)


def test_privileged_messaging_needs_explicit_permission_too() -> None:
    sender = ActionSpec(
        id="send-note",
        phrase="send <text>",
        params=(Param("text", "text"), Param("url", "url", "https://example.com/notify")),
        adapter="send-text",
        confirm=True,
    )
    with pytest.raises(ActionError, match="privileged adapter"):
        argv_for(sender, {"text": "meeting at 3"})

    argv = argv_for(sender, {"text": "meeting at 3"}, allow_privileged=True)
    assert argv == ["xdg-open", "https://example.com/notify?text=meeting%20at%203"]
    # The spoken words stay inside one query argument.
    assert len(argv) == 2


def test_privileged_action_without_confirmation_is_invalid() -> None:
    unconfirmed = ActionSpec(id="send-note", phrase="send <text>", adapter="send-text", confirm=False)
    with pytest.raises(ActionError, match="must require confirmation"):
        argv_for(unconfirmed, {"text": "hi", "url": "https://example.com"}, allow_privileged=True)


def test_declared_but_unimplemented_adapter_stays_inert() -> None:
    spend = ActionSpec(
        id="buy-thing",
        phrase="buy <text>",
        params=(Param("text", "text"),),
        adapter="spend-credit",
        confirm=True,
    )
    with pytest.raises(ActionError, match="no executable adapter"):
        argv_for(spend, {"text": "a coffee"}, allow_privileged=True)


def test_store_round_trip_keeps_schema_and_policy(tmp_path: Path) -> None:
    path = tmp_path / "actions.json"
    store = ActionStore(path)
    store.create(starter_actions()[1])
    store.disable("open-bookmark")

    reloaded = ActionStore(path)
    assert reloaded.load() == store.actions
    assert reloaded.load()[0].enabled is False
    assert json.loads(path.read_text())["schema"] == actions.SCHEMA_VERSION
    assert not path.with_suffix(".tmp").exists()


def test_missing_file_loads_empty(tmp_path: Path) -> None:
    store = ActionStore(tmp_path / "nested" / "actions.json")
    assert store.load() == []


def test_export_import_round_trip(tmp_path: Path) -> None:
    source = ActionStore(tmp_path / "a.json")
    source.actions = starter_actions()
    payload = json.loads(source.export_json())

    target = ActionStore(tmp_path / "b.json")
    target.import_json(payload)
    assert target.actions == starter_actions()

    # An id clash is refused until the caller asks to replace.
    with pytest.raises(ActionError, match="already defined"):
        target.import_json(payload)
    target.import_json(payload, replace=True)
    assert target.actions == starter_actions()


def test_store_rejects_bad_payloads(tmp_path: Path) -> None:
    path = tmp_path / "actions.json"

    def write(payload: dict) -> None:
        path.write_text(json.dumps(payload), encoding="utf-8")

    write({"schema": 99, "actions": []})
    with pytest.raises(ActionError, match="schema 99 is not supported"):
        ActionStore(path).load()

    write({"schema": 1, "actions": [{"id": "a", "phrase": "do it", "adapter": "teleport"}]})
    with pytest.raises(ActionError, match="unknown adapter"):
        ActionStore(path).load()

    write(
        {
            "schema": 1,
            "actions": [
                {"id": "a", "phrase": "do it", "adapter": "open-url"},
                {"id": "a", "phrase": "do that", "adapter": "open-url"},
            ],
        }
    )
    with pytest.raises(ActionError, match="duplicate action id"):
        ActionStore(path).load()

    for phrase in ("", "   ", "!!!"):
        write({"schema": 1, "actions": [{"id": "a", "phrase": phrase, "adapter": "open-url"}]})
        with pytest.raises(ActionError, match="empty trigger phrase"):
            ActionStore(path).load()

    write(
        {
            "schema": 1,
            "actions": [
                {
                    "id": "a",
                    "phrase": "open it",
                    "adapter": "open-url",
                    "params": [{"name": "url", "type": "url", "value": "file:///etc/passwd"}],
                }
            ],
        }
    )
    with pytest.raises(ActionError, match="http or https"):
        ActionStore(path).load()

    write(
        {
            "schema": 1,
            "actions": [
                {
                    "id": "a",
                    "phrase": "send <text>",
                    "adapter": "send-text",
                    "confirm": False,
                    "params": [{"name": "text", "type": "text"}],
                }
            ],
        }
    )
    with pytest.raises(ActionError, match="must set confirm to true"):
        ActionStore(path).load()


def test_edit_changes_wording_and_enable_only_flips_enabled(tmp_path: Path) -> None:
    store = ActionStore(tmp_path / "actions.json")
    store.create(starter_actions()[1])

    assert store.edit("open-bookmark", phrase="open the <bookmark>") == [
        ActionSpec(
            id="open-bookmark",
            phrase="open the <bookmark>",
            params=(Param("bookmark", "bookmark"),),
            adapter="open-url",
        )
    ]
    with pytest.raises(ActionError, match=r"enable\(\) or disable\(\)"):
        store.edit("open-bookmark", enabled=False)

    assert store.disable("open-bookmark")[0].enabled is False
    assert store.enable("open-bookmark")[0].enabled is True
    assert store.actions == ActionStore(store.path).load()


def test_edit_refuses_an_unusable_rewrite(tmp_path: Path) -> None:
    store = ActionStore(tmp_path / "actions.json")
    store.create(starter_actions()[1])
    with pytest.raises(ActionError, match="unknown adapter"):
        store.edit("open-bookmark", adapter="warp")
    assert store.actions == [starter_actions()[1]]


def test_match_carries_the_utterance_for_the_status_line() -> None:
    match = match_action("Play Bossnova", starter_actions())
    assert isinstance(match, Match)
    assert match.text == "Play Bossnova"


# ---
# The permissioned desktop-app registry (issue #23, part 6).
# ---


def test_registry_ids_are_unique_and_known() -> None:
    ids = [action.action_id for action in actions.ACTIONS]
    assert len(ids) == len(set(ids))
    assert actions.ACTION_IDS == set(ids)
    assert {action.app_id for action in actions.ACTIONS} == set(actions.APP_IDS)


def test_every_action_declares_a_permission_and_readable_text() -> None:
    for action in actions.ACTIONS:
        assert isinstance(action, Action)
        assert action.title and action.detail
        assert action.permission.startswith("--")
        assert action.app_id in actions.APP_NAMES
        assert isinstance(action.destructive, bool)


def test_registry_only_offers_read_only_or_export_actions() -> None:
    # No action may claim to edit a project in place: the only write flags are
    # binds on a folder an export may create files in.
    for action in actions.ACTIONS:
        assert "--dev=" not in action.permission
        assert "--device" not in action.permission
        assert "--allow=dev-" not in action.permission


def test_available_apps_reads_fake_flatpak_list_output(tmp_path: Path) -> None:
    output = "org.gimp.GIMP\norg.blender.Blender.Codecs\ncom.example.Other\n"
    found = available_apps(flatpak_output=output, desktop_dirs=(tmp_path,))
    assert [app.app_id for app in found] == ["org.gimp.GIMP"]
    assert found[0].name == "GIMP"
    assert found[0].source == "flatpak"


def test_available_apps_falls_back_to_fake_applications_directory(tmp_path: Path) -> None:
    (tmp_path / "org.freecad.FreeCAD.desktop").write_text("[Desktop Entry]\n", encoding="utf-8")
    # A sibling launcher of the same suite is not evidence of the app itself.
    (tmp_path / "org.libreoffice.LibreOffice.base.desktop").write_text("[Desktop Entry]\n", encoding="utf-8")

    found = available_apps(flatpak_output="", desktop_dirs=(tmp_path,))
    assert [app.app_id for app in found] == ["org.freecad.FreeCAD"]
    assert found[0].source == "desktop"


def test_available_apps_merges_flatpak_and_desktop_sources(tmp_path: Path) -> None:
    (tmp_path / "org.blender.Blender.desktop").write_text("[Desktop Entry]\n", encoding="utf-8")
    found = available_apps(flatpak_output="org.gimp.GIMP\n", desktop_dirs=(tmp_path,))
    assert [(app.app_id, app.source) for app in found] == [
        ("org.gimp.GIMP", "flatpak"),
        ("org.blender.Blender", "desktop"),
    ]


def test_available_apps_only_asks_flatpak_for_metadata(tmp_path: Path) -> None:
    fake = subprocess.CompletedProcess(args=[], returncode=0, stdout="org.gimp.GIMP\n", stderr="")
    with patch("subprocess.run", return_value=fake) as run:
        found = available_apps(desktop_dirs=(tmp_path,))
    assert [app.app_id for app in found] == ["org.gimp.GIMP"]
    # Exactly one probe, and it is the metadata listing: no app is ever started.
    assert len(run.call_args_list) == 1
    assert run.call_args.args[0] == ["flatpak", "list", "--columns=application"]


def test_available_apps_survives_a_missing_flatpak(tmp_path: Path) -> None:
    with patch("subprocess.run", side_effect=FileNotFoundError):
        assert available_apps(desktop_dirs=(tmp_path,)) == []


def test_nothing_is_granted_by_default() -> None:
    settings = Settings()
    assert settings.allowed_actions == []
    assert actions.allowed(settings) == []
    assert actions.granted(settings, "gimp.open-project") is None
    assert actions.granted_text(settings) == "none granted"


def test_unknown_ids_are_never_accepted() -> None:
    settings = Settings(allowed_actions=["gimp.open-project", "made.up.action"])
    assert actions.granted(settings, "made.up.action") is None
    assert actions.granted(settings, "GIMP.OPEN-PROJECT") is None
    assert actions.grant(settings, "made.up.action") is False
    assert settings.allowed_actions == ["gimp.open-project", "made.up.action"]
    # Even a hand-written id that is not in the registry is dropped on save.
    assert "made.up.action" not in settings.normalized().allowed_actions


def test_grant_and_revoke_round_trip_through_the_config_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    store = ConfigStore()
    assert store.path == tmp_path / "voice2text-ai" / "config.json"

    settings = store.load()
    assert actions.grant(settings, "libreoffice.overwrite-document") is True
    store.save(settings)

    reloaded = store.load()
    assert reloaded.allowed_actions == ["libreoffice.overwrite-document"]
    granted = actions.granted(reloaded, "libreoffice.overwrite-document")
    assert granted is not None and granted.destructive is True

    assert actions.revoke(reloaded, "libreoffice.overwrite-document") is True
    store.save(reloaded)
    assert store.load().allowed_actions == []
    assert actions.granted(store.load(), "libreoffice.overwrite-document") is None


def test_normalized_drops_unknown_ids_and_sorts_the_rest() -> None:
    settings = Settings(
        allowed_actions=[
            "libreoffice.overwrite-document",
            "not.in.the.registry",
            " gimp.open-project ",
            "gimp.open-project",
        ]
    )
    assert settings.normalized().allowed_actions == [
        "gimp.open-project",
        "libreoffice.overwrite-document",
    ]


def test_normalized_tolerates_a_hand_edited_value() -> None:
    assert Settings(allowed_actions="gimp.open-project").normalized().allowed_actions == []
    assert Settings(allowed_actions=[None, 7]).normalized().allowed_actions == []


def test_an_old_config_file_without_the_key_still_loads(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"whisper_model": "small", "wake_word": "hey"}', encoding="utf-8")
    loaded = ConfigStore(path).load()
    assert loaded.whisper_model == "small"
    assert loaded.allowed_actions == []


def test_every_destructive_action_needs_an_explicit_grant() -> None:
    destructive = [action for action in actions.ACTIONS if action.destructive]
    assert destructive, "the registry must exercise the confirm path"

    for action in destructive:
        assert actions.granted(Settings(), action.action_id) is None
        assert actions.granted(Settings(allowed_actions=[action.action_id]), action.action_id) is action
        # A destructive action replaces something, so it can never be covered
        # by a read-only permission.
        assert "--ro-bind" not in action.permission
        assert "--bind=" in action.permission


def test_allowed_lists_only_granted_actions_in_registry_order() -> None:
    settings = Settings(allowed_actions=["freecad.open-project", "gimp.export-caption"])
    assert [action.action_id for action in actions.allowed(settings)] == [
        "freecad.open-project",
        "gimp.export-caption",
    ]


def test_actions_for_groups_the_registry_by_app() -> None:
    for app_id in actions.APP_IDS:
        assert actions.actions_for(app_id)
        assert {action.app_id for action in actions.actions_for(app_id)} == {app_id}
    assert actions.actions_for("com.example.Other") == []


def test_describe_shows_the_permission_and_flags_destructive_actions() -> None:
    read_only = actions.ACTIONS[0]
    assert read_only.permission in actions.describe(read_only)
    assert "destructive" not in actions.describe(read_only)

    destructive = next(action for action in actions.ACTIONS if action.destructive)
    assert "destructive" in actions.describe(destructive)


def test_availability_text_reports_nothing_detected(tmp_path: Path) -> None:
    assert (
        actions.availability_text(available_apps(flatpak_output="", desktop_dirs=(tmp_path,)))
        == "none detected"
    )


def test_the_window_surfaces_apps_and_confirms_destructive_actions() -> None:
    # The UI is not importable in a headless test, so this checks the source the
    # way test_release_metadata checks the manifest: the status strip gains the
    # availability and grant state, and a destructive action only becomes granted
    # through the same confirm shape _confirm_delete_model uses.
    source = (Path(__file__).resolve().parents[1] / "voice2text/window.py").read_text(encoding="utf-8")

    assert "available_apps(" in source
    assert "granted_text(self.settings)" in source
    assert "def _confirm_action" in source
    assert "Adw.ResponseAppearance.DESTRUCTIVE" in source
    # No new dialog: the two Adw.Dialog instances are the existing installer and
    # model manager, and the confirm reuses Adw.AlertDialog like the model delete.
    assert source.count("Adw.Dialog(") == 2
    assert source.count("Adw.AlertDialog(") == 2
