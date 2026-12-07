"""Offline guards for the never-tested config migration and backup path defaults.

A word-boundary grep over tests/*.py shows ZERO refs for `_migrate_legacy_file`
and `__post_init__`: ConfigStore.load() has always called the migration first,
and tests/test_backup.py only ever builds BackupPaths(home=home) - the four
derived default paths are never asserted. Both modules are stdlib-only and
import offline (no GTK, no network; nothing runs at import), so this file needs
no GUI. Every asserted value is what the code measures at this tip (probes
re-run in the task notes); neither module is edited to match a new expectation.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from voice2text import backup
from voice2text.config import ConfigStore

LEGACY_BYTES = b'{"a": 1}\n'


def store_with_legacy(tmp_path: Path, *, path_name: str = "config.json") -> tuple[ConfigStore, Path]:
    """ConfigStore whose legacy_path attribute points at a tmp legacy file.

    Overwriting the attribute is the tested interface: __init__ sets
    `legacy_path` to `Path.home() / ".voice_config.json"` and load() calls
    _migrate_legacy_file() with nothing else to steer.
    """
    legacy = tmp_path / "legacy.json"
    store = ConfigStore(path=tmp_path / "config" / path_name)
    store.legacy_path = legacy
    return store, legacy


def test_constructor_defaults_legacy_path_to_home_voice_config(tmp_path: Path) -> None:
    store = ConfigStore(path=tmp_path / "config.json")
    assert store.legacy_path == Path.home() / ".voice_config.json"


def test_migrate_copies_legacy_when_path_missing(tmp_path: Path) -> None:
    store, legacy = store_with_legacy(tmp_path)
    legacy.write_bytes(LEGACY_BYTES)

    assert not store.path.exists()
    store._migrate_legacy_file()

    # byte-for-byte copy of the legacy file
    assert store.path.read_bytes() == LEGACY_BYTES
    # the legacy file itself is left in place (copy, not move)
    assert legacy.read_bytes() == LEGACY_BYTES


def test_migrate_creates_missing_parent_dirs(tmp_path: Path) -> None:
    store = ConfigStore(path=tmp_path / "deep" / "nested" / "config.json")
    legacy = tmp_path / "legacy.json"
    legacy.write_bytes(LEGACY_BYTES)
    store.legacy_path = legacy

    parent = store.path.parent
    assert not parent.exists()  # probed: the parent did not exist before
    store._migrate_legacy_file()

    assert parent.is_dir()
    assert store.path.read_bytes() == LEGACY_BYTES


def test_migrate_leaves_existing_path_untouched(tmp_path: Path) -> None:
    store, legacy = store_with_legacy(tmp_path)
    store.path.parent.mkdir(parents=True)
    store.path.write_bytes(b'{"keep": 2}\n')
    legacy.write_bytes(b'{"a": 999}\n')  # differs from the live path

    store._migrate_legacy_file()

    assert store.path.read_bytes() == b'{"keep": 2}\n'
    assert legacy.read_bytes() == b'{"a": 999}\n'


def test_migrate_is_noop_without_legacy_or_path(tmp_path: Path) -> None:
    store, legacy = store_with_legacy(tmp_path)

    assert not legacy.exists()
    store._migrate_legacy_file()

    assert not store.path.exists()
    assert not store.path.parent.exists()  # nothing created on the no-op path


def test_migrate_swallows_oserror_when_parent_is_read_only(tmp_path: Path) -> None:
    """Best-effort migration: the OSError branch returns silently (run as non-root)."""
    store, legacy = store_with_legacy(tmp_path)
    legacy.write_bytes(LEGACY_BYTES)
    parent = store.path.parent
    parent.mkdir(parents=True)

    parent.chmod(0o500)  # r-x: mkdir(exist_ok=True) passes, copy2 hits PermissionError
    try:
        assert store._migrate_legacy_file() is None  # no raise
    finally:
        parent.chmod(0o700)  # restore the mode before the test exits

    assert not store.path.exists()  # and nothing was migrated


def test_backuppaths_derives_defaults_under_home() -> None:
    paths = backup.BackupPaths(home=Path("/h"))

    assert paths.ollama_models == Path("/h/.ollama/models")
    assert paths.ollama_config == Path("/h/.ollama/config.json")
    assert paths.v2t_config == Path("/h/.config/voice2text-ai/config.json")
    assert paths.opencode_dir == Path("/h/.config/opencode")


def test_backuppaths_keeps_explicit_ollama_models_override() -> None:
    paths = backup.BackupPaths(home=Path("/h"), ollama_models=Path("/m"))

    assert paths.ollama_models == Path("/m")
    assert paths.ollama_config == Path("/h/.ollama/config.json")
    assert paths.v2t_config == Path("/h/.config/voice2text-ai/config.json")
    assert paths.opencode_dir == Path("/h/.config/opencode")


if __name__ == "__main__":
    pytest.main([__file__])
