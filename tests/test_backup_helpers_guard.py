"""First offline tests for the never-tested pure helpers in voice2text.backup.

These helpers (gpg binary/passfile, tar member naming, config secret redaction,
tar item writing, restore destination, item filters, passphrase resolution) had
ZERO direct test references before this file. None needs the network, a display,
sudo or an actual gpg run.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest

from voice2text.backup import (
    ITEMS_TAR_PREFIX,
    KIND_CONFIG,
    KIND_MODEL_BLOB,
    KIND_MODEL_MANIFEST,
    REDACTED_MARKER,
    SECRET_KEY_BASES,
    SECRET_VALUE_PREFIXES,
    BackupError,
    InvItem,
    _data_stream,
    _gpg_binary,
    _gpg_passphrase_file,
    _item_bytes,
    _item_matches_filters,
    _read_config_bytes,
    _resolve_passphrase,
    _restore_destination,
    _tar_member_name,
    _write_tar_item,
)


# --- _gpg_binary -----------------------------------------------------------


def test_gpg_binary_prefers_gpg_path() -> None:
    with patch("voice2text.backup.GPG_PATH", "/usr/bin/gpg"), patch(
        "voice2text.backup.GPG2_PATH", "/usr/bin/gpg2"
    ):
        assert _gpg_binary() == "/usr/bin/gpg"


def test_gpg_binary_falls_back_to_gpg2_path() -> None:
    with patch("voice2text.backup.GPG_PATH", None), patch(
        "voice2text.backup.GPG2_PATH", "/usr/bin/gpg2"
    ):
        assert _gpg_binary() == "/usr/bin/gpg2"


def test_gpg_binary_falls_back_to_plain_name_when_both_unset() -> None:
    # Neither absolute path resolved, but the sentinel string is still returned.
    with patch("voice2text.backup.GPG_PATH", ""), patch(
        "voice2text.backup.GPG2_PATH", ""
    ):
        assert _gpg_binary() == "gpg"


def test_gpg_binary_raises_when_both_paths_none() -> None:
    with patch("voice2text.backup.GPG_PATH", None), patch(
        "voice2text.backup.GPG2_PATH", None
    ):
        with pytest.raises(BackupError):
            _gpg_binary()


# --- _gpg_passphrase_file --------------------------------------------------


def test_gpg_passphrase_file_writes_content_and_mode(tmp_path: Path) -> None:
    result = _gpg_passphrase_file(tmp_path, "top\nsecret")
    assert result == tmp_path / "passphrase"
    assert result.read_bytes() == b"top\nsecret"
    mode = result.stat().st_mode & 0o777
    assert mode == 0o600


# --- _tar_member_name ------------------------------------------------------


def test_tar_member_name_model_manifest() -> None:
    item = InvItem(
        kind=KIND_MODEL_MANIFEST,
        name="model:llama3",
        source=Path("/nowhere"),
        manifest_relative=Path("library/llama3/latest"),
    )
    expected = f"{ITEMS_TAR_PREFIX}.ollama/models/manifests/library/llama3/latest"
    assert _tar_member_name(item) == expected


def test_tar_member_name_model_manifest_without_relative_falls_through() -> None:
    item = InvItem(
        kind=KIND_MODEL_MANIFEST,
        name="model:llama3",
        source=Path("/nowhere"),
        manifest_relative=None,
    )
    assert _tar_member_name(item) == f"{ITEMS_TAR_PREFIX}model:llama3"


def test_tar_member_name_config_opencode() -> None:
    item = InvItem(
        kind=KIND_CONFIG, name="config:opencode:settings.json", source=Path("/nowhere")
    )
    assert _tar_member_name(item) == f"{ITEMS_TAR_PREFIX}.config/opencode/settings.json"


def test_tar_member_name_config_voice2text() -> None:
    item = InvItem(kind=KIND_CONFIG, name="config:voice2text", source=Path("/nowhere"))
    assert _tar_member_name(item) == f"{ITEMS_TAR_PREFIX}.config/voice2text-ai/config.json"


def test_tar_member_name_config_ollama() -> None:
    item = InvItem(kind=KIND_CONFIG, name="config:ollama", source=Path("/nowhere"))
    assert _tar_member_name(item) == f"{ITEMS_TAR_PREFIX}.ollama/config.json"


def test_tar_member_name_config_other() -> None:
    item = InvItem(kind=KIND_CONFIG, name="config:custom", source=Path("/nowhere"))
    assert _tar_member_name(item) == f"{ITEMS_TAR_PREFIX}.config/custom.json"


def test_tar_member_name_default_uses_name() -> None:
    item = InvItem(kind=KIND_MODEL_BLOB, name="model:llama3", source=Path("/nowhere"))
    assert _tar_member_name(item) == f"{ITEMS_TAR_PREFIX}model:llama3"


# --- _read_config_bytes ----------------------------------------------------


def _pick_secret_key_base() -> str:
    return SECRET_KEY_BASES[0]


def _pick_secret_value() -> str:
    prefix = SECRET_VALUE_PREFIXES[0]
    # _is_secret_value requires len >= 12.
    value = prefix + "abcdefghij"
    assert len(value) >= 12
    return value


def test_read_config_bytes_redacts_secret_key_and_value(tmp_path: Path) -> None:
    secret_key = _pick_secret_key_base()
    secret_value = _pick_secret_value()
    config = {
        secret_key: "anything-under-a-secret-key",
        "model_name": secret_value,
        "plain": "keep-me",
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    data, redacted_paths = _read_config_bytes(path, redact=True)
    parsed = json.loads(data.decode("utf-8"))
    assert parsed[secret_key] == REDACTED_MARKER
    assert parsed["model_name"] == REDACTED_MARKER
    assert parsed["plain"] == "keep-me"
    assert secret_key in redacted_paths
    assert "model_name" in redacted_paths


def test_read_config_bytes_no_redact_returns_raw(tmp_path: Path) -> None:
    raw = b'{"api_key": "sk-1234567890abcd"}'
    path = tmp_path / "config.json"
    path.write_bytes(raw)
    data, redacted_paths = _read_config_bytes(path, redact=False)
    assert data == raw
    assert redacted_paths == []


def test_read_config_bytes_invalid_json_returns_raw(tmp_path: Path) -> None:
    raw = b"{ this is not valid json "
    path = tmp_path / "config.json"
    path.write_bytes(raw)
    data, redacted_paths = _read_config_bytes(path, redact=True)
    assert data == raw
    assert redacted_paths == []


def test_read_config_bytes_non_utf8_returns_raw(tmp_path: Path) -> None:
    raw = b"\xff\xfe\x00not-utf8"
    path = tmp_path / "config.json"
    path.write_bytes(raw)
    data, redacted_paths = _read_config_bytes(path, redact=True)
    assert data == raw
    assert redacted_paths == []


# --- _item_bytes -----------------------------------------------------------


def test_item_bytes_config_is_redacted(tmp_path: Path) -> None:
    secret_key = _pick_secret_key_base()
    src = tmp_path / "cfg.json"
    src.write_text(json.dumps({secret_key: "hunter2secret", "plain": "x"}), encoding="utf-8")
    item = InvItem(kind=KIND_CONFIG, name="config:voice2text", source=src)
    data, paths = _item_bytes(item)
    parsed = json.loads(data.decode("utf-8"))
    assert parsed[secret_key] == REDACTED_MARKER
    assert secret_key in paths


def test_item_bytes_non_config_is_raw(tmp_path: Path) -> None:
    raw = b"raw\nbytes\xff"
    src = tmp_path / "model.bin"
    src.write_bytes(raw)
    item = InvItem(kind=KIND_MODEL_BLOB, name="model:x", source=src)
    data, paths = _item_bytes(item)
    assert data == raw
    assert paths == []


# --- _write_tar_item / _data_stream ----------------------------------------


def test_data_stream_returns_bytesio() -> None:
    stream = _data_stream(b"payload")
    assert isinstance(stream, io.BytesIO)
    assert stream.read() == b"payload"


def test_write_tar_item_sets_fields_and_roundtrips(tmp_path: Path) -> None:
    archive_path = tmp_path / "out.tar"
    data = b"member-payload-bytes"
    mtime = 1_700_000_000.0
    with tarfile.open(archive_path, "w") as tar:
        _write_tar_item(tar, "items/sample.bin", data, mtime)

    with tarfile.open(archive_path, "r") as tar:
        member = tar.getmember("items/sample.bin")
        assert member.mode == 0o644
        assert member.uid == 0
        assert member.gid == 0
        assert member.size == len(data)
        assert member.mtime == int(mtime)
        extracted = tar.extractfile(member).read()
    assert extracted == data


# --- _restore_destination --------------------------------------------------


def test_restore_destination_strips_prefix(tmp_path: Path) -> None:
    entry = {"key": f"{ITEMS_TAR_PREFIX}nested/dir/file.json"}
    result = _restore_destination(entry, tmp_path)
    assert result == tmp_path / "nested/dir/file.json"


def test_restore_destination_rejects_missing_prefix() -> None:
    entry = {"key": "wrongprefix/file.json"}
    with pytest.raises(BackupError):
        _restore_destination(entry, Path("/restore-root"))


# --- _item_matches_filters -------------------------------------------------


def _entry(kind: str, name: str) -> dict:
    return {"kind": kind, "name": name}


def test_item_matches_filters_no_filter() -> None:
    assert _item_matches_filters(_entry(KIND_CONFIG, "config:voice2text"), None, None)


def test_item_matches_filters_kind_only() -> None:
    entry = _entry(KIND_CONFIG, "config:voice2text")
    assert _item_matches_filters(entry, {KIND_CONFIG}, None)
    assert not _item_matches_filters(entry, {KIND_MODEL_BLOB}, None)


def test_item_matches_filters_name_only() -> None:
    entry = _entry(KIND_CONFIG, "config:voice2text")
    assert _item_matches_filters(entry, None, {"config:voice2text"})
    assert not _item_matches_filters(entry, None, {"config:ollama"})


def test_item_matches_filters_both() -> None:
    entry = _entry(KIND_CONFIG, "config:voice2text")
    assert _item_matches_filters(entry, {KIND_CONFIG}, {"config:voice2text"})
    # kind matches but name does not -> filtered out
    assert not _item_matches_filters(entry, {KIND_CONFIG}, {"config:ollama"})
    # name matches but kind does not -> filtered out
    assert not _item_matches_filters(entry, {KIND_MODEL_BLOB}, {"config:voice2text"})


# --- _resolve_passphrase ---------------------------------------------------


def test_resolve_passphrase_from_file(tmp_path: Path) -> None:
    pfile = tmp_path / "pp"
    pfile.write_text("from-file\n", encoding="utf-8")
    os.chmod(pfile, 0o600)
    args = argparse.Namespace(passphrase_file=str(pfile), passphrase="inline")
    assert _resolve_passphrase(args) == "from-file"


def test_resolve_passphrase_inline_only() -> None:
    args = argparse.Namespace(passphrase_file=None, passphrase="inline-secret")
    assert _resolve_passphrase(args) == "inline-secret"


def test_resolve_passphrase_none() -> None:
    args = argparse.Namespace(passphrase_file=None, passphrase=None)
    assert _resolve_passphrase(args) is None
