"""First offline tests for the still-unguarded helpers in voice2text.backup.

These helpers (sha256 streaming, timestamp shape, passphrase prompting,
passphrase-file security, gpg encrypt/decrypt wiring, secret-key detection,
Ollama model parsing, OpenCode config selection, model-blob archiving) had
ZERO direct test references before this file. They need no network, display
or sudo; the only real subprocess is an offline ``/usr/bin/gpg`` round-trip.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import pytest

from voice2text.backup import (
    GPG_CIPHER,
    ITEMS_TAR_PREFIX,
    KIND_MODEL_BLOB,
    BackupError,
    BackupPaths,
    ModelInfo,
    _add_model_blobs,
    _decrypt_file,
    _encrypt_file,
    _gpg_binary,
    _is_secret_key,
    _now_iso,
    _ollama_display_name,
    _opencode_config_files,
    _parse_ollama_models,
    _prompt_passphrase,
    _read_passphrase_file,
    _sha256_bytes,
    _sha256_file,
    getpass_from_stdin,
)

GPG_AVAILABLE = shutil.which("gpg") is not None or shutil.which("gpg2") is not None


# --- _sha256_file ----------------------------------------------------------


def test_sha256_file_matches_whole_file_hash(tmp_path: Path) -> None:
    data = b"the quick brown fox\n" * 1000
    path = tmp_path / "fixture.bin"
    path.write_bytes(data)
    assert _sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_sha256_file_identical_for_tiny_chunk(tmp_path: Path) -> None:
    data = bytes(range(256)) * 9
    path = tmp_path / "fixture2.bin"
    path.write_bytes(data)
    assert _sha256_file(path, chunk_size=1) == _sha256_file(path)
    assert _sha256_file(path, chunk_size=1) == hashlib.sha256(data).hexdigest()


def test_sha256_file_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.bin"
    path.write_bytes(b"")
    assert _sha256_file(path) == hashlib.sha256(b"").hexdigest()


# --- _now_iso --------------------------------------------------------------


def test_now_iso_shape() -> None:
    value = _now_iso()
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", value), value


# --- getpass_from_stdin ----------------------------------------------------


def test_getpass_from_stdin_prompt_string(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []

    def fake_getpass(prompt: str = "") -> str:
        prompts.append(prompt)
        return "s3cret"

    monkeypatch.setattr("getpass.getpass", fake_getpass)
    assert getpass_from_stdin("Backup passphrase") == "s3cret"
    assert prompts == ["Backup passphrase: "]


# --- _prompt_passphrase ----------------------------------------------------


def test_prompt_passphrase_env_wins_without_prompting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("V2T_BACKUP_PASSPHRASE", "env-pass")

    def boom(*_a: Any) -> str:
        raise AssertionError("must not prompt when env var is set")

    monkeypatch.setattr("voice2text.backup.getpass_from_stdin", boom)
    assert _prompt_passphrase("Backup passphrase") == "env-pass"


def test_prompt_passphrase_requires_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("V2T_BACKUP_PASSPHRASE", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(BackupError) as exc:
        _prompt_passphrase("Backup passphrase")
    assert (
        "no TTY available. Pass --passphrase-file, or set V2T_BACKUP_PASSPHRASE."
        in str(exc.value)
    )


def test_prompt_passphrase_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("V2T_BACKUP_PASSPHRASE", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    answers = {"Backup passphrase": "left", "Backup passphrase (confirm)": "right"}
    monkeypatch.setattr(
        "voice2text.backup.getpass_from_stdin", lambda label: answers[label]
    )
    with pytest.raises(BackupError, match="Passphrases did not match."):
        _prompt_passphrase("Backup passphrase")


def test_prompt_passphrase_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("V2T_BACKUP_PASSPHRASE", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("voice2text.backup.getpass_from_stdin", lambda *_a: "")
    with pytest.raises(BackupError, match="Passphrase must not be empty."):
        _prompt_passphrase("Backup passphrase")


def test_prompt_passphrase_matching_returns_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("V2T_BACKUP_PASSPHRASE", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("voice2text.backup.getpass_from_stdin", lambda *_a: "hunter2")
    assert _prompt_passphrase("Backup passphrase") == "hunter2"


# --- _read_passphrase_file -------------------------------------------------


def test_read_passphrase_file_missing(tmp_path: Path) -> None:
    path = tmp_path / "nope"
    with pytest.raises(BackupError) as exc:
        _read_passphrase_file(path)
    assert f"Passphrase file not found: {path}" == str(exc.value)


def test_read_passphrase_file_strips_value(tmp_path: Path) -> None:
    path = tmp_path / "pp"
    path.write_text("  hunter2  \n", encoding="utf-8")
    path.chmod(0o600)
    assert _read_passphrase_file(path) == "hunter2"


def test_read_passphrase_file_rejects_world_readable(tmp_path: Path) -> None:
    path = tmp_path / "pp"
    path.write_text("secret", encoding="utf-8")
    path.chmod(0o644)
    with pytest.raises(BackupError) as exc:
        _read_passphrase_file(path)
    assert "readable by others (mode 0o644)" in str(exc.value)


def test_read_passphrase_file_rejects_group_writable(tmp_path: Path) -> None:
    path = tmp_path / "pp"
    path.write_text("secret", encoding="utf-8")
    path.chmod(0o620)
    with pytest.raises(BackupError, match="readable by others"):
        _read_passphrase_file(path)


def test_read_passphrase_file_empty(tmp_path: Path) -> None:
    path = tmp_path / "pp"
    path.write_text("   \n", encoding="utf-8")
    path.chmod(0o600)
    with pytest.raises(BackupError) as exc:
        _read_passphrase_file(path)
    assert f"Passphrase file {path} is empty." == str(exc.value)


# --- _encrypt_file / _decrypt_file (argv wiring) ---------------------------


def _passfile(command: list[str]) -> str:
    return command[command.index("--passphrase-file") + 1]


@pytest.fixture()
def captured_tmpdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Force tempfile.mkdtemp to a known dir so cleanup can be asserted."""

    def _mkdtemp(prefix: str = "", **_kw: Any) -> str:
        d = tmp_path / (prefix + "capture")
        d.mkdir(parents=True, exist_ok=True)
        return str(d)

    monkeypatch.setattr("voice2text.backup.tempfile.mkdtemp", _mkdtemp)
    return tmp_path / "v2t-backup-capture"


def test_encrypt_file_argv_and_temp_cleanup(
    tmp_path: Path, captured_tmpdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src.tar"
    src.write_bytes(b"plain payload")
    dest = tmp_path / "out.gpg"
    calls: list[list[str]] = []
    passfile_state: list[tuple[str, bytes, bool]] = []

    def fake_run(command: list[str], **_kw: Any) -> subprocess.CompletedProcess:
        calls.append(list(command))
        pf = _passfile(command)
        passfile_state.append((pf, Path(pf).read_bytes(), Path(pf).is_file()))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr("voice2text.backup.subprocess.run", fake_run)
    _encrypt_file(src, dest, "topsecret")

    assert len(calls) == 1
    cmd = calls[0]
    assert cmd[0] == _gpg_binary()
    assert {"--batch", "--yes", "--quiet"} <= set(cmd)
    assert "--symmetric" in cmd
    assert cmd[cmd.index("--cipher-algo") + 1] == GPG_CIPHER
    assert "--decrypt" not in cmd
    assert cmd[cmd.index("--pinentry-mode") + 1] == "loopback"
    assert cmd[cmd.index("--output") + 1] == str(dest)
    assert cmd[-1] == str(src)
    # passphrase file held the passphrase during the run
    assert passfile_state[0][1] == b"topsecret"
    # temp dir and passphrase file are gone afterwards
    assert not captured_tmpdir.exists()
    assert not Path(passfile_state[0][0]).exists()


def test_decrypt_file_argv(
    tmp_path: Path, captured_tmpdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "in.gpg"
    src.write_bytes(b"gpg-data")
    dest = tmp_path / "out.tar"
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_kw: Any) -> subprocess.CompletedProcess:
        calls.append(list(command))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr("voice2text.backup.subprocess.run", fake_run)
    _decrypt_file(src, dest, "topsecret")

    cmd = calls[0]
    assert cmd[0] == _gpg_binary()
    assert "--decrypt" in cmd
    assert "--symmetric" not in cmd
    assert "--cipher-algo" not in cmd
    assert cmd[cmd.index("--pinentry-mode") + 1] == "loopback"
    assert cmd[cmd.index("--output") + 1] == str(dest)
    assert cmd[-1] == str(src)
    assert not captured_tmpdir.exists()


def test_encrypt_file_failure_cleans_up(
    tmp_path: Path, captured_tmpdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src.tar"
    src.write_bytes(b"plain")
    dest = tmp_path / "out.gpg"
    passfiles: list[str] = []

    def fake_run(command: list[str], **_kw: Any) -> subprocess.CompletedProcess:
        passfiles.append(_passfile(command))
        return subprocess.CompletedProcess(command, 2, stdout="", stderr="boom")

    monkeypatch.setattr("voice2text.backup.subprocess.run", fake_run)
    with pytest.raises(BackupError) as exc:
        _encrypt_file(src, dest, "pw")
    assert "gpg failed (exit 2): boom" == str(exc.value)
    assert not captured_tmpdir.exists()
    assert not Path(passfiles[0]).exists()


def test_decrypt_file_failure_message(
    tmp_path: Path, captured_tmpdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "in.gpg"
    src.write_bytes(b"gpg")
    dest = tmp_path / "out.tar"

    def fake_run(command: list[str], **_kw: Any) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(command, 3, stdout="oops", stderr="")

    monkeypatch.setattr("voice2text.backup.subprocess.run", fake_run)
    with pytest.raises(BackupError) as exc:
        _decrypt_file(src, dest, "pw")
    assert "gpg decrypt failed (exit 3): oops" == str(exc.value)
    assert not captured_tmpdir.exists()


@pytest.mark.skipif(not GPG_AVAILABLE, reason="gpg not installed")
def test_gpg_real_roundtrip_offline(tmp_path: Path) -> None:
    src = tmp_path / "secret.txt"
    src.write_bytes("hello g4g world".encode("utf-8"))
    enc = tmp_path / "secret.txt.gpg"
    out = tmp_path / "restored.txt"
    _encrypt_file(src, enc, "round-trip-pass")
    assert enc.read_bytes() != src.read_bytes()
    _decrypt_file(enc, out, "round-trip-pass")
    assert out.read_bytes() == src.read_bytes()


# --- _is_secret_key --------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        "api_key",
        "APIKEY",
        "api key",
        "My-Token",
        "client_secret",
        "password",
        "passwd",
        "credential",
    ],
)
def test_is_secret_key_positive(key: str) -> None:
    assert _is_secret_key(key) is True


@pytest.mark.parametrize(
    "key",
    [
        "name",
        "timeout_ms",
        "base_url",
        "api_base",
        "host",
        "model",
        "endpoint",
        "language",
    ],
)
def test_is_secret_key_negative(key: str) -> None:
    assert _is_secret_key(key) is False


# --- _parse_ollama_models --------------------------------------------------


def test_parse_ollama_models_none_root() -> None:
    paths = BackupPaths(home=Path("/nonexistent-home"))
    paths.ollama_models = None
    assert _parse_ollama_models(paths, hash_blobs=False) == []


def test_parse_ollama_models_missing_dir(tmp_path: Path) -> None:
    paths = BackupPaths(home=tmp_path, ollama_models=tmp_path / "absent")
    assert _parse_ollama_models(paths, hash_blobs=False) == []


def test_parse_ollama_models_missing_manifests(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    (models_root / "blobs").mkdir(parents=True)
    paths = BackupPaths(home=tmp_path, ollama_models=models_root)
    assert _parse_ollama_models(paths, hash_blobs=False) == []


def test_parse_ollama_models_valid_and_corrupt(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    manifests = models_root / "manifests" / "registry.ollama.ai" / "library" / "qwen2.5"
    blobs = models_root / "blobs"
    manifests.mkdir(parents=True)
    blobs.mkdir(parents=True)

    blob = b"blob-bytes-here" * 4
    blob_hex = _sha256_bytes(blob)
    (blobs / f"sha256-{blob_hex}").write_bytes(blob)

    valid = manifests / "0.5b"
    valid.write_text(
        json.dumps(
            {
                "digest": "sha256:" + "a" * 64,
                "config": {"digest": f"sha256:{blob_hex}"},
                "layers": [{"digest": f"sha256:{blob_hex}"}],
            }
        ),
        encoding="utf-8",
    )
    corrupt = manifests / "latest"
    corrupt.write_text("{ this is not json", encoding="utf-8")

    paths = BackupPaths(home=tmp_path, ollama_models=models_root)
    models = _parse_ollama_models(paths, hash_blobs=True)
    assert len(models) == 2
    by_name = {m.name: m for m in models}

    expected_valid = _ollama_display_name(
        "registry.ollama.ai",
        Path("registry.ollama.ai/library/qwen2.5/0.5b"),
    )
    expected_corrupt = _ollama_display_name(
        "registry.ollama.ai",
        Path("registry.ollama.ai/library/qwen2.5/latest"),
    )
    assert set(by_name) == {expected_valid, expected_corrupt}

    good = by_name[expected_valid]
    assert good.manifest_digest == "sha256:" + "a" * 64
    assert good.blob_digests == [blob_hex]
    assert good.blob_sha256 == {blob_hex: blob_hex}

    bad = by_name[expected_corrupt]
    assert bad.manifest_digest is None
    assert bad.blob_digests == []


# --- _opencode_config_files ------------------------------------------------


def test_opencode_config_files_selection(tmp_path: Path) -> None:
    oc = tmp_path / "opencode"
    (oc / "node_modules").mkdir(parents=True)
    (oc / "logs").mkdir(parents=True)

    (oc / "opencode.json").write_text("{}", encoding="utf-8")
    (oc / "opencode.jsonc").write_text("{}", encoding="utf-8")
    (oc / "auth.json").write_text("{}", encoding="utf-8")
    # not config names
    (oc / "settings.json").write_text("{}", encoding="utf-8")
    (oc / "opencode-notes.txt").write_text("x", encoding="utf-8")
    # excluded by suffix even though they start with opencode
    (oc / "opencode.log").write_text("x", encoding="utf-8")
    (oc / "opencode.db").write_text("x", encoding="utf-8")
    # excluded because inside a skip dir
    (oc / "node_modules" / "opencode.json").write_text("x", encoding="utf-8")
    (oc / "logs" / "auth.json").write_text("x", encoding="utf-8")

    paths = BackupPaths(home=tmp_path, opencode_dir=oc)
    found = _opencode_config_files(paths)
    names = {p.relative_to(oc).as_posix() for p in found}
    assert names == {"opencode.json", "opencode.jsonc", "auth.json"}
    # result is in sorted rglob order
    assert found == sorted(found, key=lambda p: p.as_posix())


# --- _add_model_blobs ------------------------------------------------------


def _model(name: str, blob_hex: str) -> ModelInfo:
    return ModelInfo(
        name=name,
        registry="registry.ollama.ai",
        manifest_relative=Path("registry.ollama.ai/library/x/tag"),
        manifest_digest=None,
        size_bytes=0,
        blob_digests=[blob_hex],
        blob_sha256={},
    )


def _make_blob(models_root: Path, blob_hex: str, data: bytes) -> None:
    blobs = models_root / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    (blobs / f"sha256-{blob_hex}").write_bytes(data)


def test_add_model_blobs_selected_and_missing(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    data = b"blob-content"
    present_hex = _sha256_bytes(data)
    missing_hex = "0" * 64  # never written
    _make_blob(models_root, present_hex, data)

    paths = BackupPaths(home=tmp_path, ollama_models=models_root)
    models = [
        _model("qwen2.5:0.5b", present_hex),
        _model("ghost:latest", missing_hex),
    ]
    manifest: dict[str, Any] = {"items": []}

    with tarfile.open(tmp_path / "out.tar", "w") as tar:
        added = _add_model_blobs(
            tar, manifest, paths, models, selected={"qwen2.5"}, include_all=False
        )
        members = tar.getnames()
    assert added == 1
    present_members = [
        m for m in members if m == f"{ITEMS_TAR_PREFIX}.ollama/models/blobs/sha256-{present_hex}"
    ]
    assert present_members
    assert not any(f"sha256-{missing_hex}" in m for m in members)

    assert len(manifest["items"]) == 1
    entry = manifest["items"][0]
    assert entry["kind"] == KIND_MODEL_BLOB
    assert entry["name"] == "model:qwen2.5:0.5b"
    assert entry["path"] == f".ollama/models/blobs/sha256-{present_hex}"
    assert entry["sha256"] == _sha256_bytes(data)
    assert entry["size"] == len(data)


def test_add_model_blobs_include_all_matches_short_name(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    data = b"all-models-blob"
    blob_hex = _sha256_bytes(data)
    _make_blob(models_root, blob_hex, data)
    paths = BackupPaths(home=tmp_path, ollama_models=models_root)
    models = [_model("mistral:7b", blob_hex)]
    manifest: dict[str, Any] = {"items": []}

    with tarfile.open(tmp_path / "out.tar", "w") as tar:
        added = _add_model_blobs(
            tar, manifest, paths, models, selected=set(), include_all=True
        )
    assert added == 1
    assert manifest["items"][0]["name"] == "model:mistral:7b"


def test_add_model_blobs_selected_by_short_name(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    data = b"short-name-blob"
    blob_hex = _sha256_bytes(data)
    _make_blob(models_root, blob_hex, data)
    paths = BackupPaths(home=tmp_path, ollama_models=models_root)
    models = [_model("llama3:latest", blob_hex)]
    manifest: dict[str, Any] = {"items": []}
    with tarfile.open(tmp_path / "out.tar", "w") as tar:
        added = _add_model_blobs(
            tar, manifest, paths, models, selected={"llama3"}, include_all=False
        )
    assert added == 1
