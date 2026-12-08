from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import voice2text.hardware as hardware
from voice2text.hardware import (
    _HEADROOM_FACTOR,
    _HEADROOM_FLOOR_GB,
    ModelSuggestion,
    _fits,
    _nvidia_vram_gb,
    _rocm_vram_gb,
    _sysfs_amdgpu_vram_gb,
    detect_gpu_vram_gb,
)


def _fake_run(stdout: str) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


# --- _nvidia_vram_gb ---


def test_nvidia_vram_single_gpu() -> None:
    with patch("subprocess.run", return_value=_fake_run("16384\n")):
        assert _nvidia_vram_gb() == 16.0


def test_nvidia_vram_multi_gpu_takes_max() -> None:
    with patch("subprocess.run", return_value=_fake_run("16384\n8192\n")):
        assert _nvidia_vram_gb() == 16.0


def test_nvidia_vram_ignores_blank_and_whitespace_lines() -> None:
    with patch("subprocess.run", return_value=_fake_run("\n  \n16384\n\n   \n")):
        assert _nvidia_vram_gb() == 16.0


def test_nvidia_vram_no_values_returns_none() -> None:
    with patch("subprocess.run", return_value=_fake_run("\n   \n\n")):
        assert _nvidia_vram_gb() is None


def test_nvidia_vram_oserror_returns_none() -> None:
    with patch("subprocess.run", side_effect=OSError):
        assert _nvidia_vram_gb() is None


def test_nvidia_vram_subprocess_error_returns_none() -> None:
    with patch("subprocess.run", side_effect=subprocess.SubprocessError):
        assert _nvidia_vram_gb() is None


# --- _rocm_vram_gb ---


def test_rocm_vram_single_card() -> None:
    stdout = '{"0": {"VRAM Total Memory (B)": 17179869184}}'
    with patch("subprocess.run", return_value=_fake_run(stdout)):
        assert _rocm_vram_gb() == 16.0


def test_rocm_vram_multi_card_takes_max() -> None:
    stdout = (
        '{"0": {"VRAM Total Memory (B)": 8589934592}, '
        '"1": {"VRAM Total Memory (B)": 17179869184}}'
    )
    with patch("subprocess.run", return_value=_fake_run(stdout)):
        assert _rocm_vram_gb() == 16.0


def test_rocm_vram_quoted_value_is_supported() -> None:
    stdout = '{"0": {"VRAM Total Memory (B)": "17179869184"}}'
    with patch("subprocess.run", return_value=_fake_run(stdout)):
        assert _rocm_vram_gb() == 16.0


def test_rocm_vram_no_match_returns_none() -> None:
    stdout = '{"0": {"Temperature (C)": 42, "GPU (NodeId)": "0"}}'
    with patch("subprocess.run", return_value=_fake_run(stdout)):
        assert _rocm_vram_gb() is None


def test_rocm_vram_error_returns_none() -> None:
    with patch("subprocess.run", side_effect=OSError):
        assert _rocm_vram_gb() is None
    with patch("subprocess.run", side_effect=subprocess.SubprocessError):
        assert _rocm_vram_gb() is None


# --- _sysfs_amdgpu_vram_gb ---


def test_sysfs_amdgpu_takes_max_over_cards(tmp_path: Path) -> None:
    for card, value in (("card0", 16 * 1024**3), ("card1", 8 * 1024**3)):
        device = tmp_path / card / "device"
        device.mkdir(parents=True)
        (device / "mem_info_vram_total").write_text(f"{value}\n", encoding="utf-8")
    assert _sysfs_amdgpu_vram_gb(tmp_path) == 16.0


def test_sysfs_amdgpu_skips_unreadable_and_non_int_cards(tmp_path: Path) -> None:
    good = tmp_path / "card0" / "device"
    good.mkdir(parents=True)
    (good / "mem_info_vram_total").write_text(str(17179869184), encoding="utf-8")

    # non-int content -> ValueError, skipped
    bad_int = tmp_path / "card1" / "device"
    bad_int.mkdir(parents=True)
    (bad_int / "mem_info_vram_total").write_text("not-a-number\n", encoding="utf-8")

    # a directory where a file is expected -> OSError on read, skipped
    unreadable = tmp_path / "card2" / "device"
    unreadable.mkdir(parents=True)
    (unreadable / "mem_info_vram_total").mkdir()

    assert _sysfs_amdgpu_vram_gb(tmp_path) == 16.0


def test_sysfs_amdgpu_empty_tree_returns_none(tmp_path: Path) -> None:
    assert _sysfs_amdgpu_vram_gb(tmp_path) is None


# --- detect_gpu_vram_gb precedence ---


def test_detect_gpu_vram_precedence_nvidia_wins(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_vram_gb", lambda: 16.0)
    monkeypatch.setattr(hardware, "_rocm_vram_gb", lambda: 8.0)
    monkeypatch.setattr(hardware, "_sysfs_amdgpu_vram_gb", lambda base: 4.0)
    assert detect_gpu_vram_gb() == 16.0


def test_detect_gpu_vram_precedence_rocm_when_no_nvidia(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_vram_gb", lambda: None)
    monkeypatch.setattr(hardware, "_rocm_vram_gb", lambda: 8.0)
    monkeypatch.setattr(hardware, "_sysfs_amdgpu_vram_gb", lambda base: 4.0)
    assert detect_gpu_vram_gb() == 8.0


def test_detect_gpu_vram_precedence_sysfs_when_no_gpu_tool(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_vram_gb", lambda: None)
    monkeypatch.setattr(hardware, "_rocm_vram_gb", lambda: None)
    monkeypatch.setattr(hardware, "_sysfs_amdgpu_vram_gb", lambda base: 4.0)
    assert detect_gpu_vram_gb() == 4.0


def test_detect_gpu_vram_precedence_none_when_all_probes_fail(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_vram_gb", lambda: None)
    monkeypatch.setattr(hardware, "_rocm_vram_gb", lambda: None)
    monkeypatch.setattr(hardware, "_sysfs_amdgpu_vram_gb", lambda base: None)
    assert detect_gpu_vram_gb() is None


# --- _fits headroom math ---


def test_fits_threshold_boundary() -> None:
    model = ModelSuggestion(name="test/model", approx_gb=10.0, description="d")
    threshold = model.approx_gb * _HEADROOM_FACTOR + _HEADROOM_FLOOR_GB
    assert _fits(threshold - 0.001, model) is False
    assert _fits(threshold, model) is True
    assert _fits(threshold + 0.001, model) is True
