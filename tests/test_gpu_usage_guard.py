from __future__ import annotations

import json
import subprocess
from unittest.mock import patch

import voice2text.hardware as hardware
from voice2text.hardware import (
    GpuUsage,
    _nvidia_gpu_usage,
    _rocm_gpu_usage,
    detect_available_model_memory_gb,
    sample_gpu_usage,
)


def _fake_run(stdout: str) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


# --- _nvidia_gpu_usage ---


def test_nvidia_usage_parses_well_formed_csv(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_smi_command", lambda: "stub-nvidia-smi")
    with patch("subprocess.run", return_value=_fake_run("12, 4096, 8192\n")):
        usage = _nvidia_gpu_usage()
    assert usage == GpuUsage(utilization_percent=12.0, memory_used_gb=4.0, memory_total_gb=8.0)


def test_nvidia_usage_takes_first_non_blank_line(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_smi_command", lambda: "stub-nvidia-smi")
    stdout = "\n\n   37, 1500, 24576\n\n"
    with patch("subprocess.run", return_value=_fake_run(stdout)):
        usage = _nvidia_gpu_usage()
    assert usage is not None
    assert usage.utilization_percent == 37.0
    assert usage.memory_used_gb == 1500.0 / 1024.0
    assert usage.memory_total_gb == 24576.0 / 1024.0


def test_nvidia_usage_short_row_returns_none(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_smi_command", lambda: "stub-nvidia-smi")
    with patch("subprocess.run", return_value=_fake_run("12, 4096\n")):
        assert _nvidia_gpu_usage() is None


def test_nvidia_usage_extra_columns_return_none(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_smi_command", lambda: "stub-nvidia-smi")
    with patch("subprocess.run", return_value=_fake_run("12, 4096, 8192, 9999\n")):
        assert _nvidia_gpu_usage() is None


def test_nvidia_usage_junk_numbers_return_none(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_smi_command", lambda: "stub-nvidia-smi")
    with patch("subprocess.run", return_value=_fake_run("not, a, number\n")):
        assert _nvidia_gpu_usage() is None


def test_nvidia_usage_blank_output_returns_none(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_smi_command", lambda: "stub-nvidia-smi")
    with patch("subprocess.run", return_value=_fake_run("\n   \n\n")):
        assert _nvidia_gpu_usage() is None


def test_nvidia_usage_oserror_returns_none(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_smi_command", lambda: "stub-nvidia-smi")
    with patch("subprocess.run", side_effect=OSError):
        assert _nvidia_gpu_usage() is None


def test_nvidia_usage_subprocess_error_returns_none(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_smi_command", lambda: "stub-nvidia-smi")
    with patch("subprocess.run", side_effect=subprocess.SubprocessError):
        assert _nvidia_gpu_usage() is None


# --- _rocm_gpu_usage ---


def test_rocm_usage_parses_well_formed_json() -> None:
    payload = {
        "card0": {
            "GPU use (%)": 42,
            "VRAM Total Used Memory (B)": 4294967296,
            "VRAM Total Memory (B)": 17179869184,
        }
    }
    with patch("subprocess.run", return_value=_fake_run(json.dumps(payload))):
        usage = _rocm_gpu_usage()
    assert usage == GpuUsage(utilization_percent=42.0, memory_used_gb=4.0, memory_total_gb=16.0)


def test_rocm_usage_invalid_json_returns_none() -> None:
    with patch("subprocess.run", return_value=_fake_run("{not valid json")):
        assert _rocm_gpu_usage() is None


def test_rocm_usage_non_dict_payload_returns_none() -> None:
    with patch("subprocess.run", return_value=_fake_run(json.dumps([1, 2, 3]))):
        assert _rocm_gpu_usage() is None
    with patch("subprocess.run", return_value=_fake_run(json.dumps("just a string"))):
        assert _rocm_gpu_usage() is None


def test_rocm_usage_card_not_a_dict_returns_none() -> None:
    with patch("subprocess.run", return_value=_fake_run(json.dumps({"card0": 5}))):
        assert _rocm_gpu_usage() is None


def test_rocm_usage_missing_keys_return_none() -> None:
    with patch(
        "subprocess.run",
        return_value=_fake_run(json.dumps({"card0": {"GPU use (%)": 42}})),
    ):
        assert _rocm_gpu_usage() is None


def test_rocm_usage_non_numeric_value_returns_none() -> None:
    payload = {
        "card0": {
            "GPU use (%)": "high",
            "VRAM Total Used Memory (B)": 4294967296,
            "VRAM Total Memory (B)": 17179869184,
        }
    }
    with patch("subprocess.run", return_value=_fake_run(json.dumps(payload))):
        assert _rocm_gpu_usage() is None


def test_rocm_usage_empty_dict_returns_none() -> None:
    with patch("subprocess.run", return_value=_fake_run(json.dumps({}))):
        assert _rocm_gpu_usage() is None


def test_rocm_usage_oserror_returns_none() -> None:
    with patch("subprocess.run", side_effect=OSError):
        assert _rocm_gpu_usage() is None


def test_rocm_usage_subprocess_error_returns_none() -> None:
    with patch("subprocess.run", side_effect=subprocess.SubprocessError):
        assert _rocm_gpu_usage() is None


# --- sample_gpu_usage precedence ---


def test_sample_gpu_usage_prefers_nvidia(monkeypatch) -> None:
    nvidia = GpuUsage(utilization_percent=1.0, memory_used_gb=2.0, memory_total_gb=3.0)
    rocm = GpuUsage(utilization_percent=9.0, memory_used_gb=8.0, memory_total_gb=7.0)
    monkeypatch.setattr(hardware, "_nvidia_gpu_usage", lambda: nvidia)
    monkeypatch.setattr(hardware, "_rocm_gpu_usage", lambda: rocm)
    assert sample_gpu_usage() == nvidia


def test_sample_gpu_usage_falls_back_to_rocm(monkeypatch) -> None:
    rocm = GpuUsage(utilization_percent=9.0, memory_used_gb=8.0, memory_total_gb=7.0)
    monkeypatch.setattr(hardware, "_nvidia_gpu_usage", lambda: None)
    monkeypatch.setattr(hardware, "_rocm_gpu_usage", lambda: rocm)
    assert sample_gpu_usage() == rocm


def test_sample_gpu_usage_none_when_both_probes_fail(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_nvidia_gpu_usage", lambda: None)
    monkeypatch.setattr(hardware, "_rocm_gpu_usage", lambda: None)
    assert sample_gpu_usage() is None


# --- detect_available_model_memory_gb ---


def test_model_memory_prefers_gpu_vram(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "detect_gpu_vram_gb", lambda: 24.0)
    monkeypatch.setattr(hardware, "detect_system_ram_gb", lambda: 64.0)
    assert detect_available_model_memory_gb() == (24.0, "GPU VRAM")


def test_model_memory_falls_back_to_system_ram(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "detect_gpu_vram_gb", lambda: None)
    monkeypatch.setattr(hardware, "detect_system_ram_gb", lambda: 32.0)
    assert detect_available_model_memory_gb() == (32.0, "system RAM — no GPU detected")


def test_model_memory_conservative_default(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "detect_gpu_vram_gb", lambda: None)
    monkeypatch.setattr(hardware, "detect_system_ram_gb", lambda: None)
    assert detect_available_model_memory_gb() == (4.0, "an undetected machine (conservative default)")
