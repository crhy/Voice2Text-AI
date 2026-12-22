"""The installer is exercised with the real supervising shell; only pkexec is left out."""

from __future__ import annotations

import os
import threading
import time
from unittest.mock import patch

import pytest

from voice2text import installer


def run(script: str, on_output=None, cancel_event=None) -> tuple[int, list[str]]:
    lines: list[str] = []
    event = cancel_event or threading.Event()

    def capture(line: str) -> None:
        lines.append(line)
        if on_output:
            on_output(line, event)

    with (
        patch.object(installer, "_fetch_install_script", return_value=script),
        patch.object(installer, "_privileged_shell_command", return_value=["sh", "-c", installer._SUPERVISOR]),
    ):
        return installer.install_ollama(on_output=capture, cancel_event=event), lines


def gone(pid_file) -> bool:
    try:
        os.kill(int(pid_file.read_text()), 0)
    except ProcessLookupError:
        return True
    return False


def test_the_command_goes_through_the_host_when_sandboxed() -> None:
    with patch.object(installer, "is_flatpak", return_value=False):
        native = installer._privileged_shell_command()
    with patch.object(installer, "is_flatpak", return_value=True):
        assert installer._privileged_shell_command() == ["flatpak-spawn", "--host", *native]
    assert native[:3] == ["pkexec", "sh", "-c"]


def test_output_and_exit_status_come_through() -> None:
    assert run("echo one; echo; echo two >&2; printf 'no newline'; exit 7") == (7, ["one", "two", "no newline"])


def test_progress_redraws_are_separate_lines() -> None:
    assert run(r"printf '10%%\r20%%\r\ndone \303\251\n'") == (0, ["10%", "20%", "done é"])


def test_a_large_script_arrives_whole() -> None:
    assert run("# " + "x" * 60_000 + "\necho end") == (0, ["end"])


@pytest.mark.parametrize(
    "script",
    [
        "echo $$ > {pid}; exec sleep 60",  # silent
        "echo $$ > {pid}; printf 'password: '; exec sleep 60",  # a prompt without a newline
        "echo $$ > {pid}; trap '' TERM; while :; do sleep 1; done",  # ignores the first signal
    ],
)
def test_cancel_stops_the_install_itself(tmp_path, script) -> None:
    pid = tmp_path / "pid"
    event = threading.Event()

    def cancel_when_running() -> None:
        while not (pid.exists() and pid.read_text().strip()):
            time.sleep(0.02)
        event.set()

    threading.Thread(target=cancel_when_running, daemon=True).start()
    started = time.monotonic()
    status, _ = run(script.format(pid=pid), cancel_event=event)
    assert status == installer.CANCELLED
    assert time.monotonic() - started < 8
    deadline = time.monotonic() + 5
    while not gone(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert gone(pid)


def test_no_output_is_delivered_after_cancelling() -> None:
    status, lines = run("echo one; echo two; sleep 60", lambda line, event: event.set())
    assert (status, lines) == (installer.CANCELLED, ["one"])


def test_a_cancel_before_or_during_the_download_never_starts_anything() -> None:
    event = threading.Event()

    def fetch() -> str:
        event.set()
        return "echo hi"

    with patch("subprocess.Popen", side_effect=AssertionError("started")):
        with patch.object(installer, "_fetch_install_script", side_effect=fetch):
            assert installer.install_ollama(on_output=print, cancel_event=event) == installer.CANCELLED
        with patch.object(installer, "_fetch_install_script", side_effect=AssertionError("downloaded")):
            assert installer.install_ollama(on_output=print, cancel_event=event) == installer.CANCELLED


def test_install_ollama_raises_a_clear_error_when_pkexec_is_missing() -> None:
    with (
        patch.object(installer, "_fetch_install_script", return_value="echo hi"),
        patch("subprocess.Popen", side_effect=FileNotFoundError),
        pytest.raises(installer.InstallerError),
    ):
        installer.install_ollama(on_output=lambda _line: None, cancel_event=threading.Event())
