from __future__ import annotations

import codecs
import contextlib
import os
import queue
import subprocess
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

INSTALL_SCRIPT_URL = "https://ollama.com/install.sh"


class InstallerError(RuntimeError):
    pass


def is_flatpak() -> bool:
    return Path("/.flatpak-info").exists()


def _fetch_install_script(timeout: float = 15.0) -> str:
    request = urllib.request.Request(INSTALL_SCRIPT_URL, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise InstallerError(f"Could not download the Ollama install script: {exc}") from exc


# What the elevated shell runs. The app cannot signal a root process, and stopping pkexec or flatpak-spawn
# would leave the install running, so the elevated side watches its own stdin: the first line is the size of
# the script, then comes the script, and when the pipe closes after that (Cancel, or the app is gone) the
# whole install, which has its own process group, is stopped.
_SUPERVISOR = """
read -r size || exit 1
script=$(head -c "$size")
exec 3<&0
setsid sh -c "$script" </dev/null 3<&- &
job=$!
(cat <&3; kill -TERM -"$job"; sleep 3; kill -KILL -"$job") >/dev/null 2>&1 &
exec 3<&-
wait "$job"
"""

CANCELLED = 130  # the exit status a shell reports for an interrupted command
_STOP_GRACE_SECONDS = 6.0


def _privileged_shell_command() -> list[str]:
    base = ["pkexec", "sh", "-c", _SUPERVISOR]
    if is_flatpak():
        # flatpak-spawn --host hands the command to the *host* pkexec, since
        # a sandboxed process cannot show a PolicyKit prompt or install onto
        # the host itself. Requires --talk-name=org.freedesktop.Flatpak.
        return ["flatpak-spawn", "--host", *base]
    return base


def _send_script(process: subprocess.Popen, script: str) -> None:
    """Hand the script over and keep the pipe open: closing it means "stop"."""
    data = script.encode()
    with contextlib.suppress(OSError, ValueError):
        process.stdin.write(b"%d\n" % len(data) + data)
        process.stdin.flush()


def _read_output(process: subprocess.Popen, output: queue.SimpleQueue[bytes | None]) -> None:
    with contextlib.suppress(OSError, ValueError):
        while chunk := os.read(process.stdout.fileno(), 65536):
            output.put(chunk)
    output.put(None)


def _stop(process: subprocess.Popen) -> None:
    """Close the pipe, which ends the install, and never wait for longer than a bounded time."""
    with contextlib.suppress(OSError):
        process.stdin.close()
    for end in (None, process.terminate, process.kill):
        if end is not None:
            with contextlib.suppress(OSError):  # a root pkexec refuses our signals
                end()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=_STOP_GRACE_SECONDS if end is None else 1.0)
            return


def install_ollama(
    *,
    on_output: Callable[[str], None],
    cancel_event: threading.Event,
) -> int:
    """Fetch the official Ollama install script and run it as root via pkexec.

    Fetching happens from inside this (network-enabled) app process; only the
    already-downloaded script text is handed to the privileged process. The
    user sees a native PolicyKit password prompt from ``pkexec`` rather than a
    terminal. Returns the installer's exit status, or ``CANCELLED`` once
    ``cancel_event`` is set: that is noticed at any moment, also while the
    installer or the password prompt is silent.

    Requires ``pkexec`` on the host, and under Flatpak also requires
    ``--talk-name=org.freedesktop.Flatpak`` so ``flatpak-spawn --host`` can
    reach the host's ``pkexec``.
    """
    if cancel_event.is_set():
        return CANCELLED
    script = _fetch_install_script()
    if cancel_event.is_set():
        return CANCELLED
    try:
        process = subprocess.Popen(
            _privileged_shell_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except FileNotFoundError as exc:
        raise InstallerError(
            "Could not find pkexec. Install Ollama manually from a terminal: "
            "curl -fsSL https://ollama.com/install.sh | sh"
        ) from exc

    output: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
    threading.Thread(target=_send_script, args=(process, script), daemon=True).start()
    threading.Thread(target=_read_output, args=(process, output), daemon=True).start()

    # Progress bars redraw one line with carriage returns; each redraw counts as a line here.
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    pending = ""
    while not cancel_event.is_set():
        try:
            chunk = output.get(timeout=0.1)
        except queue.Empty:
            continue
        if chunk is None:
            if pending.strip():
                on_output(pending)
            with contextlib.suppress(OSError):
                process.stdin.close()
            return process.wait()
        *lines, pending = (pending + decoder.decode(chunk)).replace("\r\n", "\n").replace("\r", "\n").split("\n")
        for line in lines:
            if cancel_event.is_set():
                break
            if line.strip():
                on_output(line)
    _stop(process)
    return CANCELLED
