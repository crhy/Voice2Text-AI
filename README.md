# Voice2Text AI

<p align="center">
  <img src="icons/io.github.crhy.voice2textai-256.png" alt="Voice2Text AI medallion logo" width="160">
</p>

Fast native Linux dictation with local AI. Record from your microphone, have
speech transcribed on-device with Faster Whisper, prompt a local Ollama model,
and hear the answer spoken back with a natural neural voice and an offline
eSpeak NG fallback.

Built with GTK 4 and libadwaita, powered by GStreamer, and distributed as a Flatpak. The
baseline is Linux-only: [docs/PLATFORM-SUPPORT.md](docs/PLATFORM-SUPPORT.md) carries the supported
distribution matrix and what is not supported yet. The application names the distribution it is
actually running on and reports its own support level in Preferences rather than assuming parity.

![Voice2Text AI 0.4 main window](docs/screenshots/v0.4.0-main.png)

## Features

- **On-device dictation** — microphone audio is transcribed locally by Faster
  Whisper (nothing leaves your machine).
- **Local AI prompts** — send the transcript to any Ollama model you have
  pulled, with streaming responses and a live GPU utilization gauge while
  it's thinking (NVIDIA and AMD).
- **Natural speech output** — Edge TTS voices stream immediately; if the
  network voice is unavailable, eSpeak NG speaks offline automatically.
- **Adaptive segmentation** — speech is split at pauses, so dictation flows
  naturally while transcribing in the background.
- **Conversation mode** — say a wake word (default "computer") and it starts
  listening, transcribes your request, asks the selected Ollama model, and
  speaks the reply back — hands-free from wake word to answer. The model
  remembers the earlier turns of the exchange, you can talk over a spoken
  reply to interrupt it, and "cancel" or "goodbye" ends the conversation by
  voice.
- **Opt-in memory of what was said** — switch on `memory_enabled` and the app
  keeps your past questions and answers on your own machine, so a later prompt
  can pull them back as context. It is off by default, secret-looking values
  are redacted before they are written, and `v2t-memory inspect/export/delete`
  is how you see, take out or purge what it holds.
- **Hardware-aware model suggestions** — Preferences shows Ollama models
  sized to fit your detected GPU VRAM (or system RAM if there's no GPU).
- **One-click Ollama install and model management** — install or update
  Ollama with a native password prompt, and pull or remove models from
  Preferences, all without a terminal.
- **Coordinated appearance** — follows the system light/dark setting, with an
  explicit override in Preferences.

## Install (Flatpak)

The easiest way is the Flatpak from the [releases](https://github.com/crhy/Voice2Text-AI/releases):

```bash
flatpak install --user Voice2Text-AI.flatpak
flatpak run io.github.crhy.voice2textai
```

For local AI, you need [Ollama](https://ollama.com/) with at least one model
pulled. Preferences → Local AI has an **Install** button that downloads the
official installer and runs it with a native password prompt (via `pkexec`),
and a **Manage models…** button that pulls or removes models — including
suggestions sized to fit your machine's detected GPU VRAM (or RAM if there's
no GPU) — without a terminal.

To do the same by hand instead:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:0.5b
```

`qwen2.5:0.5b` is the smallest useful model at well under 1 GB. Depending on
your hardware you may want a larger one — Preferences shows what fits.

The Whisper model downloads on first launch (the `base` model is the default;
smaller models use less memory and start faster).

## Run from source

Requires Python 3.11+, GTK 4, libadwaita, and GStreamer with the Python
bindings. Install the Python dependencies and launch:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python voice2text_ai.py
```

`voice2text_ai.py` is a thin launcher over the `voice2text` package; the
PyPI entry point is `voice2text-ai`.

## Keyboard shortcuts

| Shortcut            | Action                        |
| ------------------- | ----------------------------- |
| `Ctrl+R`            | Start or stop dictation       |
| `Ctrl+Shift+R`      | Start or stop conversation mode |
| `Ctrl+Enter`        | Ask AI                        |
| `Ctrl+Shift+C`      | Copy transcript               |
| `Ctrl+Shift+V`      | Copy AI response               |
| `Ctrl+L`            | Clear                         |
| `Ctrl+,`            | Preferences                   |
| `Ctrl+Q`            | Quit                          |

## Building the Flatpak

The GitHub Actions workflow generates pinned Python dependencies, builds the
Flatpak bundle, and attaches it to a draft release for every `v*` tag. To build
locally, generate the pinned module and run flatpak-builder:

```bash
git clone https://github.com/flatpak/flatpak-builder-tools.git /tmp/flatpak-builder-tools
python3 /tmp/flatpak-builder-tools/pip/flatpak-pip-generator \
  --requirements-file=packaging/flatpak/requirements.txt \
  --runtime org.gnome.Sdk//50 \
  --prefer-wheels=ctranslate2,onnxruntime,tokenizers,av,numpy,pyyaml,protobuf \
  --wheel-arches=x86_64 \
  --output=python3-requirements-flatpak
flatpak-builder --user --install --force-clean build-dir io.github.crhy.voice2textai.yml
```

## Configuration

Settings are stored in `$XDG_CONFIG_HOME/voice2text-ai/config.json` and edited
from the Preferences dialog.

Ask AI also sizes itself to your machine without a setting: it keeps the selected
Ollama model loaded between questions instead of letting the server unload and
reload the weights, and asks for the largest context (512–8192 tokens) whose
key/value cache fits the memory left after that model's weights — the same GPU
VRAM or system RAM figure the model suggestions use. If the model you picked is
bigger than the machine, the app says so before the request starts: the model's
size, your machine's memory and where that figure came from, and the smallest
suggested model to switch to. It states that limit rather than quoting a speed
it has not measured on your hardware.

### Programmable actions

In conversation mode some phrases act instead of asking the model: **"play
bossnova"** streams Soma FM's bossa-nova station, **"open \<bookmark\>"** opens
a named bookmark, **"search for \<text\>"** looks the phrase up. Actions are
stored in `$XDG_CONFIG_HOME/voice2text-ai/actions.json` as a versioned schema —
trigger phrase, typed parameters, adapter, confirmation policy — and the app
only ever runs a fixed argv list (`xdg-open`, `mpv`), never a shell string, so
nothing heard from the microphone can be reinterpreted as a command. Two
triggers that match equally well are reported as ambiguous rather than guessed.
Privileged actions (messaging, deleting, spending) are refused unless they are
explicitly permitted *and* marked for confirmation, and then they ask first.
They are edited by hand or through import/export for now; the Preferences
editor for them is still to come.

The status strip also shows which of the four desktop apps Voice2Text AI knows
about (GIMP, Blender, FreeCAD, LibreOffice) are installed, and which desktop
actions you have allowed. Nothing is allowed by default: an action has to be
named by id, and one that would replace an existing file is confirmed first.
Voice2Text AI never starts those apps by itself.

Backups and restores are covered by the `v2t-backup` CLI, which archives
settings, Ollama model manifests and optional model weights into a
GPG/AES-256 encrypted archive; see [docs/BACKUP.md](docs/BACKUP.md).

Supervised pi continuations — one allowlisted step at a time, audited and
pausable, off by default — are described in [docs/PI_AGENT.md](docs/PI_AGENT.md).
They replaced an earlier slice of the same feature that drove the OpenCode CLI;
settings written under those old names are migrated once on load.

The memory of what was said is **off until you turn it on**. With
`memory_enabled` set to `true` in that same config file, each conversation
question and its answer is appended to
`$XDG_DATA_HOME/voice2text-ai/memory.jsonl`, with secret-looking values
redacted before they are written. `v2t-memory inspect` shows what it
remembers, `v2t-memory export --output memory.json` writes it out as JSON,
`v2t-memory delete <words>` (or `delete --all`) removes what you name,
`v2t-memory prune` forgets turns older than `memory_retention_days`, and
`v2t-memory eval` scores that retrieval offline without calling a model. Nothing
is uploaded anywhere, and nothing is trained on the memory.

Platform support is documented in [docs/PLATFORM-SUPPORT.md](docs/PLATFORM-SUPPORT.md): the supported
Linux distribution matrix, what an unlisted Linux desktop must provide, and the feature/support table
for Windows, macOS and Android.

## Acknowledgements

- [Faster Whisper](https://github.com/SYSTRAN/faster-whisper) for on-device transcription
- [Ollama](https://ollama.com/) for local language models
- [Edge TTS](https://github.com/rany2/edge-tts) for natural voices
- [eSpeak NG](https://github.com/espeak-ng/espeak-ng) for offline speech
- GTK 4, libadwaita, and GStreamer

## Suggested next steps

- Release what is on `main`: it holds everything finished since 0.5.1 (programmable actions, wake name and follow-ups,
  agent continuation, backups, local memory, GPU diagnostics, the microphone fixes).
- Check a real Ollama install and its Cancel button on a machine without Ollama, both native and as a Flatpak.
- Tool use inside other apps (GIMP, Blender, LibreOffice) through MCP is still only an availability check (#23).
- Windows, macOS and Android need their own audio, packaging and permission work (#2, #10);
  see [docs/PLATFORM-SUPPORT.md](docs/PLATFORM-SUPPORT.md). [Voxa](https://github.com/crhy/voxa) is the more advanced
  assistant, so weigh new assistant features there first.

## License

MIT — see [LICENSE](LICENSE).
