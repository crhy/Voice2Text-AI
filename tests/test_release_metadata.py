from __future__ import annotations

import re
import struct
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

from voice2text import APP_VERSION

ROOT = Path(__file__).resolve().parents[1]


def test_release_versions_match() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    metainfo = ET.parse(ROOT / "io.github.crhy.voice2textai.metainfo.xml").getroot()
    release = metainfo.find("./releases/release")

    assert project["project"]["version"] == APP_VERSION
    assert release is not None
    assert release.attrib["version"] == APP_VERSION


def test_license_metadata_matches_license_file() -> None:
    metainfo = ET.parse(ROOT / "io.github.crhy.voice2textai.metainfo.xml").getroot()
    assert metainfo.findtext("project_license") == "MIT"
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")


def test_desktop_entry_and_metainfo_prefer_sound_and_video() -> None:
    desktop = (ROOT / "io.github.crhy.voice2textai.desktop").read_text(encoding="utf-8")
    match = re.search(r"^Categories=(\S*)$", desktop, re.MULTILINE)
    assert match is not None
    assert match.group(1) == "AudioVideo;Audio;Utility;"

    categories = [c for c in match.group(1).split(";") if c]
    assert categories[0] == "AudioVideo"
    assert "Accessibility" not in categories

    metainfo = ET.parse(ROOT / "io.github.crhy.voice2textai.metainfo.xml").getroot()
    metainfo_categories = {node.text for node in metainfo.findall("./category")}
    assert metainfo_categories == set(categories)


def test_flatpak_manifest_and_launcher_agree() -> None:
    manifest = (ROOT / "io.github.crhy.voice2textai.yml").read_text(encoding="utf-8")
    launcher = (ROOT / "packaging/flatpak/voice2text-ai").read_text(encoding="utf-8")

    command = re.search(r"^command:\s*(\S+)", manifest, re.MULTILINE)
    assert command is not None
    assert command.group(1) == "voice2text-ai"
    assert "/app/lib/voice2text-ai/voice2text_ai.py" in launcher


def test_cuda_payload_stays_below_ostree_safety_limit() -> None:
    manifest = (ROOT / "io.github.crhy.voice2textai.yml").read_text(encoding="utf-8")

    # CUDA 12.8's libcublasLt shared object exceeds OSTree's hard 512 MiB
    # decompressed-object limit and produces a bundle that current Flatpak
    # cannot import.  CUDA 12.6.4.1 provides the same libcublas.so.12 ABI and
    # its largest installed shared object is 491,106,832 bytes.
    assert "libcublas-linux-x86_64-12.6.4.1-archive.tar.xz" in manifest
    assert "libcublasLt.so.12.6.4.1" in manifest
    assert "libcublas-linux-x86_64-12.8" not in manifest


def test_flatpak_uses_supported_runtime_and_python_wheels() -> None:
    manifest = (ROOT / "io.github.crhy.voice2textai.yml").read_text(encoding="utf-8")
    requirements = (ROOT / "python3-requirements-flatpak.json").read_text(
        encoding="utf-8"
    )

    assert "runtime-version: '50'" in manifest
    assert "cp313" in requirements
    assert "cp312" not in requirements


def test_readme_leads_with_the_project_logo() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    logo = ROOT / "icons" / "io.github.crhy.voice2textai-256.png"
    assert logo.is_file()

    logo_ref = readme.find("icons/io.github.crhy.voice2textai-256.png")
    screenshot = readme.find("docs/screenshots/")
    assert logo_ref != -1
    assert screenshot != -1
    assert logo_ref < screenshot

    # The 256 medallion is the identity the Flatpak installs and the desktop
    # entry resolves, so the README must show the same bytes.
    assert logo.read_bytes() == (
        ROOT / "icons" / "io.github.crhy.voice2textai.png"
    ).read_bytes()

    # The repository-root logo.png is shared byte-for-byte with voxa's artwork;
    # Voice2Text must never point the README at it.
    assert not re.search(r'(\]\(|src=")logo\.png', readme)


def test_application_icon_pack_is_complete() -> None:
    master = ROOT / "icons" / "io.github.crhy.voice2textai-1024.png"
    assert master.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    for size in (16, 24, 32, 48, 64, 128, 256, 512):
        icon = ROOT / "icons" / "hicolor" / f"{size}x{size}" / "apps" / (
            "io.github.crhy.voice2textai.png"
        )
        data = icon.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert struct.unpack(">II", data[16:24]) == (size, size)

    exported = ROOT / "icons" / "io.github.crhy.voice2textai.png"
    assert exported.read_bytes() == (
        ROOT / "icons" / "io.github.crhy.voice2textai-256.png"
    ).read_bytes()
