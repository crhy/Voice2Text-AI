from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from voice2text import catalog as cat
from voice2text.catalog import (
    CatalogCache,
    CatalogUnavailable,
    LibraryTag,
    refresh_and_cache,
    _describe,
    _version_key,
    _visible_text,
)
from voice2text.hardware import ModelSuggestion


def _no_network():
    """The targets parse or store only; nothing here may reach the library."""
    return patch.object(
        cat, "_fetch", lambda url, timeout: (_ for _ in ()).throw(AssertionError(f"network: {url}"))
    )


# --- _visible_text: parsing rides the page's visible text, not its markup ---


def test_every_tag_becomes_a_newline():
    assert _visible_text("a<p>b</p>c") == "a\nb\nc"


def test_tag_attributes_are_invisible_to_the_parser():
    assert _visible_text('<p class=x id="y" data-z=1>Qwen3.5</p>') == "\nQwen3.5\n"


def test_entities_decode_and_blank_runs_collapse():
    page = '<p class=x>Qwen3.5</p>\n<p>40&nbsp;GB\t\t&amp;3939</p>'
    assert _visible_text(page) == "\nQwen3.5\n\n\n40 GB &3939\n"


def test_numeric_entities_decode():
    assert _visible_text("<b>&#39;quoted&#39;</b>") == "\n'quoted'\n"


def test_nbsp_and_space_tab_runs_become_one_space_but_newlines_survive():
    assert _visible_text("a&nbsp;&nbsp; \t b\nc") == "a b\nc"


def test_a_class_only_redesign_parses_to_the_same_text():
    old = '<span class="tag-name">qwen3.5:4b</span> • 3.4GB • 256K context'
    new = '<b class="v2-name" data-gen="2027">qwen3.5:4b</b> • 3.4GB • 256K context'
    assert _visible_text(new) == _visible_text(old) == "\nqwen3.5:4b\n • 3.4GB • 256K context"


# --- _version_key: plain families sort by generation, everything else ranks lowest ---


def test_unversioned_family_ranks_as_generation_zero():
    assert _version_key("qwen") == (0,)


def test_dotted_versions_parse_to_int_tuples_not_strings():
    key = _version_key("llama3.2")
    assert key == (3, 2)
    assert all(isinstance(part, int) for part in key)


def test_single_versions_are_one_part_keys():
    assert [_version_key(f) for f in ("qwen3", "gemma3", "phi4")] == [(3,), (3,), (4,)]


def test_specialised_and_uppercase_names_fall_to_generation_zero():
    for family in ("qwen2.5vl", "qwen3-coder", "Qwen3"):
        assert _version_key(family) == (0,)


def test_unversioned_and_specialised_never_outrank_a_numbered_generation():
    assert (0,) < (3,) < (3, 2)
    mixed = ["llama3.2", "llama4", "qwen3", "qwen", "Qwen3", "qwen3-coder"]
    assert sorted(mixed, key=_version_key) == [
        "qwen",
        "Qwen3",
        "qwen3-coder",
        "qwen3",
        "llama3.2",
        "llama4",
    ]


# --- _describe: the frozen wording a discovered model gets in the catalog ---


def test_describe_says_stem_then_tag_then_context():
    tag = LibraryTag(name="qwen3.5:14b", size_gb=9.4, context="256K", modality="text")
    assert _describe(tag) == "qwen3.5 at 14b, 256K context"


def test_describe_never_mentions_the_size():
    small = LibraryTag(name="llama3.2:1b", size_gb=1.0, context="128K", modality="text")
    large = LibraryTag(name="llama3.2:1b", size_gb=99.0, context="128K", modality="text")
    assert _describe(small) == _describe(large) == "llama3.2 at 1b, 128K context"


# --- refresh_and_cache: what lands in the cache file, and what a failed run leaves ---


def test_refresh_and_cache_stores_the_discovered_catalog_and_returns_it(tmp_path):
    discovered = (ModelSuggestion("qwen3.5:4b", 2.6, "d", False),)
    seen: dict[str, object] = {}

    def fake_discover(*, base_url: str, timeout: float):
        seen["base_url"] = base_url
        seen["timeout"] = timeout
        return discovered

    path = tmp_path / "model-catalog.json"
    cache = CatalogCache(path)
    with patch.object(cat, "discover_catalog", fake_discover), _no_network():
        result = refresh_and_cache(cache, base_url="https://example.invalid/library", timeout=3.0)
    assert result is discovered
    assert seen == {"base_url": "https://example.invalid/library", "timeout": 3.0}
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["models"] == [
        {"name": "qwen3.5:4b", "approx_gb": 2.6, "description": "d", "curated": False}
    ]
    assert isinstance(payload["fetched_at"], float)
    assert cache.load() == discovered


def test_refresh_and_cache_leaves_the_previous_cache_untouched_when_discovery_fails(tmp_path):
    path = tmp_path / "model-catalog.json"
    cache = CatalogCache(path)
    cache.save((ModelSuggestion("qwen3:8b", 5.2, "kept", True),))
    before = path.read_bytes()

    def fail(*, base_url: str, timeout: float):
        raise CatalogUnavailable("library is down")

    with patch.object(cat, "discover_catalog", fail), _no_network(), pytest.raises(
        CatalogUnavailable
    ):
        refresh_and_cache(cache, base_url="https://example.invalid/library", timeout=3.0)
    assert path.read_bytes() == before
    assert cache.load() == (ModelSuggestion("qwen3:8b", 5.2, "kept", True),)
