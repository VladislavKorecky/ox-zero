"""Weights fetching tests. Expected behaviour comes from #16 and #49: weights are named by their
SHA-256 hash, downloaded on first use into a cache keyed by that hash, and checked; a file that
can't be got or doesn't match its hash is WeightsUnavailable."""

import hashlib
from pathlib import Path

import pytest

from ox_zero.ai.weights import WEIGHTS_URL, WeightsUnavailable, cache_directory, fetch

CONTENT = b"pretend safetensors"
DIGEST = hashlib.sha256(CONTENT).hexdigest()


def serving(content: bytes, calls: list[str]):
    def download(url: str) -> bytes:
        calls.append(url)
        return content

    return download


def test_downloads_once_then_uses_the_cache(tmp_path) -> None:
    calls: list[str] = []
    path = fetch(DIGEST, tmp_path, serving(CONTENT, calls))
    assert path == tmp_path / f"{DIGEST}.safetensors"
    assert path.read_bytes() == CONTENT
    assert calls == [WEIGHTS_URL.format(digest=DIGEST)]
    assert fetch(DIGEST, tmp_path, serving(CONTENT, calls)) == path
    assert len(calls) == 1


def test_the_url_names_the_release_and_file_by_the_hash() -> None:
    # GitHub refuses a tag of 64 hex characters, so the release's tag prefixes the hash with
    # its algorithm; the file keeps the bare hash as its name.
    url = WEIGHTS_URL.format(digest=DIGEST)
    assert url == (
        "https://github.com/VladislavKorecky/ox-zero-weights/releases/download/"
        f"sha256-{DIGEST}/{DIGEST}.safetensors"
    )


def test_refuses_a_download_that_does_not_match_its_hash(tmp_path) -> None:
    with pytest.raises(WeightsUnavailable, match="hash"):
        fetch(DIGEST, tmp_path, serving(b"something else", []))
    assert list(tmp_path.iterdir()) == []


def test_replaces_a_corrupted_cached_file(tmp_path) -> None:
    (tmp_path / f"{DIGEST}.safetensors").write_bytes(b"corrupted")
    calls: list[str] = []
    path = fetch(DIGEST, tmp_path, serving(CONTENT, calls))
    assert path.read_bytes() == CONTENT
    assert len(calls) == 1


def test_a_failed_download_is_unavailable(tmp_path) -> None:
    def offline(url: str) -> bytes:
        raise OSError("no network")

    with pytest.raises(WeightsUnavailable, match="no network"):
        fetch(DIGEST, tmp_path, offline)


def test_creates_the_cache_directory(tmp_path) -> None:
    cache = tmp_path / "a" / "b"
    fetch(DIGEST, cache, serving(CONTENT, []))
    assert (cache / f"{DIGEST}.safetensors").exists()


def test_cache_directory_on_macos(monkeypatch) -> None:
    monkeypatch.setattr("sys.platform", "darwin")
    expected = Path.home() / "Library" / "Caches" / "ox-zero" / "weights"
    assert cache_directory() == expected


def test_cache_directory_on_linux_follows_xdg(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert cache_directory() == tmp_path / "ox-zero" / "weights"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert cache_directory() == Path.home() / ".cache" / "ox-zero" / "weights"


def test_a_download_cut_short_is_unavailable(tmp_path) -> None:
    import http.client

    def truncated(url: str) -> bytes:
        raise http.client.IncompleteRead(b"half", 100)

    with pytest.raises(WeightsUnavailable):
        fetch(DIGEST, tmp_path, truncated)


def test_a_failed_cache_write_leaves_no_partial_file(tmp_path, monkeypatch) -> None:
    def refuse(self, target):
        raise OSError("disk full")

    monkeypatch.setattr("pathlib.Path.replace", refuse)
    with pytest.raises(WeightsUnavailable, match="disk full"):
        fetch(DIGEST, tmp_path, serving(CONTENT, []))
    assert list(tmp_path.iterdir()) == []


def test_an_unreadable_cached_file_is_fetched_again(tmp_path) -> None:
    cached = tmp_path / f"{DIGEST}.safetensors"
    cached.write_bytes(CONTENT)
    cached.chmod(0)
    calls: list[str] = []
    try:
        path = fetch(DIGEST, tmp_path, serving(CONTENT, calls))
        assert path.read_bytes() == CONTENT
        assert len(calls) == 1
    finally:
        cached.chmod(0o644)
