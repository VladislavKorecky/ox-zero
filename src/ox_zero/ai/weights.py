"""Network weights, named by their SHA-256 hash and fetched on first use (#49).

Each weights file is a release asset of the ox-zero-weights repository, named by its hash, in
a release tagged `sha256-<hash>` (GitHub refuses a tag of 64 hex characters, which would look
like a commit hash). The program downloads a file the first time an engine needs
it into a cache shared by every build, checks its hash and reuses it after that. The hash is the
identity, so hosting can move without changing any engine.
"""

import hashlib
import http.client
import os
import sys
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

WEIGHTS_URL = (
    "https://github.com/VladislavKorecky/ox-zero-weights/releases/download/"
    "sha256-{digest}/{digest}.safetensors"
)
# Seconds to wait on the server before a download fails.
TIMEOUT = 60


class WeightsUnavailable(Exception):
    """Weights that can't be downloaded or don't match their hash."""


def cache_directory() -> Path:
    """Where downloaded weights are kept: the platform's cache folder for ox-zero."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "ox-zero" / "weights"


def fetch(
    digest: str,
    cache: Path | None = None,
    download: Callable[[str], bytes] | None = None,
) -> Path:
    """The path of the weights file with this SHA-256 hash, downloading it into the cache if
    it isn't there or doesn't match. Raises WeightsUnavailable if it can't be got."""
    cache = cache_directory() if cache is None else cache
    download = _download if download is None else download
    path = cache / f"{digest}.safetensors"
    if _cached(path, digest):
        return path
    url = WEIGHTS_URL.format(digest=digest)
    try:
        content = download(url)
    # OSError covers urllib's URLError and HTTPError; HTTPException a body cut short.
    except (OSError, http.client.HTTPException) as error:
        raise WeightsUnavailable(f"cannot download weights {digest}: {error}") from error
    if _sha256(content) != digest:
        raise WeightsUnavailable(f"weights downloaded from {url} don't match their hash")
    temporary = None
    try:
        cache.mkdir(parents=True, exist_ok=True)
        # Written beside the target and renamed, so a reader never sees half a file.
        with tempfile.NamedTemporaryFile(dir=cache, delete=False, suffix=".partial") as file:
            temporary = Path(file.name)
            file.write(content)
        temporary.replace(path)
    except OSError as error:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise WeightsUnavailable(f"cannot cache weights {digest} in {cache}: {error}") from error
    return path


def _cached(path: Path, digest: str) -> bool:
    """Whether the cache holds a readable file with the right hash at path."""
    try:
        return _sha256(path.read_bytes()) == digest
    except OSError:  # missing or unreadable: fetch it again
        return False


def _download(url: str) -> bytes:
    """The body of a URL."""
    with urllib.request.urlopen(url, timeout=TIMEOUT) as response:
        return response.read()


def _sha256(content: bytes) -> str:
    """The SHA-256 hash of content, in hexadecimal."""
    return hashlib.sha256(content).hexdigest()
