"""Rights-scoped, disk-backed read access for a layered cloud release."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
from urllib.parse import urlsplit

from filelock import FileLock
import requests


REPOSITORY_API = "https://api.github.com/repos/ctwaurora/TitaniumFatigueChat-Private-RAG"
ASSET_URL = re.compile(re.escape(REPOSITORY_API) + r"/releases/assets/[0-9]+\Z")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch_asset(url: str, expected: str, token: str, destination: Path,
                *, expected_size: int | None = None, limit: int = 512 * 1024 * 1024) -> Path:
    if not ASSET_URL.fullmatch(url) or not re.fullmatch(r"[0-9a-f]{64}", expected) or not token:
        raise ValueError("Bad private release asset identity")
    if expected_size is not None and not 0 < expected_size <= limit:
        raise ValueError("Bad private release asset size")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock", timeout=300):
        if destination.is_file() and (expected_size is None or destination.stat().st_size == expected_size) \
                and digest(destination) == expected:
            return destination
        temporary = destination.with_suffix(destination.suffix + ".part")
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(url, headers={"Accept": "application/octet-stream",
                                   "X-GitHub-Api-Version": "2022-11-28",
                                   "Authorization": "Bearer " + token}, stream=True,
                                   allow_redirects=False, timeout=(12, 90))
            try:
                if response.is_redirect:
                    redirect = response.headers["Location"]
                    host = urlsplit(redirect)
                    if (host.scheme != "https" or host.username or host.port not in (None,443)
                            or host.hostname not in {"release-assets.githubusercontent.com",
                                                     "objects.githubusercontent.com"}):
                        raise ValueError("Unexpected private asset redirect")
                    response.close()
                    response = session.get(redirect, stream=True, allow_redirects=False, timeout=(12,90))
                if response.status_code != 200:
                    raise ValueError("Private asset HTTP " + str(response.status_code))
                h = hashlib.sha256()
                with temporary.open("wb") as output:
                    for block in response.iter_content(1024 * 1024):
                        if not block:
                            continue
                        h.update(block)
                        output.write(block)
                        if output.tell() > (expected_size or limit):
                            raise ValueError("Private asset exceeds expected length")
                    if expected_size is not None and output.tell() != expected_size:
                        raise ValueError("Private asset size mismatch")
                if h.hexdigest() != expected:
                    raise ValueError("Private asset SHA mismatch")
                temporary.replace(destination)
                return destination
            finally:
                response.close()
                if temporary.exists():
                    temporary.unlink()
