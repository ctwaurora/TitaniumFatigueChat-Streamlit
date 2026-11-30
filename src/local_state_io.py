"""Small shared primitives for local checkpoints and single-writer journals.

Atomic replacement protects one file, not a multi-file publication. Callers
must still hold their workflow/read-modify-write lock. File contents are
flushed before replacement; this is not a guarantee against every filesystem,
power-loss, antivirus or network-drive failure.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, TextIO
import functools
import inspect
import threading

_publication_locks: dict[str, Any] = {}
_publication_mutex = threading.Lock()
_publication_owner = threading.local()


def publication_state(base_dir: Path, status: str, **details: Any) -> None:
    """Durable serving barrier for the existing multi-file release transaction."""
    atomic_write_json(Path(base_dir) / '.publication_state.json',
                      {'status': status, **details}, retries=8)


@contextmanager
def publication_session(base_dir: Path, *, write: bool = False, timeout: float | None = None):
    from filelock import FileLock
    root = Path(base_dir).resolve()
    key = str(root)
    with _publication_mutex:
        lock = _publication_locks.setdefault(key, FileLock(str(root / '.publication.lock')))
    # A legitimate multi-file publish can take longer than a fixed 30 seconds.
    # Waiting readers resume on the same checkpoint after commit/rollback. OS
    # locks release on writer death; the durable marker then demands recovery.
    # Callers needing a bounded UI wait can still supply an explicit timeout.
    with lock.acquire(timeout=(0 if write else -1) if timeout is None else timeout):
        marker = root / '.publication_state.json'
        state = json.loads(marker.read_text(encoding='utf-8')) if marker.is_file() else {}
        owners = getattr(_publication_owner, 'roots', set())
        if state.get('status') in {'BUILDING', 'RECOVERY_REQUIRED'} and not write and key not in owners:
            raise RuntimeError('PUBLICATION_RECOVERY_REQUIRED')
        previous = set(owners)
        if write:
            _publication_owner.roots = previous | {key}
        try:
            yield
        except BaseException:
            current = json.loads(marker.read_text(encoding='utf-8')) if marker.is_file() else {}
            if write and current.get('status') == 'BUILDING':
                publication_state(root, 'RECOVERY_REQUIRED',
                                  **{k: v for k, v in current.items() if k != 'status'})
            raise
        finally:
            _publication_owner.roots = previous


def publication_read(function):
    """Hold one coherent generation through an actual public read entry point."""
    signature = inspect.signature(function)
    @functools.wraps(function)
    def guarded(*args, **kwargs):
        bound = signature.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        root = bound.arguments.get('base_dir')
        if root is None:
            return function(*args, **kwargs)
        with publication_session(Path(root)):
            return function(*args, **kwargs)
    return guarded


def replace_with_retry(source: Path, target: Path, *, retries: int = 5,
                       retry_delay: float = 0.1, max_delay: float = 1.6) -> None:
    """Retry sharing/permission errors only; never silently report success."""
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 1:
        raise ValueError("retries must be a positive integer")
    if retry_delay < 0 or max_delay < 0:
        raise ValueError("retry delays must be non-negative")
    delay = min(retry_delay, max_delay)
    for attempt in range(retries):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt + 1 == retries:
                raise
            time.sleep(delay)
            delay = min(delay * 2, max_delay)


@contextmanager
def atomic_text_writer(path: Path, *, retries: int = 5,
                       encoding: str = "utf-8", newline: str | None = "\n") -> Iterator[TextIO]:
    """Write to an exclusive same-directory temporary file, close, then replace."""
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 1:
        raise ValueError("retries must be a positive integer")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        # fdopen owns the descriptor once it succeeds. Close it ourselves if
        # opening the text wrapper fails (e.g. an invalid encoding).
        try:
            stream = os.fdopen(fd, "w", encoding=encoding, newline=newline)
        except BaseException:
            os.close(fd)
            raise
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        replace_with_retry(temporary, path, retries=retries)
    finally:
        # Cleanup must not hide the original serialization/fsync/replace error.
        # A sharing violation can leave the unique temp file for later review.
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def atomic_write_text(path: Path, text: str, *, retries: int = 5,
                      newline: str | None = "\n") -> None:
    with atomic_text_writer(path, retries=retries, newline=newline) as stream:
        stream.write(text)


def atomic_write_json(path: Path, value: Any, *, retries: int = 5,
                      indent: int | None = 2, sort_keys: bool = False,
                      trailing_newline: bool = True, newline: str | None = "\n") -> None:
    content = json.dumps(value, ensure_ascii=False, indent=indent, sort_keys=sort_keys)
    atomic_write_text(path, content + ("\n" if trailing_newline else ""),
                      retries=retries, newline=newline)


def atomic_write_jsonl(path: Path, rows: Iterable[dict], *, retries: int = 5,
                       sort_keys: bool = False) -> None:
    # Stream rows; a generator failure leaves the previous checkpoint intact.
    with atomic_text_writer(path, retries=retries) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=sort_keys) + "\n")


def _unterminated_tail(stream, size: int, block_size: int = 8192) -> tuple[int, bytes]:
    """Read only the last unterminated record, not the complete growing journal."""
    if not size:
        return size, b""
    stream.seek(size - 1)
    if stream.read(1) == b"\n":
        return size, b""
    position = size
    parts = []
    while position:
        start = max(0, position - block_size)
        stream.seek(start)
        block = stream.read(position - start)
        separator = block.rfind(b"\n")
        if separator >= 0:
            parts.append(block[separator + 1:])
            return start + separator + 1, b"".join(reversed(parts))
        parts.append(block)
        position = start
    return 0, b"".join(reversed(parts))


def append_jsonl_record(path: Path, record: Any) -> None:
    """Append a durable row; caller must serialize writers with a lock.

    Preserve a crash-truncated last row before removing it. A valid final row
    lacking only its newline is retained. Complete corrupt records are never
    removed; read_jsonl_journal will still reject them.
    """
    data = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        start, tail = _unterminated_tail(stream, stream.tell())
        if tail:
            try:
                json.loads(tail)
            except (ValueError, UnicodeDecodeError):
                audit = path.with_name(path.name + ".crash_tail." + hashlib.sha256(tail).hexdigest()[:12])
                try:
                    with audit.open("xb") as backup:
                        backup.write(tail)
                        backup.flush()
                        os.fsync(backup.fileno())
                except FileExistsError:
                    if audit.read_bytes() != tail:
                        raise RuntimeError("JOURNAL_CRASH_TAIL_BACKUP_MISMATCH")
                stream.truncate(start)
            else:
                stream.seek(0, os.SEEK_END)
                stream.write(b"\n")
        stream.seek(0, os.SEEK_END)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl_journal(path: Path) -> list[Any]:
    """Read complete records; ignore only an incomplete final crash record."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            try:
                rows.append(json.loads(line))
            except (ValueError, UnicodeDecodeError) as exc:
                if line.endswith(b"\n"):
                    raise RuntimeError("JOURNAL_INTEGRITY_ERROR") from exc
                # Iteration without a newline can only be the final record.
                # Preserve its bytes until an explicitly locked append repairs it.
    return rows
