"""Pin one coherent RAG and literature-graph generation for a read request."""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from src.local_state_io import publication_session

POINTER = Path("data/system/serving_generation.json")


@dataclass(frozen=True)
class ServingGeneration:
    root: Path
    extension: Path | None
    graph: Path | None
    generation: str
    source: str


_PIN: ContextVar[ServingGeneration | None] = ContextVar("tfc_serving_generation", default=None)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cached_sha(path: str, mtime_ns: int, size: int) -> str:
    from src.read_completed_rag import _cached_sha as cached_rag_sha
    return cached_rag_sha(path, mtime_ns, size)


def _within(path: Path, directory: Path, code: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(directory.resolve()):
        raise ValueError(code)
    if not resolved.exists():
        raise ValueError(code)
    return resolved


@functools.lru_cache(maxsize=8)
def _extension_ids(path: Path, expected_sha: str) -> frozenset[str]:
    # The caller checks the full inventory hash on each generation pin.
    return frozenset(row["paper_id"] for row in _read(path)["members"])


def _validated_pair(root: Path, config: dict, source: str) -> ServingGeneration:
    try:
        rag_config, graph_config = config["rag"], config["graph"]
        extension_root = root / "data/read_completed_rag/releases"
        graph_root = root / "data/scientific_graph/literature/releases"
        extension = _within(Path(rag_config["release"]), extension_root, "RAG_RELEASE_OUTSIDE_ROOT")
        graph = _within(Path(graph_config["directory"]), graph_root, "GRAPH_RELEASE_OUTSIDE_ROOT")
        inventory_path = _within(extension / "inventory.json", extension, "RAG_INVENTORY_PATH_INVALID")
        rag_manifest = _within(extension / "data/rag/manifest.json", extension, "RAG_MANIFEST_PATH_INVALID")
        validation = _within(extension / "validation.json", extension, "RAG_VALIDATION_PATH_INVALID")
        graph_manifest = _within(graph / "graph_manifest.json", graph, "GRAPH_MANIFEST_PATH_INVALID")
        validation_data = _read(validation)
        if not (
            _sha(inventory_path) == rag_config["inventory_sha256"]
            and _sha(rag_manifest) == rag_config["manifest_sha256"]
            and _sha(validation) == rag_config["validation_sha256"]
            and _sha(graph_manifest) == graph_config["manifest_sha256"]
            and validation_data.get("passed") is True
        ):
            raise ValueError("SERVING_GENERATION_HASH_MISMATCH")
        for relative, expected in validation_data.get("index_files_sha256", {}).items():
            index_path = _within(extension / relative, extension, "RAG_INDEX_PATH_INVALID")
            stat = index_path.stat()
            if _cached_sha(str(index_path), stat.st_mtime_ns, stat.st_size) != expected:
                raise ValueError("SERVING_INDEX_INTEGRITY_MISMATCH")

        manifest = _read(graph_manifest)
        snapshot = manifest["source_snapshot"]
        fingerprints = snapshot["fingerprints"]
        expected_extension_ids = _extension_ids(inventory_path, rag_config["inventory_sha256"])
        formal_registry = root / "data/system/active_formal_registry.jsonl"
        expected_formal_ids = {
            row["document_id"]
            for line in formal_registry.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
            for row in [_read_json_line(line)]
        }
        if not (
            fingerprints["extension_inventory"] == _sha(inventory_path)
            and fingerprints["formal_registry"] == _sha(formal_registry)
            and fingerprints["formal_rag"] == _sha(root / "data/rag/manifest.json")
            and fingerprints["pdf_aliases"] == _sha(root / "data/system/pdf_path_aliases.json")
            and set(snapshot["extension_ids"]) == expected_extension_ids
            and set(snapshot["formal_ids"]) == expected_formal_ids
            and set(snapshot["paper_ids"]) == expected_formal_ids | expected_extension_ids
        ):
            raise ValueError("SERVING_GENERATION_MEMBERSHIP_MISMATCH")
        if Path(snapshot["extension_release"]).resolve() != extension:
            raise ValueError("SERVING_GENERATION_RELEASE_MISMATCH")
    except (KeyError, OSError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("SERVING_GENERATION_INVALID") from exc

    encoded = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    generation = hashlib.sha256(encoded).hexdigest()
    return ServingGeneration(root, extension, graph, generation, source)


def _read_json_line(line: str) -> dict:
    return json.loads(line)


def read_pair(root: Path, config_bytes: bytes | None = None) -> ServingGeneration:
    """Validate an explicit paired pointer, or snapshot the legacy active pointers."""
    root = Path(root).resolve()
    pointer = root / POINTER
    if config_bytes is not None or pointer.is_file():
        config = json.loads(config_bytes.decode("utf-8-sig") if config_bytes is not None
                            else pointer.read_text(encoding="utf-8-sig"))
        if config.get("schema") != 1:
            raise ValueError("SERVING_GENERATION_SCHEMA_INVALID")
        return _validated_pair(root, config, "PAIRED_POINTER")

    from src import read_completed_rag
    from src.scientific_graph import literature

    extension = read_completed_rag.active_release(root)
    graph = literature.active(root)
    if extension is None or graph is None:
        config = {"schema": 1, "rag": None, "graph": None}
        encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return ServingGeneration(root, extension, graph, hashlib.sha256(encoded).hexdigest(), "LEGACY_ACTIVE_POINTERS")

    rag_active = _read(root / "data/read_completed_rag/active.json")
    graph_active = _read(root / "data/scientific_graph/literature/active.json")
    config = {
        "schema": 1,
        "rag": {
            "release": str(extension),
            "inventory_sha256": rag_active["inventory_sha256"],
            "manifest_sha256": rag_active["manifest_sha256"],
            "validation_sha256": rag_active["validation_sha256"],
        },
        "graph": {"directory": str(graph), "manifest_sha256": graph_active["manifest_sha256"]},
    }
    return _validated_pair(root, config, "LEGACY_ACTIVE_POINTERS")


def pinned_pair(root: Path) -> ServingGeneration | None:
    pin = _PIN.get()
    if pin is None:
        return None
    if pin.root != Path(root).resolve():
        raise RuntimeError("SERVING_GENERATION_ROOT_CHANGED")
    return pin


@contextmanager
def pin_request(root: Path) -> Iterator[ServingGeneration]:
    root = Path(root).resolve()
    current = _PIN.get()
    if current is not None:
        if current.root != root:
            raise RuntimeError("NESTED_SERVING_GENERATION_ROOT_CHANGED")
        yield current
        return

    with publication_session(root):
        pin = read_pair(root)
        token = _PIN.set(pin)
        try:
            yield pin
        finally:
            _PIN.reset(token)


def pinned_read(function):
    """Pin the RAG/graph pair across a public read function's full call."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def guarded(*args, **kwargs):
        bound = signature.bind_partial(*args, **kwargs)
        root = next((bound.arguments.get(name) for name in ("base_dir", "b", "base")
                     if bound.arguments.get(name) is not None), None)
        if root is None:
            return function(*args, **kwargs)
        with pin_request(Path(root)):
            return function(*args, **kwargs)

    return guarded
