"""Rights-scoped, disk-backed read access for a layered cloud release."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import threading
from urllib.parse import urlsplit
import zipfile

from filelock import FileLock
import requests


REPOSITORY_API = "https://api.github.com/repos/ctwaurora/TitaniumFatigueChat-Private-RAG"
ASSET_URL = re.compile(re.escape(REPOSITORY_API) + r"/releases/assets/[0-9]+\Z")
CORE_FILES = {"manifest.json", "metadata.json", "graph.sqlite3", "rag.sqlite3",
              "vector-ids-formal.json", "vectors-formal.npy",
              "vector-ids-extension.json", "vectors-extension.npy"}
STOP = {"the", "and", "for", "with", "from", "that", "this", "what", "which",
        "paper", "papers", "study", "studies", "effect", "fatigue", "ti", "6al", "4v"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _readonly(path: Path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def fetch_asset(url: str, expected: str, token: str, destination: Path) -> Path:
    if not ASSET_URL.fullmatch(url) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Unexpected private release asset identity")
    if destination.is_file() and digest(destination) == expected:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock", timeout=300):
        if destination.is_file() and digest(destination) == expected:
            return destination
        session = requests.Session()
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            response = session.get(url, headers={"Accept": "application/octet-stream",
                          "Authorization": "Bearer " + token}, stream=True,
                          allow_redirects=False, timeout=(8, 60))
            if response.is_redirect:
                redirect = response.headers["Location"]
                host = urlsplit(redirect)
                if host.scheme != "https" or not (host.hostname or "").endswith(".githubusercontent.com"):
                    raise ValueError("Unexpected private asset redirect")
                response.close()
                response = session.get(redirect, stream=True, allow_redirects=False, timeout=(8, 90))
            if response.status_code != 200:
                raise ValueError("Private release HTTP " + str(response.status_code))
            h = hashlib.sha256()
            with temporary.open("wb") as output:
                for block in response.iter_content(1024 * 1024):
                    if not block:
                        continue
                    h.update(block)
                    output.write(block)
                    if output.tell() > 512 * 1024 * 1024:
                        raise ValueError("Unexpected asset size")
            if h.hexdigest() != expected:
                raise ValueError("Private asset SHA mismatch")
            temporary.replace(destination)
            return destination
        finally:
            temporary.unlink(missing_ok=True)
            if "response" in locals():
                response.close()
            session.close()


def mount_core(archive: Path, expected: str, cache: Path) -> Path:
    if digest(archive) != expected:
        raise ValueError("Core archive SHA mismatch")
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / expected
    with FileLock(str(target) + ".lock", timeout=300):
        if (target / ".verified").is_file() and (target / ".verified").read_text() == expected:
            return target
        if target.exists():
            raise ValueError("Incomplete core mount")
        stage = Path(tempfile.mkdtemp(dir=cache))
        try:
            with zipfile.ZipFile(archive) as source:
                if set(source.namelist()) != CORE_FILES or source.testzip():
                    raise ValueError("Core archive membership mismatch")
                if sum(item.file_size for item in source.infolist()) > 600 * 1024 * 1024:
                    raise ValueError("Unexpected core size")
                for name in sorted(CORE_FILES):
                    with source.open(name) as input_stream, (stage / name).open("wb") as output:
                        shutil.copyfileobj(input_stream, output, length=1024 * 1024)
            manifest = _read(stage / "manifest.json")
            if (manifest.get("schema") != "tfc-compliant-layered-assets-1"
                    or manifest.get("metadata_papers") != 1136
                    or manifest.get("cloud_rag_papers") != 137):
                raise ValueError("Unexpected rights-scoped manifest")
            for name in CORE_FILES - {"manifest.json"}:
                entry = manifest["assets"][name]
                if (stage / name).stat().st_size != entry["bytes"] or digest(stage / name) != entry["sha256"]:
                    raise ValueError(f"Core member checksum mismatch: {name}")
            (stage / ".verified").write_text(expected, encoding="ascii")
            stage.rename(target)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return target


class CompliantStore:
    def __init__(self, root: Path, *, token: str = "", local_pdf_dir: Path | None = None):
        self.root = Path(root)
        self.manifest = _read(self.root / "manifest.json")
        self.papers = {row["paper_id"]: row for row in _read(self.root / "metadata.json")["documents"]}
        if len(self.papers) != 1136:
            raise ValueError("Metadata membership mismatch")
        self.token = token
        self.local_pdf_dir = local_pdf_dir
        self._pdf_lock = threading.RLock()
        self._pdf_cache: OrderedDict[str, Path] = OrderedDict()

    @staticmethod
    def _terms(question: str) -> list[str]:
        from src.research_topics import expand_topic_query
        expanded = expand_topic_query(question)
        return list(dict.fromkeys(term for term in re.findall(
            r"[a-zA-Z][a-zA-Z0-9]{2,}", expanded.casefold()) if term not in STOP))[:18]

    def search_pages(self, question: str, limit: int = 10) -> list[dict]:
        terms = self._terms(question)
        if not terms:
            return []
        expression = " OR ".join('"' + term + '"' for term in terms)
        found = []
        seen = {}
        with closing(_readonly(self.root / "rag.sqlite3")) as db:
            for row in db.execute("SELECT c.doc_id,c.paper_id,c.pdf_sha256,c.physical_page,"
                                  "c.partition,c.title,c.body,bm25(search) FROM search "
                                  "JOIN chunks c ON c.rowid=search.rowid "
                                  "WHERE search MATCH ? AND c.layer='page' ORDER BY bm25(search) LIMIT 120",
                                  (expression,)):
                doc_id, pid, sha, page, partition, title, body, score = row
                if seen.get(pid, 0) >= 2:
                    continue
                found.append({"doc_id": doc_id, "paper_id": pid, "pdf_sha256": sha,
                              "physical_page": page, "partition": partition,
                              "title": title, "text": body, "score": score})
                seen[pid] = seen.get(pid, 0) + 1
                if len(found) >= limit:
                    break
        return found

    def graph_nodes(self, query: str, limit: int = 20, kinds: tuple[str, ...] | None = None) -> list[dict]:
        if not query.strip():
            return []
        kind_filter = " AND kind IN (" + ",".join("?" for _ in kinds) + ")" if kinds else ""
        with closing(_readonly(self.root / "graph.sqlite3")) as db:
            found = db.execute("SELECT id,kind,label,paper_id FROM nodes "
                               "WHERE (label LIKE ? OR id=?)" + kind_filter +
                               " ORDER BY CASE WHEN label=? THEN 0 ELSE 1 END,kind,id LIMIT ?",
                               ("%" + query.strip() + "%", query.strip(), *(kinds or ()),
                                query.strip(), limit)).fetchall()
        return [dict(zip(("id", "kind", "label", "paper_id"), row)) for row in found]

    def graph_relations(self, node_id: str, limit: int = 80) -> list[dict]:
        with closing(_readonly(self.root / "graph.sqlite3")) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT r.id,r.source_id,r.target_id,r.kind,r.evidence_id,"
                              "COALESCE(r.paper_id,s.paper_id) paper_id,"
                              "COALESCE(r.pdf_sha256,s.pdf_sha256) pdf_sha256,"
                              "r.physical_page,t.body quote FROM relations r "
                              "LEFT JOIN sources s ON s.id=r.evidence_id "
                              "LEFT JOIN licensed_source_text t ON t.id=r.evidence_id "
                              "WHERE r.source_id=? OR r.target_id=? ORDER BY r.id LIMIT ?",
                              (node_id, node_id, limit)).fetchall()
        return [dict(row) for row in rows]

    def _release_asset_url(self, name: str) -> str:
        tag = "tfc-rights-" + self.manifest["source_snapshot"] + "-ccby"
        response = requests.get(f"{REPOSITORY_API}/releases/tags/{tag}",
                                headers={"Accept": "application/vnd.github+json",
                                         "Authorization": "Bearer " + self.token}, timeout=(8, 30))
        response.raise_for_status()
        match = next((item for item in response.json().get("assets", []) if item["name"] == name), None)
        if not match:
            raise FileNotFoundError("PDF release asset unavailable")
        return match["url"]

    def pdf_bytes(self, paper_id: str) -> bytes:
        paper = self.papers[paper_id]
        if not paper["cloud_pdf"]:
            raise PermissionError("PDF remote distribution not cleared")
        batch = next(x for x in self.manifest["pdf_batches"] if paper_id in x["paper_ids"])
        name = batch["asset"]
        with self._pdf_lock:
            if self.local_pdf_dir is not None:
                path = self.local_pdf_dir / name
            else:
                path = self._pdf_cache.get(name)
                if path is None or not path.is_file():
                    url = self._release_asset_url(name)
                    path = fetch_asset(url, batch["sha256"],
                                       self.token, self.root.parent / "pdf-cache" / name)
                    self._pdf_cache[name] = path
                    while len(self._pdf_cache) > 2:
                        _, old = self._pdf_cache.popitem(last=False)
                        old.unlink(missing_ok=True)
                else:
                    self._pdf_cache.move_to_end(name)
            if digest(path) != batch["sha256"]:
                raise ValueError("PDF batch checksum mismatch")
            with zipfile.ZipFile(path) as archive:
                data = archive.read(f"pdf/{paper_id}.pdf")
        if hashlib.sha256(data).hexdigest() != paper["pdf_sha256"]:
            raise ValueError("PDF source SHA mismatch")
        return data
