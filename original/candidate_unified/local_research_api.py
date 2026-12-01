"""Loopback gateway for the full local corpus with separate owner and mentor scopes."""
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from functools import lru_cache
import hmac
import json
import os
from pathlib import Path
import re
from threading import BoundedSemaphore, Lock
import time
from urllib.parse import quote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
ACTIVE_SEARCHES = BoundedSemaphore(2)
REMOTE_ENTITY_KINDS = (
    "Paper", "Material", "ManufacturingProcess", "PostTreatment", "SurfaceState",
    "FatigueRegime", "Microstructure",
)


class RequestWindow:
    def __init__(self, limit: int = 30, seconds: int = 60):
        self.limit, self.seconds = limit, seconds
        self.lock = Lock()
        self.events = deque()

    def allow(self, now: float | None = None) -> tuple[bool, int]:
        now = time.monotonic() if now is None else now
        with self.lock:
            while self.events and now - self.events[0] >= self.seconds:
                self.events.popleft()
            if len(self.events) >= self.limit:
                return False, max(1, int(self.seconds - (now - self.events[0])) + 1)
            self.events.append(now)
            return True, 0


REQUEST_WINDOW = RequestWindow()


def authorized(header: str, token: str) -> bool:
    return bool(token) and len(token) >= 32 and hmac.compare_digest(header, "Bearer " + token)


def access_role(header: str, owner_token: str, mentor_token: str) -> str | None:
    if not owner_token or not mentor_token or hmac.compare_digest(owner_token, mentor_token):
        return None
    if authorized(header, owner_token):
        return "owner"
    if authorized(header, mentor_token):
        return "mentor"
    return None


def source_metadata(rows: list[dict]) -> list[dict]:
    from src.stage1_store import normalize_doi

    result = []
    for row in rows:
        doi = normalize_doi(row.get("doi") or "")
        result.append({
            "paper_id": row["paper_id"],
            "pdf_sha256": row["file_hash_sha256"],
            "physical_page": row["page_number"],
            "title": row["title"],
            "doi": doi,
            "source_url": "https://doi.org/" + quote(doi, safe="/") if doi else None,
            "source_status": row["source_status"],
            "quote_available": False,
        })
    return result


def search(question: str, *, base_dir: Path = ROOT, top_k: int = 8,
           role: str = "mentor") -> dict:
    from src.read_completed_context import retrieve_qa_sources

    found = retrieve_qa_sources(question, base_dir=base_dir, top_k=min(top_k, 8))
    results = source_metadata(found["results"])
    if role == "owner":
        for public, original in zip(results, found["results"]):
            public["source_id"] = original.get("doc_id")
            public["excerpt"] = str(original.get("context_excerpt") or
                                    original.get("original_text") or
                                    original.get("text") or "")[:1800]
            public["quote_available"] = bool(public["excerpt"])
    return {
        "production_papers": found["unified_paper_count"],
        "formal_papers": found["formal_paper_count"],
        "extension_papers": found["extended_paper_count"],
        "snapshot": found["snapshot"],
        "results": results,
        "content_scope": ("BOUNDED_SOURCE_EXCERPTS_OWNER_ONLY" if role == "owner"
                          else "METADATA_AND_SOURCE_LINK_ONLY"),
    }


def answer_question(question: str) -> dict:
    from candidate_unified.paired_qa import ask_deepseek
    from src.read_completed_context import retrieve_qa_sources

    found = retrieve_qa_sources(question, base_dir=ROOT, top_k=8)
    pages = [{"paper_id": row["paper_id"], "pdf_sha256": row["file_hash_sha256"],
              "pdf_page": row["page_number"], "partition": row["source_status"],
              "title": row["title"],
              "original_text": str(row.get("context_excerpt") or row.get("original_text") or
                                   row.get("text") or "")[:1800]}
             for row in found["results"]]
    result = ask_deepseek(question, pages)
    return {"answer": result["answer"], "model_called": result["model_called"],
            "sources": source_metadata(found["results"]),
            "production_papers": found["unified_paper_count"],
            "scientific_certification": False}


def pdf_page(paper_id: str, digest: str, page: int) -> bytes:
    from src.pdf_storage import verified_pdf_path
    from candidate_unified.disk_graph import get_adapter
    import fitz

    if not re.fullmatch(r"[A-Za-z0-9_-]{3,80}", paper_id):
        raise ValueError("INVALID_PAPER_ID")
    if not re.fullmatch(r"[a-f0-9]{64}", digest) or not 1 <= page <= 3000:
        raise ValueError("INVALID_PDF_VERSION_OR_PAGE")
    paper = get_adapter(ROOT).papers.get(paper_id)
    if not paper:
        raise ValueError("PAPER_NOT_PUBLISHED")
    version = next((row for row in paper["versions"] if row["sha256"] == digest), None)
    if version is None:
        raise ValueError("PDF_VERSION_NOT_REGISTERED")
    path = verified_pdf_path(version["path"], digest, ROOT)
    with fitz.open(path) as pdf:
        if page > len(pdf):
            raise ValueError("PHYSICAL_PAGE_OUT_OF_RANGE")
        image = pdf[page - 1].get_pixmap(matrix=fitz.Matrix(1.4, 1.4),
                                         alpha=False).tobytes("png")
    if len(image) > 8 * 1024 * 1024:
        raise ValueError("RENDERED_PAGE_TOO_LARGE")
    return image


@lru_cache(maxsize=1)
def graph_store():
    from candidate_unified.disk_graph import get_adapter

    store = get_adapter(ROOT)
    if len(store.papers) != 1136:
        raise ValueError("Graph snapshot mismatch")
    return store


def graph_nodes(query: str) -> dict:
    store = graph_store()
    kinds = REMOTE_ENTITY_KINDS
    rows = store.db.execute(
        "SELECT id,kind FROM node WHERE kind IN (" + ",".join("?" for _ in kinds) +
        ") AND (label LIKE ? OR id=?) ORDER BY CASE WHEN label=? THEN 0 ELSE 1 END,kind,id LIMIT 20",
        (*kinds, "%" + query.casefold() + "%", query, query.casefold()),
    ).fetchall()
    results = []
    for node_id, kind in rows:
        node = store.graph.nodes[node_id]
        results.append({"id": node_id, "kind": kind,
                        "label": str(node.get("canonical_name") or "")[:160],
                        "paper_id": node.get("paper_id")})
    return {"snapshot": store.version,
            "total_nodes": 444641,
            "total_relations": 497520,
            "results": results,
            "scientific_certification": False}


def graph_relations(node_id: str) -> dict:
    store = graph_store()
    if not isinstance(node_id, str) or len(node_id) > 160:
        raise ValueError("INVALID_NODE_ID")
    allowed = store.db.execute("SELECT kind FROM node WHERE id=?", (node_id,)).fetchone()
    if not allowed or allowed[0] not in REMOTE_ENTITY_KINDS:
        return {"snapshot": store.version, "results": [],
                "scientific_certification": False,
                "content_scope": "STRUCTURED_RELATIONS_AND_SOURCE_LINKS_ONLY"}
    rows = []
    for source_id, target_id, kind, evidence_id in store.db.execute(
        "SELECT a,b,rel,eid FROM edge WHERE a=? OR b=? LIMIT 40", (node_id, node_id)):
        source = store.sources[evidence_id] if evidence_id else None
        paper_id = source.get("paper_id") if source else None
        paper = store.papers.get(paper_id) if paper_id else None
        doi = paper.get("doi") if paper else None
        rows.append({"source_id": source_id, "target_id": target_id, "kind": kind,
                     "evidence_id": evidence_id, "paper_id": paper_id,
                     "pdf_sha256": source.get("file_hash_sha256") if source else None,
                     "physical_page": source.get("page_number") if source else None,
                     "source_url": "https://doi.org/" + quote(doi, safe="/") if doi else None,
                     "relation_status": "AUTOMATIC_EXTRACTION_UNVERIFIED"})
    return {"snapshot": store.version, "results": rows,
            "scientific_certification": False,
            "content_scope": "STRUCTURED_RELATIONS_AND_SOURCE_LINKS_ONLY"}


def condition_options() -> dict:
    store = graph_store()
    ratios = [row[0] for row in store.db.execute(
        "SELECT DISTINCT value FROM ratio ORDER BY value LIMIT 100")]
    temperatures = [row[0] for row in store.db.execute(
        "SELECT DISTINCT value FROM temp WHERE kind='test_temperature' ORDER BY value LIMIT 100")]
    return {"ratios": ratios, "test_temperatures": temperatures,
            "scope": "SOURCE_MENTIONS_NOT_VERIFIED_EXPERIMENT_GROUPS"}


def condition_mentions(ratio: str, temperature: str, material: str, role: str) -> dict:
    store = graph_store()
    if not ratio and not temperature:
        raise ValueError("CONDITION_REQUIRED")
    clauses = ["s.ok=1"]
    params = []
    if ratio:
        try:
            value = float(ratio)
        except ValueError as exc:
            raise ValueError("INVALID_RATIO") from exc
        if not -100 <= value <= 100:
            raise ValueError("INVALID_RATIO")
        clauses.append("s.id IN (SELECT id FROM ratio WHERE value=?)")
        params.append(format(value, "g"))
    if temperature:
        if temperature not in condition_options()["test_temperatures"]:
            raise ValueError("UNKNOWN_TEST_TEMPERATURE")
        clauses.append("s.id IN (SELECT id FROM temp WHERE kind='test_temperature' AND value=?)")
        params.append(temperature)
    if material:
        if len(material) > 100:
            raise ValueError("MATERIAL_TOO_LONG")
        clauses.append("EXISTS (SELECT 1 FROM edge e JOIN node n ON n.id IN (e.a,e.b) "
                       "WHERE e.eid=s.id AND n.kind='Material' AND n.label=?)")
        params.append(material.casefold())
    ids = [row[0] for row in store.db.execute(
        "SELECT s.id FROM source s WHERE " + " AND ".join(clauses) +
        " ORDER BY s.paper,s.page,s.id LIMIT 20", params)]
    results = []
    for evidence_id in ids:
        source = store.sources[evidence_id]
        paper = store.papers[source["paper_id"]]
        doi = paper.get("doi")
        item = {"source_id": evidence_id, "paper_id": source["paper_id"],
                "title": paper["title"], "pdf_sha256": source["file_hash_sha256"],
                "physical_page": source["page_number"],
                "source_url": "https://doi.org/" + quote(doi, safe="/") if doi else None,
                "ratio_mentions": store.ratios[evidence_id],
                "experiment_group_status": "UNVERIFIED_SOURCE_MENTION"}
        if role == "owner":
            item["excerpt"] = source["original_text"][:1800]
        results.append(item)
    return {"snapshot": store.version, "results": results,
            "scope": "SOURCE_MENTIONS_NOT_VERIFIED_EXPERIMENT_GROUPS"}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path)
        if path.path == "/health":
            self.respond(200, {"status": "READY", "scope": "TOKEN_GATED_LOCAL_BACKEND"})
            return
        self.respond(405, {"error": "POST_REQUIRED"})

    def do_POST(self):
        route = urlsplit(self.path).path
        if route not in {"/v1/search", "/v1/graph/nodes", "/v1/graph/relations",
                         "/v1/graph/condition-options", "/v1/graph/conditions",
                         "/v1/qa", "/v1/pdf/page"}:
            self.respond(404, {"error": "NOT_FOUND"})
            return
        role = access_role(self.headers.get("Authorization", ""),
                           self.server.owner_token, self.server.mentor_token)
        if role is None:
            self.respond(401, {"error": "UNAUTHORIZED"})
            return
        if route in {"/v1/qa", "/v1/pdf/page"} and role != "owner":
            self.respond(403, {"error": "OWNER_ACCESS_REQUIRED"})
            return
        allowed, retry_after = REQUEST_WINDOW.allow()
        if not allowed:
            self.respond(429, {"error": "RATE_LIMITED", "retry_after_seconds": retry_after})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 1 <= size <= 4096 or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            self.respond(400, {"error": "INVALID_REQUEST"})
            return
        try:
            request = json.loads(self.rfile.read(size))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.respond(400, {"error": "INVALID_JSON"})
            return
        if route in {"/v1/graph/condition-options", "/v1/graph/conditions"}:
            if not isinstance(request, dict):
                self.respond(400, {"error": "INVALID_REQUEST"})
                return
            values = {key: request.get(key, "") for key in ("ratio", "test_temperature", "material")}
            if any(not isinstance(value, str) or len(value) > 100 for value in values.values()):
                self.respond(400, {"error": "INVALID_CONDITION"})
                return
            if not ACTIVE_SEARCHES.acquire(blocking=False):
                self.respond(503, {"error": "SEARCH_BUSY"})
                return
            try:
                result = (condition_options() if route.endswith("options") else
                          condition_mentions(values["ratio"], values["test_temperature"],
                                             values["material"], role))
                self.respond(200, result)
            except ValueError:
                self.respond(400, {"error": "INVALID_CONDITION"})
            except Exception:
                self.respond(503, {"error": "LOCAL_GRAPH_UNAVAILABLE"})
            finally:
                ACTIVE_SEARCHES.release()
            return
        if route == "/v1/pdf/page":
            if not isinstance(request, dict):
                self.respond(400, {"error": "INVALID_REQUEST"})
                return
            try:
                page = int(request.get("page"))
            except (ValueError, TypeError):
                self.respond(400, {"error": "INVALID_PAGE"})
                return
            paper_id, digest = request.get("paper_id"), request.get("pdf_sha256")
            if not isinstance(paper_id, str) or not isinstance(digest, str):
                self.respond(400, {"error": "INVALID_PDF_IDENTITY"})
                return
            if not ACTIVE_SEARCHES.acquire(blocking=False):
                self.respond(503, {"error": "SEARCH_BUSY"})
                return
            try:
                self.respond_bytes(200, pdf_page(paper_id, digest, page), "image/png")
            except (ValueError, OSError, KeyError):
                self.respond(404, {"error": "PDF_PAGE_UNAVAILABLE"})
            finally:
                ACTIVE_SEARCHES.release()
            return
        field = "question" if route in {"/v1/search", "/v1/qa"} else "query" if route.endswith("nodes") else "node_id"
        value = request.get(field, "") if isinstance(request, dict) else ""
        value = value.strip() if isinstance(value, str) else ""
        if not value or len(value) > 500:
            self.respond(400, {"error": "QUERY_REQUIRED_OR_TOO_LONG"})
            return
        if not ACTIVE_SEARCHES.acquire(blocking=False):
            self.respond(503, {"error": "SEARCH_BUSY"})
            return
        try:
            result = (search(value, role=role) if route == "/v1/search" else
                      answer_question(value) if route == "/v1/qa" else
                      graph_nodes(value) if route.endswith("nodes") else graph_relations(value))
            self.respond(200, result)
        except Exception:
            self.respond(503, {"error": "LOCAL_SEARCH_UNAVAILABLE"})
        finally:
            ACTIVE_SEARCHES.release()

    def log_message(self, format, *args):
        pass

    def respond(self, status: int, payload: dict):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.respond_bytes(status, data, "application/json; charset=utf-8")

    def respond_bytes(self, status: int, data: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    owner = os.environ.get("TFC_REMOTE_OWNER_TOKEN", "")
    mentor = os.environ.get("TFC_REMOTE_MENTOR_TOKEN", "")
    if len(owner) < 32 or len(mentor) < 32 or hmac.compare_digest(owner, mentor):
        raise RuntimeError("Distinct 32-character owner and mentor tokens are required")
    from candidate_unified.full_rag_projection import enable
    from candidate_unified.network_config import configure_deepseek_route
    enable()
    configure_deepseek_route()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.owner_token, server.mentor_token = owner, mentor
    server.serve_forever()


if __name__ == "__main__":
    main()
