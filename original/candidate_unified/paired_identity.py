"""Keep source PDF versions explicit across published RAG and graph records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def approved_pdf_binding(paper: dict | None, source_sha: str, partition: str,
                         formal_by_id: dict[str, dict], page: int) -> dict | None:
    if not paper or paper.get("partition") != partition or not source_sha:
        return None
    if source_sha in paper.get("source_pdf_versions", ()):
        return {"canonical_sha": source_sha, "version_relation": "EXACT_BINARY"}
    if partition != "formal":
        return None
    registered = formal_by_id.get(paper["paper_id"])
    if (not registered or registered.get("title") != paper.get("title")
            or registered.get("doi") != paper.get("doi")
            or registered.get("verified_sha256") not in paper.get("source_pdf_versions", ())
            or registered.get("canonical_historical_sha") != source_sha
            or registered.get("version_status") != "VERIFIED_ALTERNATE_BINARY"
            or registered.get("version_relation") != "SAME_REPOSITORY_VERSION_DYNAMIC_BINARY_REGENERATION"
            or registered.get("provenance_complete") is not True
            or not 1 <= page <= int(registered.get("page_count") or 0)):
        return None
    return {"canonical_sha": registered["verified_sha256"],
            "version_relation": registered["version_relation"]}


def verify_public_pair(public_root: Path, mounted_root: Path) -> None:
    public = json.loads((Path(public_root) / "DEPLOY_VERSION.json").read_text(encoding="utf-8"))
    root = Path(mounted_root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "data/system/unified_literature_summary.json").read_text(encoding="utf-8"))
    graph = root / manifest["graph_directory"] / "graph_manifest.json"
    if (public["dataset_version"] != summary["current_production_snapshot"]
            or public["private_rag_version"] != manifest["graph_version"]
            or public["source_generation_sha256"] != manifest["source_generation"]
            or public["graph_manifest_sha256"] != hashlib.sha256(graph.read_bytes()).hexdigest()
            or public["paper_count"] != manifest["paper_count"]
            or public["rag_count"] != manifest["paper_count"]
            or summary["production_papers"] != manifest["paper_count"]):
        raise ValueError("PUBLIC_PRIVATE_SNAPSHOT_VERSION_MISMATCH")
