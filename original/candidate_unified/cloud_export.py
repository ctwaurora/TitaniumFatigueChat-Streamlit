"""Stage a public, secret-free 1136-paper code release without private data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

from scripts import export_streamlit_deploy as legacy
from src.serving_generation import pin_request


ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "candidate_unified/verification/cloud_candidate_entry.py"
COMPONENT_FILES = (
    "scientific_graph_component/index.html",
    "scientific_graph_component/workbench.css",
    "scientific_graph_component/cytoscape.min.js",
    "scientific_graph_component/LICENSE.cytoscape",
    "scientific_graph_component/VENDOR.md",
    "session_pdf_component/index.html",
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_contract(root: Path = ROOT) -> dict:
    with pin_request(root) as pair:
        graph = _json(pair.graph / "graph_manifest.json")
        summary = _json(root / "data/system/unified_literature_summary.json")
        formal = _json(root / "data/rag/manifest.json")
        extension = _json(pair.extension / "data/rag/manifest.json")
        formal_ids, extension_ids = set(formal["paper_ids"]), set(extension["paper_ids"])
        ids = formal_ids | extension_ids
        if (len(formal_ids), len(extension_ids), len(ids)) != (407, 729, 1136):
            raise ValueError("PUBLISHED_MEMBERSHIP_MISMATCH")
        if ids != set(graph["source_snapshot"]["paper_ids"]):
            raise ValueError("PUBLISHED_GRAPH_MEMBERSHIP_MISMATCH")
        if (summary["graph_version"] != graph["graph_version"] or
                summary["production_papers"] != 1136 or summary["nodes"] != 444641 or
                summary["edges"] != 497520 or summary["complete_read_papers"] != 1113 or
                summary["legacy_full_page_read_papers"] != 23):
            raise ValueError("PUBLISHED_SUMMARY_MISMATCH")
        rows = []
        with (pair.graph / "unified_rows.jsonl").open(encoding="utf-8-sig") as stream:
            for line in stream:
                row = json.loads(line)
                if row["graph_paper"]:
                    rows.append({"document_id": row["paper_id"], "title": row["title"],
                                 "doi": row.get("doi") or "",
                                 "year": str(row.get("year") or "")})
        if len(rows) != 1136 or {row["document_id"] for row in rows} != ids:
            raise ValueError("PUBLISHED_CATALOG_MISMATCH")
        chunks = sum(formal["document_counts"].values()) + sum(extension["document_counts"].values())
        return {"dataset_version": summary["current_production_snapshot"],
                "private_rag_version": graph["graph_version"],
                "graph_manifest_sha256": _sha(pair.graph / "graph_manifest.json"),
                "source_generation_sha256": _sha(root / "data/system/serving_generation.json"),
                "paper_count": 1136, "formal_count": 407, "extension_count": 729,
                "rag_count": 1136, "chunk_count": chunks,
                "graph_nodes": 444641, "graph_edges": 497520,
                "modern_review_count": 1113, "legacy_full_page_count": 23,
                "documents": sorted(rows, key=lambda row: row["document_id"])}


def export_public_candidate(output: Path, root: Path = ROOT) -> dict:
    root, output = root.resolve(), output.resolve()
    if output.exists() or output == root or not output.is_relative_to(root):
        raise ValueError("Provide a new staging directory inside the project")
    contract = source_contract(root)
    output.mkdir(parents=True)
    legacy.copy_allowlist(root, output)
    legacy.write_empty_cloud_library(root, output)
    requirements = output / "requirements.txt"
    with requirements.open("a", encoding="utf-8") as stream:
        stream.write("filelock>=3.20,<4\n")
    (output / "README.md").unlink(missing_ok=True)
    for source in sorted((root / "candidate_unified").glob("*.py")):
        target = output / "candidate_unified" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for name in COMPONENT_FILES:
        source = root / "candidate_unified" / name
        target = output / "candidate_unified" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    shutil.copy2(root / "candidate_unified/verification/cloud_candidate_entry.py",
                 output / "streamlit_app.py")
    deployment = {"schema_version": "tfc-deployment-contract-1.0",
                  "product_version": "TitaniumFatigueChat",
                  "source_commit_policy": "CANDIDATE_BASE_PLUS_STAGING_CONTENT_HASH",
                  "expected_dataset_version": contract["dataset_version"],
                  "expected_private_rag_version": contract["private_rag_version"],
                  "expected_paper_count": 1136, "expected_rag_count": 1136,
                  "expected_chunk_count": contract["chunk_count"],
                  "mismatch_policy": "FAIL_CLOSED_WITH_VERSION_MISMATCH"}
    (output / "config/deployment_contract.json").write_text(
        json.dumps(deployment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "data/public_literature_metadata.json").write_text(
        json.dumps({"schema_version": "public-literature-metadata-1.0",
                    "dataset_version": contract["dataset_version"],
                    "document_count": 1136, "fields": ["document_id", "title", "doi", "year"],
                    "contains_full_text": False, "contains_evidence_excerpts": False,
                    "contains_vectors_or_indexes": False,
                    "documents": contract["documents"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "data/PRIVATE_RAG_REQUIRED.json").write_text(
        json.dumps({"schema_version": "private-rag-boundary-1.0",
                    "public_repository_contains_private_rag": False,
                    "runtime_sources": ["TFC_PRIVATE_RAG_BUNDLE_URL"],
                    "fail_closed_when_unavailable": True,
                    "private_bundle_api_url": None,
                    "private_bundle_sha256": None}, indent=2) + "\n", encoding="utf-8")
    (output / "data/active_dataset.json").write_text(
        json.dumps({key: value for key, value in contract.items() if key != "documents"},
                   indent=2) + "\n", encoding="utf-8")
    version = {"candidate_base_commit": "c84ed023a6336f7961c8822e202cb1f13ec82c4c",
               "dataset_version": contract["dataset_version"],
               "private_rag_version": contract["private_rag_version"],
               "paper_count": 1136, "rag_count": 1136,
               "chunk_count": contract["chunk_count"],
               "source_generation_sha256": contract["source_generation_sha256"],
               "graph_manifest_sha256": contract["graph_manifest_sha256"],
               "release_status": "STAGING_NOT_DEPLOYABLE",
               "deploy_manifest_hash": legacy._content_manifest_hash(output)}
    (output / "DEPLOY_VERSION.json").write_text(json.dumps(version, indent=2) + "\n", encoding="utf-8")
    violations = legacy.scan_deployment(output)
    if violations:
        raise ValueError(f"PUBLIC_EXPORT_UNSAFE: {violations[:3]}")
    legacy.write_manifest(output, legacy.deployment_files(output))
    return {"output": str(output), "paper_count": 1136,
            "graph_nodes": contract["graph_nodes"], "graph_edges": contract["graph_edges"],
            "source_generation_sha256": contract["source_generation_sha256"],
            "deployable": False,
            "remaining_gates": ["authorized_private_assets", "cloud_qa_and_pdf_runtime",
                                "rotated_secrets", "external_acceptance"]}
