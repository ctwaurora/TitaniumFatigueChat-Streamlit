"""Source version pinning for safe incremental graph refresh decisions."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .provenance import sha256_file


PINNED_SOURCES = (
    "data/system/active_formal_registry.jsonl",
    "data/paper_manifest.jsonl",
    "data/evidence/trusted_evidence.csv",
    "data/evidence/condition_evidence_records.jsonl",
    "data/rag/manifest.json",
)


def source_fingerprints(source_root: Path) -> dict[str, str]:
    return {relative: sha256_file(source_root / relative) for relative in PINNED_SOURCES}


def refresh_needed(source_root: Path, manifest: dict) -> bool:
    pinned = manifest.get("source_fingerprints")
    return not pinned or pinned != source_fingerprints(source_root)


def paper_source_fingerprints(source_root: Path, paper_ids: set[str]) -> dict[str, str]:
    """Fingerprint structured inputs per paper, not the full PDF text.

    This permits append-only Formal updates while rejecting silent changes to
    any already indexed paper. A changed paper needs a separate audited repair.
    """
    def records(path: Path):
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)

    formal = {row["document_id"]: row for row in records(
        source_root / "data/system/active_formal_registry.jsonl")
        if row.get("document_id") in paper_ids}
    metadata = {row["paper_id"]: row for row in records(
        source_root / "data/paper_manifest.jsonl")
        if row.get("paper_id") in paper_ids}
    evidence: dict[str, list[dict]] = defaultdict(list)
    wanted_evidence = set()
    with (source_root / "data/evidence/trusted_evidence.csv").open(
            "r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("paper_id") in paper_ids:
                evidence[row["paper_id"]].append(row)
                wanted_evidence.add(row.get("evidence_id"))
    conditions: dict[str, list[dict]] = defaultdict(list)
    for row in records(source_root / "data/evidence/condition_evidence_records.jsonl"):
        if row.get("evidence_id") in wanted_evidence:
            conditions[row["evidence_id"]].append(row)
    result = {}
    for paper_id in sorted(paper_ids):
        if paper_id not in formal or paper_id not in metadata:
            raise RuntimeError(f"PAPER_SOURCE_MISSING:{paper_id}")
        meta = metadata[paper_id]
        pages = Path(str(meta.get("page_record_path") or ""))
        if not pages.is_file():
            raise RuntimeError(f"PAGE_RECORD_MISSING:{paper_id}")
        items = evidence[paper_id]
        payload = {
            "formal": formal[paper_id], "metadata": meta,
            "evidence": sorted(items, key=lambda row: str(row.get("evidence_id"))),
            "conditions": {key: conditions[key] for key in sorted(
                {row.get("evidence_id") for row in items if row.get("evidence_id")})},
            "page_record_sha256": sha256_file(pages),
        }
        result[paper_id] = hashlib.sha256(json.dumps(
            payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return result


def update_full_eligible_graph(source_root: Path, eligibility: dict,
                               current_dir: Path, destination: Path) -> dict:
    """Append newly eligible Formal papers to a new, rollback-safe graph version.

    Already indexed papers are not rebuilt. Any mutation to their structured
    scientific inputs fails closed and requires a separately reviewed repair.
    """
    import shutil
    import tempfile
    from collections import Counter
    from datetime import datetime, timezone

    from .builder import build_prototype, quality_gate, write_jsonl

    source_root, current_dir, destination = map(Path, (
        source_root, current_dir, destination))
    if destination.exists():
        raise FileExistsError(destination)
    manifest = json.loads((current_dir / "graph_manifest.json").read_text(encoding="utf-8"))
    quality_report = json.loads((current_dir / "graph_quality_report.json").read_text(
        encoding="utf-8"))
    if manifest.get("build_phase") != "full" or quality_report["quality"]["status"] != "PASS":
        raise RuntimeError("CURRENT_FULL_GRAPH_QUALITY_NOT_PASSED")
    indexed = {row["paper_id"] for row in _jsonl(current_dir / "paper_graph_map.jsonl")}
    pinned = manifest.get("paper_source_fingerprints") or {}
    if indexed != set(pinned) or pinned != paper_source_fingerprints(source_root, indexed):
        raise RuntimeError("EXISTING_GRAPH_PAPER_SOURCE_CHANGED")
    eligible_ids = {row["paper_id"] for row in eligibility["eligible_papers"]}
    if not indexed <= eligible_ids:
        raise RuntimeError("EXISTING_GRAPH_PAPER_LOST_ELIGIBILITY")
    added = eligible_ids - indexed
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="graph_incremental_", dir=destination.parent) as folder:
        temporary = Path(folder)
        if added:
            delta = temporary / "delta"
            delta_manifest = build_prototype(source_root, eligibility, delta,
                                             phase="incremental", selected_override=added)
            if delta_manifest["status"] != "INCREMENTAL_QUALITY_PASS":
                raise RuntimeError("INCREMENTAL_DELTA_QUALITY_FAILED")
        else:
            delta = None
        target = temporary / "graph"
        target.mkdir()
        old_nodes = {row["node_id"]: row for row in _jsonl(current_dir / "nodes.jsonl")}
        new_nodes = list(_jsonl(delta / "nodes.jsonl")) if delta else []
        for node in new_nodes:
            node_id = node["node_id"]
            if node_id in old_nodes:
                prior = old_nodes[node_id]
                if prior["entity_type"] != node["entity_type"]:
                    raise RuntimeError(f"ENTITY_TYPE_CONFLICT:{node_id}")
                prior["original_mentions"] = sorted(set(
                    prior.get("original_mentions") or []) |
                    set(node.get("original_mentions") or []))
            else:
                old_nodes[node_id] = node
        def combined(filename: str) -> list[dict]:
            rows = list(_jsonl(current_dir / filename))
            if delta:
                rows.extend(_jsonl(delta / filename))
            return rows
        edges = combined("edges.jsonl")
        claims = combined("claims.jsonl")
        bundles = combined("condition_bundles.jsonl")
        paper_map = combined("paper_graph_map.jsonl")
        staging = combined("staging_evidence.jsonl")
        unresolved = combined("unresolved_entities.jsonl")
        conflicts = combined("conflicts.jsonl")
        selected = indexed | added
        quality = quality_gate(old_nodes, edges, claims, bundles, selected, "full")
        if quality["status"] != "PASS":
            raise RuntimeError(f"INCREMENTAL_MERGE_QUALITY_FAILED:{quality['error_counts']}")
        write_jsonl(target / "nodes.jsonl", list(old_nodes.values()))
        write_jsonl(target / "edges.jsonl", edges)
        write_jsonl(target / "claims.jsonl", claims)
        write_jsonl(target / "condition_bundles.jsonl", bundles)
        write_jsonl(target / "paper_graph_map.jsonl", paper_map)
        write_jsonl(target / "staging_evidence.jsonl", staging)
        write_jsonl(target / "unresolved_entities.jsonl", unresolved)
        write_jsonl(target / "conflicts.jsonl", conflicts)
        write_jsonl(target / "evidence_edges.jsonl", [edge for edge in edges
                    if edge["source_id"].startswith("EVIDENCE:")])
        write_jsonl(target / "condition_edges.jsonl", [edge for edge in edges
                    if edge["source_id"].startswith("CB_") or
                    edge["relation_type"] == "CONDITIONED_ON"])
        write_jsonl(target / "staging_formal_papers.jsonl", [
            {"paper_id": row["paper_id"], "status": "STAGING_NOT_ACTIVE",
             "graphable_evidence": row.get("graphable_evidence", 0),
             "issues": row.get("issues", {})}
            for row in eligibility["all_formal_papers"] if row["paper_id"] not in selected])
        for filename in ("ontology.json", "entity_aliases.json"):
            shutil.copy2(current_dir / filename, target / filename)
        basis = Counter(bundle.get("material_attribution_basis") for bundle in bundles)
        formal_count = int(eligibility["formal_count"])
        fingerprints = {**pinned, **paper_source_fingerprints(source_root, added)}
        next_manifest = {**manifest,
            "graph_version": "full-eligible-incremental-0.1", "build_phase": "full",
            "source_corpus_version": f"Active-{formal_count}",
            "source_fingerprints": source_fingerprints(source_root),
            "paper_source_fingerprints": fingerprints,
            "build_timestamp": datetime.now(timezone.utc).isoformat(),
            "formal_document_count": formal_count,
            "graph_paper_count": len(selected), "node_count": len(old_nodes),
            "edge_count": len(edges), "claim_count": len(claims),
            "condition_bundle_count": len(bundles),
            "evidence_edge_count": len(claims),
            "condition_edge_count": sum(edge["source_id"].startswith("CB_") or
                                        edge["relation_type"] == "CONDITIONED_ON"
                                        for edge in edges),
            "conflict_count": len(conflicts), "unresolved_entity_count": len(unresolved),
            "orphan_count": 0,
            "paper_card_available_count": sum(row.get("card_available") is True
                                              for row in paper_map),
            "material_attribution_basis_counts": dict(basis),
            "staging_formal_paper_count": formal_count - len(selected),
            "incremental_added_paper_ids": sorted(added),
            "incremental_parent_version": manifest.get("graph_version"),
            "production_activation": "NOT_AUTHORIZED_BY_PROTOTYPE_GATE",
            "status": "FULL_ELIGIBLE_QUALITY_PASS"}
        (target / "graph_manifest.json").write_text(json.dumps(
            next_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (target / "graph_quality_report.json").write_text(json.dumps({
            "quality": quality,
            "diagnostics": {"paper_count": len(selected), "claim_count": len(claims),
                            "counter_evidence_count": sum(node.get("evidence_role") ==
                                "DIRECT_COUNTER" for node in old_nodes.values()),
                            "invalid_active_provenance_count": 0,
                            "nonformal_active_edge_count": 0,
                            "condition_mismatch_count": 0,
                            "orphan_node_count": 0},
            "incremental_added_papers": len(added)}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        target.rename(destination)
    return next_manifest


def _jsonl(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)
