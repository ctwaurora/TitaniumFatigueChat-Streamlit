"""Bounded graph retrieval with condition-aware pruning and vector fallback.

The prototype is opt-in and does not alter the existing RAG path or UI.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Callable

from .condition import query_conditions
from .ontology import mentions


DEFAULT_WEIGHTS = {
    "graph_path": 0.22, "entity_match": 0.18, "condition_match": 0.23,
    "evidence_quality": 0.12, "provenance": 0.15, "paper_directness": 0.10,
    "path_length_penalty": 0.06,
}
DEFAULT_ABLATION = {
    "use_vector_retrieval": True, "use_graph": True,
    "use_condition_match": True, "use_counter_evidence": True,
    "use_provenance_weight": True, "use_gap_graph": True,
    "use_hybrid_ranking": True,
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def condition_match(query: dict, bundle: dict) -> tuple[float, list[str]]:
    """Never rank an explicit contradictory material/process as a close match."""
    if not query:
        return 0.5, []
    score = 0.0
    checked = 0
    conflicts = []
    for field, wanted in query.items():
        present = bundle.get(field)
        if present is None or present == "NOT_REPORTED":
            continue
        checked += 1
        if field in {"R_ratio", "temperature"}:
            try:
                left = float(re.search(r"[-+]?\d+(?:\.\d+)?", str(present)).group())
                tolerance = 0.03 if field == "R_ratio" else 25.0
                matched = abs(left - float(wanted)) <= tolerance
            except (AttributeError, ValueError):
                matched = False
        else:
            choices = wanted if isinstance(wanted, list) else [wanted]
            matched = any(str(present).casefold() == str(choice).casefold()
                          for choice in choices)
        if matched:
            score += 1.0 / len(choices) if field not in {"R_ratio", "temperature"} else 1.0
        else:
            conflicts.append(field)
    if "material" in conflicts:
        return 0.0, conflicts
    if "manufacturing_process" in conflicts:
        return 0.05, conflicts
    # Missing requested conditions are uncertainty, not an exact match.
    return (score / len(query) if checked else 0.25), conflicts


class GraphIndex:
    def __init__(self, directory: Path, weights: dict | None = None,
                 ablation: dict | None = None, consumption_policy: dict | None = None):
        self.consumption_policy = consumption_policy
        self.directory = Path(directory)
        manifest = json.loads((self.directory / "graph_manifest.json").read_text(encoding="utf-8"))
        quality = json.loads((self.directory / "graph_quality_report.json").read_text(encoding="utf-8"))
        if manifest.get("status") not in {
                "PROTOTYPE_QUALITY_PASS", "FULL_ELIGIBLE_QUALITY_PASS"
        } or quality["quality"]["status"] != "PASS":
            raise ValueError("GRAPH_QUALITY_GATE_NOT_PASSED")
        self.build_phase = manifest.get("build_phase", "prototype")
        self.nodes = {row["node_id"]: row for row in read_jsonl(self.directory / "nodes.jsonl")}
        self.edges = read_jsonl(self.directory / "edges.jsonl")
        self.claims = {row["claim_id"]: row for row in read_jsonl(self.directory / "claims.jsonl")}
        self.bundles = {row["condition_bundle_id"]: row for row in read_jsonl(
            self.directory / "condition_bundles.jsonl")}
        self.adjacency: dict[str, set[str]] = defaultdict(set)
        for edge in self.edges:
            self.adjacency[edge["source_id"]].add(edge["target_id"])
            self.adjacency[edge["target_id"]].add(edge["source_id"])
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.ablation = {**DEFAULT_ABLATION, **(ablation or {})}
        # In-memory consumption view only; original graph files stay intact.
        self.unverified_claims = {k:v for k,v in self.claims.items() if not self.claim_consumable(v)}
        self.claims = {k:v for k,v in self.claims.items() if k not in self.unverified_claims}

    def claim_consumable(self, claim):
        from src.evidence_consumption import annotate_consumption
        evidence=self.nodes.get('EVIDENCE:'+claim['created_from'],{})
        row=annotate_consumption({**evidence,'evidence_id':claim['created_from'],
            'claim_id':claim['claim_id']},self.consumption_policy)
        return not row.get('layered_document') or row.get('l3_eligible') is True

    def seeds(self, question: str, conditions: dict) -> set[str]:
        seeds = set()
        for field, kind in (("material", "Material"),
                            ("manufacturing_process", "ManufacturingProcess"),
                            ("fatigue_regime", "FatigueRegime"),
                            ("post_treatment", "PostTreatment"),
                            ("surface_state", "SurfaceState"),
                            ("environment", "Environment")):
            values = conditions.get(field)
            for value in (values if isinstance(values, list) else [values]):
                if value and f"{kind}:{value}" in self.nodes:
                    seeds.add(f"{kind}:{value}")
        for kind in ("FatigueOutcome", "Mechanism", "Defect", "Microstructure",
                     "Characterization"):
            for name, _ in mentions(kind, question):
                node_id = f"{kind}:{name}"
                if node_id in self.nodes:
                    seeds.add(node_id)
        for bundle_id, bundle in self.bundles.items():
            if conditions and condition_match(conditions, bundle)[0] >= 0.7:
                seeds.add(bundle_id)
        return seeds

    def expand(self, seeds: set[str], max_hops: int = 2) -> dict[str, int]:
        if not 0 <= max_hops <= 3:
            raise ValueError("Graph expansion must be at most 3 hops")
        distance = {seed: 0 for seed in seeds}
        queue = deque(seeds)
        while queue:
            current = queue.popleft()
            if distance[current] >= max_hops:
                continue
            for target in self.adjacency.get(current, ()):
                if target not in distance:
                    distance[target] = distance[current] + 1
                    queue.append(target)
        return distance

    def search(self, question: str, limit: int = 10, max_hops: int = 2) -> dict:
        conditions = query_conditions(question)
        seeds = self.seeds(question, conditions)
        distance = self.expand(seeds, max_hops)
        claim_nodes = {node_id for node_id in distance if node_id in self.claims}
        query_words = {word for word in re.findall(r"[a-zA-Z]{4,}", question.casefold())
                       if word not in {"what", "which", "with", "from", "under", "about"}}
        ranked = []
        for claim_id in claim_nodes:
            claim = self.claims[claim_id]
            bundle = self.bundles.get(claim["condition_bundle_id"])
            if not bundle:
                continue
            match, conflicts = condition_match(conditions, bundle)
            # An explicit query-condition contradiction is context, not
            # verified support for that queried condition. Keep uncertain
            # (unreported) fields, but never rank a known mismatch.
            if conflicts:
                continue
            evidence_id = claim["created_from"]
            evidence = self.nodes.get("EVIDENCE:" + evidence_id)
            if not evidence or evidence.get("provenance_status") != "PASS":
                continue
            from src.evidence_consumption import annotate_consumption
            checked = annotate_consumption({**evidence, 'evidence_id': evidence_id,
                'claim_text': claim['canonical_claim_text']}, self.consumption_policy)
            if checked.get('layered_document') and not checked.get('l3_eligible'):
                continue
            role = evidence["evidence_role"]
            if role == "DIRECT_COUNTER" and not self.ablation["use_counter_evidence"]:
                continue
            d = distance[claim_id]
            words = set(re.findall(r"[a-zA-Z]{4,}", claim["canonical_claim_text"].casefold()))
            lexical = len(query_words & words) / max(len(query_words), 1)
            score = (self.weights["graph_path"] * (1 / (1 + d))
                     + self.weights["entity_match"] * (1 if seeds else 0)
                     + (self.weights["condition_match"] * match
                        if self.ablation["use_condition_match"] else 0.0)
                     + self.weights["evidence_quality"] * (1 if role.startswith("DIRECT") else 0.55)
                     + (self.weights["provenance"]
                        if self.ablation["use_provenance_weight"] else 0.0)
                     + self.weights["paper_directness"] * (1 if role.startswith("DIRECT") else 0.4)
                     + 0.1 * lexical
                     - self.weights["path_length_penalty"] * max(d - 1, 0))
            ranked.append({"paper_id": evidence["paper_id"], "document_id": evidence["document_id"],
                           "evidence_id": evidence_id, "claim_id": claim_id,
                           "evidence_role": role, "claim_text": claim["canonical_claim_text"],
                           "page": evidence["page"], "section": evidence["section"],
                           "source_hash": evidence["source_hash"],
                           "original_text": evidence.get('source_text',''),
                           "condition_bundle_id": claim["condition_bundle_id"],
                           "condition_match": match, "condition_conflicts": conflicts,
                           "path_hops": d, "score": round(score, 6)})
        ranked.sort(key=lambda row: (-row["score"], row["evidence_id"]))
        results = ranked[:limit]
        counters = [row for row in ranked if row["evidence_role"] == "DIRECT_COUNTER"]
        if counters and not any(row["evidence_role"] == "DIRECT_COUNTER" for row in results):
            results = results[:max(limit - 1, 0)] + [counters[0]]
        return {"mode": "GRAPH_FULL_ELIGIBLE" if self.build_phase == "full" else "GRAPH_PROTOTYPE",
                "query_conditions": conditions,
                "seed_count": len(seeds), "candidate_count": len(ranked), "results": results}


def load_optional_graph(directory: Path | None,
                        source_root: Path | None = None) -> GraphIndex | None:
    """Fail closed to the existing vector path if graph files are not ready."""
    if directory is None:
        return None
    try:
        from src.evidence_consumption import load_consumption_policy
        graph = GraphIndex(directory, consumption_policy=load_consumption_policy(source_root) if source_root else None)
        if source_root is not None:
            from .incremental import refresh_needed
            manifest = json.loads((Path(directory) / "graph_manifest.json").read_text(encoding="utf-8"))
            if refresh_needed(source_root, manifest):
                return None
        return graph
    except (ValueError, KeyError, OSError, json.JSONDecodeError):
        return None


def hybrid_retrieve(question: str, vector_search: Callable[[str], list[dict]],
                    graph: GraphIndex | None, limit: int = 10, *, consumption_policy=None) -> dict:
    """Use the old vector path as the authoritative fallback on any graph fault."""
    ablation = getattr(graph, "ablation", DEFAULT_ABLATION)
    vector_results = vector_search(question) if ablation["use_vector_retrieval"] else []
    from src.evidence_consumption import annotate_consumption, fact_usable
    policy = consumption_policy if consumption_policy is not None else getattr(graph, 'consumption_policy', None)
    vector_results = [annotate_consumption(row, policy) for row in vector_results]
    unverified = [row for row in vector_results if not fact_usable(row)]
    vector_results = [row for row in vector_results if fact_usable(row)]
    if not ablation["use_graph"]:
        graph = None
    if graph is None:
        return {"mode": "VECTOR_ONLY_FALLBACK", "results": vector_results[:limit], "unverified_evidence": unverified}
    try:
        graph_result = graph.search(question, limit=limit)
        annotated = [annotate_consumption(row, policy) for row in graph_result['results']]
        unverified.extend(row for row in annotated if row.get('layered_document') and not row.get('l3_eligible'))
        graph_result['results'] = [row for row in annotated if not row.get('layered_document') or row.get('l3_eligible')]
    except Exception:
        return {"mode": "VECTOR_ONLY_FALLBACK", "results": vector_results[:limit], "unverified_evidence": unverified}
    if not ablation["use_hybrid_ranking"]:
        seen = set()
        rows = []
        for row in graph_result["results"] + vector_results:
            key = row.get("evidence_id") or row.get("doc_id") or row.get("paper_id")
            if key not in seen:
                rows.append(row)
                seen.add(key)
        return {"mode": "VECTOR_GRAPH_UNRANKED_ABLATION", "results": rows[:limit],
                "unverified_evidence": unverified,
                "graph_candidate_count": graph_result["candidate_count"]}
    # Reciprocal-rank fusion keeps both retrievers represented without assuming
    # that their raw score scales are calibrated to each other.
    fused: dict[str, dict] = {}
    for source, rows in (("graph", graph_result["results"]), ("vector", vector_results)):
        source_seen: set[str] = set()
        for rank, row in enumerate(rows, start=1):
            key = str(row.get("evidence_id") or row.get("doc_id") or
                      row.get("paper_id") or f"{source}:{rank}")
            if key in source_seen:
                continue
            source_seen.add(key)
            if key not in fused:
                fused[key] = {**row, "retrieval_sources": [], "hybrid_score": 0.0}
            fused[key]["retrieval_sources"].append(source)
            fused[key]["hybrid_score"] += 1.0 / (10 + rank)
            if source == "graph":
                fused[key].update({name: value for name, value in row.items()
                                   if name not in {"retrieval_sources", "hybrid_score"}})
    ranked = sorted(fused.values(), key=lambda row: (-row["hybrid_score"],
                                                    str(row.get("evidence_id") or row.get("doc_id") or "")))
    results = ranked[:limit]
    counters = [row for row in ranked if row.get("evidence_role") == "DIRECT_COUNTER"]
    if counters and not any(row.get("evidence_role") == "DIRECT_COUNTER" for row in results):
        results = results[:max(limit - 1, 0)] + [counters[0]]
    return {"mode": "VECTOR_GRAPH_CONDITION_PROVENANCE", "results": results,
            "unverified_evidence": unverified,
            "graph_candidate_count": graph_result["candidate_count"]}
