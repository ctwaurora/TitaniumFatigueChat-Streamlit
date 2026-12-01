"""Finalize the immutable Verified Dataset contract for paper experiments."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.formal_pdf_protection import (
    validate_dataset_manifest_relation,
    validate_formal_pdf_locks,
)
from src.literature_formula_library import load_literature_formulas


MANIFEST_PATH = ROOT / "data/system/verified_dataset_v1_candidate_manifest.json"
OUT = ROOT / "outputs/paper_readiness_finalization"
DATASET_VERSION = "TitaniumFatigueChat-Verified-Dataset-v1.0-candidate"
TOPIC_PATTERNS = {
    "defect_size_and_surface_distance": (
        r"(?:defect|pore|porosity|lack[- ]of[- ]fusion|\blof\b|sqrt\s*\(?area\)?)",
        r"(?:surface|subsurface|near[- ]surface|internal|depth|distance)",
    ),
    "short_crack": (
        r"(?:short crack|microstructurally short|physically short|small crack|short-to-long)",
    ),
    "residual_stress": (r"(?:residual stress|stress relaxation|stress redistribution)",),
    "hip_and_surface_condition": (
        r"(?:\bhip\b|hot isostatic press)",
        r"(?:surface|as-built|machined|polished)",
    ),
    "counter_null_or_limitation": (
        r"(?:no significant|not significant|insignificant|null effect|limited benefit|"
        r"no effect|did not|does not|alone insufficient|rapidly relax)",
    ),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.is_file():
        return []
    return (
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _dataset_hash(rows: list[dict[str, Any]]) -> str:
    contract = [
        {
            "document_id": row["document_id"],
            "sha256": row["verified_sha256"],
            "evidence": row["evidence_record_count"],
            "conditions": row["condition_evidence_record_count"],
            "formulas": row["formula_record_count"],
            "confirmed_formulas": row["confirmed_formula_count"],
        }
        for row in sorted(rows, key=lambda item: item["document_id"])
    ]
    serialized = json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _topic_distribution(text_by_id: dict[str, list[str]]) -> dict[str, int]:
    output = {}
    for topic, patterns in TOPIC_PATTERNS.items():
        output[topic] = sum(
            all(re.search(pattern, " ".join(parts), re.IGNORECASE) for pattern in patterns)
            for parts in text_by_id.values()
        )
    return output


def main() -> int:
    relation = validate_dataset_manifest_relation(ROOT)
    locks = validate_formal_pdf_locks(ROOT, require_lock=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rows = [dict(row) for row in manifest.get("papers") or []]
    verified_ids = {str(row["document_id"]) for row in rows}

    evidence_counts: Counter[str] = Counter()
    text_by_id: dict[str, list[str]] = defaultdict(list)
    with (ROOT / "data/evidence/trusted_evidence.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        for evidence in csv.DictReader(handle):
            paper_id = str(evidence.get("paper_id") or evidence.get("canonical_paper_id") or "")
            if paper_id not in verified_ids:
                continue
            evidence_counts[paper_id] += 1
            text_by_id[paper_id].append(str(evidence.get("claim") or evidence.get("original_text") or ""))

    condition_counts: Counter[str] = Counter()
    for condition in _read_jsonl(ROOT / "data/evidence/condition_evidence_records.jsonl"):
        paper_id = str(condition.get("paper_id") or condition.get("canonical_paper_id") or "")
        if paper_id in verified_ids:
            condition_counts[paper_id] += 1

    formula_counts: Counter[str] = Counter()
    confirmed_formula_counts: Counter[str] = Counter()
    for formula in load_literature_formulas(ROOT):
        paper_id = str(formula.get("paper_id") or "")
        if paper_id not in verified_ids:
            continue
        formula_counts[paper_id] += 1
        if formula.get("validation_status") == "CONFIRMED":
            confirmed_formula_counts[paper_id] += 1

    for row in rows:
        paper_id = str(row["document_id"])
        row["evidence_record_count"] = evidence_counts[paper_id]
        row["condition_evidence_record_count"] = condition_counts[paper_id]
        row["formula_record_count"] = formula_counts[paper_id]
        row["confirmed_formula_count"] = confirmed_formula_counts[paper_id]
        text_by_id[paper_id].append(str(row.get("title") or ""))

    generated_at = _now()
    manifest.update({
        "dataset_version": DATASET_VERSION,
        "document_count": len(rows),
        "pdf_count": len(rows),
        "evidence_record_count": sum(evidence_counts.values()),
        "condition_evidence_record_count": sum(condition_counts.values()),
        "formula_record_count": sum(formula_counts.values()),
        "confirmed_formula_count": sum(confirmed_formula_counts.values()),
        "build_timestamp": generated_at,
        "topic_distribution": _topic_distribution(text_by_id),
        "dataset_contract_sha256": _dataset_hash(rows),
        "papers": rows,
    })
    _atomic_json(MANIFEST_PATH, manifest)

    OUT.mkdir(parents=True, exist_ok=True)
    topics = manifest["topic_distribution"]
    report = [
        "# Verified Dataset v1 candidate status",
        "",
        f"- Dataset version: `{DATASET_VERSION}`",
        f"- Dataset contract SHA256: `{manifest['dataset_contract_sha256']}`",
        f"- Historical corpus: {manifest['historical_rag_paper_count']}",
        f"- Verified documents / PDFs: {len(rows)} / {len(rows)}",
        f"- Metadata-only historical: {manifest['metadata_only_historical_count']}",
        f"- Evidence / ConditionEvidence: {manifest['evidence_record_count']} / {manifest['condition_evidence_record_count']}",
        f"- Formula records / CONFIRMED: {manifest['formula_record_count']} / {manifest['confirmed_formula_count']}",
        f"- Dataset-manifest relation: {relation['status']}",
        f"- Formal PDF lock validation: {locks['status']} ({locks['verified']} PDFs)",
        "- Historical RAG remains frozen and is not overwritten by this candidate.",
        "",
        "## Topic distribution (paper-level keyword coverage)",
        "",
        "| Topic | Verified papers |",
        "|---|---:|",
        *[f"| {topic} | {count} |" for topic, count in topics.items()],
        "",
        "These counts are deterministic coverage diagnostics, not claims of direct experimental support.",
    ]
    (OUT / "01_verified_dataset_status.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({
        "dataset_version": DATASET_VERSION,
        "document_count": len(rows),
        "evidence": manifest["evidence_record_count"],
        "conditions": manifest["condition_evidence_record_count"],
        "formulas": manifest["formula_record_count"],
        "confirmed_formulas": manifest["confirmed_formula_count"],
        "topics": topics,
        "relation": relation,
        "locks": locks,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
