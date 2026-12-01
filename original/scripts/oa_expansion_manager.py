"""Checkpointed, topic-balanced OA expansion and coverage reporting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.finalize_formal_library import apply_plan, build_plan
from src.auto_oa_pipeline import run_auto_oa_discovery
from src.research_topics import TOPIC_PATTERNS, document_topics


TASK_DIR = ROOT / "data" / "tasks" / "oa_expansion"
OUTPUTS = ROOT / "outputs"
QUERY_PLAN = (
    ("MICROSTRUCTURE", "Ti-6Al-4V fatigue microstructure alpha lath martensite open access"),
    ("RESIDUAL_STRESS", "titanium alloy fatigue residual stress crack growth open access"),
    ("HEAT_TREATMENT", "Ti-6Al-4V fatigue heat treatment annealing open access"),
    ("HIP", "additive Ti-6Al-4V fatigue HIP hot isostatic pressing open access"),
    ("SURFACE_CONDITION", "Ti-6Al-4V fatigue surface machining polishing shot peening open access"),
    ("BUILD_ORIENTATION", "additive Ti-6Al-4V fatigue build orientation texture anisotropy open access"),
    ("PROCESS_PARAMETER", "laser powder bed fusion Ti-6Al-4V process parameter fatigue open access"),
    ("CRACK_INITIATION", "Ti-6Al-4V fatigue crack initiation short crack open access"),
    ("CRACK_PROPAGATION", "Ti-6Al-4V fatigue crack growth da dN Delta K open access"),
    ("HCF_VHCF", "Ti-6Al-4V HCF VHCF LCF fatigue open access"),
    ("FORMULA_MODEL", "titanium alloy fatigue model Paris Basquin equation open access"),
    ("ENVIRONMENT", "Ti-6Al-4V fatigue crack growth temperature environment open access"),
    ("DEFECT", "Ti-6Al-4V fatigue lack of fusion defect pore open access"),
    ("SHORT_CRACK", "wrought Ti-6Al-4V microstructurally short fatigue crack open access"),
    ("CRACK_PROPAGATION", "Ti-6Al-4V fatigue crack closure threshold Delta Keff open access"),
    ("MICROSTRUCTURE", "near alpha titanium alloy fatigue alpha colony lath open access"),
    ("RESIDUAL_STRESS", "Ti-6Al-4V shot peening residual stress relaxation fatigue open access"),
    ("SURFACE_CONDITION", "additive Ti-6Al-4V fatigue machined polished as-built surface open access"),
    ("HEAT_TREATMENT", "Ti-6Al-4V stress relief annealing microstructure fatigue crack growth open access"),
    ("HCF_VHCF", "titanium alloy ultrasonic very high cycle fatigue crack initiation open access"),
    ("FORMULA_MODEL", "Ti-6Al-4V fatigue life Basquin Coffin Manson model open access"),
    ("CRACK_INITIATION", "Ti-6Al-4V dwell fatigue crack initiation microtexture open access"),
    ("ENVIRONMENT", "Ti-6Al-4V corrosion fatigue crack propagation open access"),
    ("BUILD_ORIENTATION", "electron beam melted Ti-6Al-4V orientation fatigue anisotropy open access"),
    ("PROCESS_PARAMETER", "directed energy deposition titanium alloy process fatigue open access"),
    ("MICROSTRUCTURE", "Ti-6242 fatigue microstructure crack initiation open access"),
    ("CRACK_PROPAGATION", "Ti-17 titanium alloy fatigue crack growth open access"),
    ("SURFACE_CONDITION", "TC4 titanium fatigue laser shock peening surface open access"),
    ("RESIDUAL_STRESS", "additive titanium fatigue residual stress XRD open access"),
    ("HEAT_TREATMENT", "selective laser melting TC4 heat treatment fatigue open access"),
    ("CRACK_INITIATION", "titanium alloy facet fatigue crack nucleation EBSD open access"),
    ("FATIGUE_LOADING", "Ti-6Al-4V fatigue stress ratio frequency effect open access"),
    ("ENVIRONMENT", "titanium alloy fatigue high temperature environment open access"),
    ("FORMULA_MODEL", "titanium fatigue crack growth Paris NASGRO model open access"),
    ("HCF_VHCF", "Ti-6Al-4V low cycle fatigue strain life open access"),
    ("HIP", "hot isostatic pressed electron beam Ti-6Al-4V fatigue open access"),
    ("PROCESS_PARAMETER", "additive manufactured titanium fatigue energy density open access"),
    ("BUILD_ORIENTATION", "wire arc additive Ti-6Al-4V orientation fatigue open access"),
    ("MICROSTRUCTURE", "beta titanium alloy microstructure high cycle fatigue open access"),
    ("CRACK_PROPAGATION", "titanium alloy small crack long crack comparison open access"),
    # The first forty queries are retained for checkpoint compatibility. These
    # narrower variants prevent later cycles from repeatedly receiving the
    # same top-ranked records from OA metadata providers.
    ("SHORT_CRACK", "Ti-6Al-4V microstructurally small crack growth alpha colony"),
    ("RESIDUAL_STRESS", "Ti-6Al-4V residual stress relaxation cyclic loading fatigue"),
    ("ENVIRONMENT", "Ti-6Al-4V dwell fatigue oxygen hydrogen environment crack growth"),
    ("FORMULA_MODEL", "titanium alloy fatigue Walker Forman NASGRO crack growth model"),
    ("MICROSTRUCTURE", "Ti-6Al-4V bimodal lamellar equiaxed microstructure fatigue crack growth"),
    ("SURFACE_CONDITION", "Ti-6Al-4V laser shock peening ultrasonic impact fatigue residual stress"),
    ("HCF_VHCF", "Ti-6Al-4V gigacycle fatigue internal crack initiation fish eye"),
    ("BUILD_ORIENTATION", "laser powder bed fusion titanium fatigue vertical horizontal diagonal specimens"),
    ("CRACK_INITIATION", "Ti-6Al-4V fatigue facet initiation microtexture region EBSD"),
    ("FATIGUE_LOADING", "Ti-6Al-4V fatigue frequency stress ratio mean stress effect"),
    ("CRACK_PROPAGATION", "Ti-6Al-4V near threshold fatigue crack growth closure Delta K effective"),
    ("HEAT_TREATMENT", "additive Ti-6Al-4V stress relief annealing fatigue crack propagation"),
    ("MICROSTRUCTURE", "Ti-6Al-4V alpha lath width colony size fatigue life"),
    ("RESIDUAL_STRESS", "additive Ti-6Al-4V XRD residual stress fatigue performance"),
    ("SURFACE_CONDITION", "Ti-6Al-4V shot peening roughness residual stress fatigue competition"),
    ("FORMULA_MODEL", "Ti-6Al-4V strain life Coffin Manson Basquin cyclic fatigue parameters"),
    ("ENVIRONMENT", "Ti-6Al-4V corrosion fatigue crack growth saline hydrogen"),
    ("CRACK_INITIATION", "Ti-6Al-4V short fatigue crack initiation slip band grain boundary"),
    ("HCF_VHCF", "additively manufactured Ti-6Al-4V very high cycle ultrasonic fatigue"),
    ("PROCESS_PARAMETER", "laser powder bed fusion Ti-6Al-4V scan strategy fatigue anisotropy"),
    ("CRACK_PROPAGATION", "TC4 fatigue crack growth rate stress ratio crack closure"),
    ("MICROSTRUCTURE", "TC4 alpha beta phase morphology high cycle fatigue"),
    ("HEAT_TREATMENT", "TC4 solution aging annealing fatigue crack growth"),
    ("SURFACE_CONDITION", "TC4 machining milling surface integrity fatigue life"),
    ("RESIDUAL_STRESS", "TC4 compressive residual stress relaxation high cycle fatigue"),
    ("FORMULA_MODEL", "TC4 probabilistic fatigue life Weibull scatter model"),
    ("CRACK_INITIATION", "Ti-6242 fatigue crack initiation dwell facet microtexture"),
    ("CRACK_PROPAGATION", "Ti-6242 fatigue crack propagation temperature dwell"),
    ("ENVIRONMENT", "near alpha titanium alloy high temperature fatigue crack growth oxidation"),
    ("MICROSTRUCTURE", "Ti-17 titanium alloy fatigue alpha morphology crack initiation"),
    ("FATIGUE_LOADING", "titanium alloy multiaxial fatigue Ti-6Al-4V mean stress"),
    ("FORMULA_MODEL", "titanium alloy multiaxial fatigue critical plane model"),
    ("SHORT_CRACK", "titanium alloy physically short fatigue crack threshold Kitagawa"),
    ("CRACK_PROPAGATION", "Ti-6Al-4V Kitagawa Takahashi fatigue crack threshold"),
    ("SURFACE_CONDITION", "additive titanium surface finishing electropolishing fatigue"),
    ("HIP", "laser powder bed fusion Ti-6Al-4V HIP fatigue crack initiation microstructure"),
    ("BUILD_ORIENTATION", "electron beam melted Ti-6Al-4V fatigue texture build direction"),
    ("PROCESS_PARAMETER", "wire arc additive Ti-6Al-4V fatigue heat input interpass temperature"),
    ("HCF_VHCF", "Ti-6Al-4V low cycle high cycle fatigue transition strain life"),
    ("ENVIRONMENT", "titanium alloy fretting fatigue Ti-6Al-4V environment surface"),
    ("MICROSTRUCTURE", "Ti-6Al-4V transformed beta microstructure fatigue crack resistance"),
    ("MICROSTRUCTURE", "Ti-6Al-4V primary alpha fraction fatigue life crack initiation"),
    ("MICROSTRUCTURE", "Ti-6Al-4V basketweave Widmanstatten microstructure fatigue"),
    ("MICROSTRUCTURE", "Ti-6Al-4V martensite decomposition fatigue annealing"),
    ("MICROSTRUCTURE", "Ti-5553 beta titanium fatigue microstructure crack growth"),
    ("MICROSTRUCTURE", "Ti-6Al-2Sn-4Zr-2Mo fatigue microstructure crack initiation"),
    ("MICROSTRUCTURE", "Ti-6Al-4V microtexture fatigue facet formation"),
    ("MICROSTRUCTURE", "additive titanium columnar prior beta grain fatigue anisotropy"),
    ("RESIDUAL_STRESS", "Ti-6Al-4V residual stress redistribution fatigue crack propagation"),
    ("RESIDUAL_STRESS", "laser shock peened Ti-6Al-4V residual stress fatigue crack growth"),
    ("RESIDUAL_STRESS", "shot peened Ti-6Al-4V residual stress stability cyclic loading"),
    ("RESIDUAL_STRESS", "machining induced residual stress Ti-6Al-4V fatigue"),
    ("RESIDUAL_STRESS", "wire arc additive titanium residual stress fatigue performance"),
    ("RESIDUAL_STRESS", "laser powder bed fusion titanium stress relief residual stress fatigue"),
    ("HEAT_TREATMENT", "Ti-6Al-4V duplex annealing fatigue life crack growth"),
    ("HEAT_TREATMENT", "Ti-6Al-4V beta annealed fatigue crack propagation"),
    ("HEAT_TREATMENT", "additive Ti-6Al-4V solution treatment aging fatigue"),
    ("HIP", "electron beam melted Ti-6Al-4V hot isostatic pressing fatigue"),
    ("HIP", "selective laser melted Ti-6Al-4V HIP surface fatigue"),
    ("HIP", "Ti-6Al-4V HIP microstructure coarsening fatigue crack growth"),
    ("SURFACE_CONDITION", "Ti-6Al-4V surface roughness notch fatigue sensitivity"),
    ("SURFACE_CONDITION", "additive Ti-6Al-4V chemical polishing fatigue life"),
    ("SURFACE_CONDITION", "additive Ti-6Al-4V abrasive blasting fatigue performance"),
    ("SURFACE_CONDITION", "Ti-6Al-4V deep rolling surface integrity fatigue"),
    ("SURFACE_CONDITION", "Ti-6Al-4V ultrasonic surface rolling fatigue residual stress"),
    ("SURFACE_CONDITION", "Ti-6Al-4V milling parameters surface integrity high cycle fatigue"),
    ("SURFACE_CONDITION", "Ti-6Al-4V electropolished surface fatigue crack initiation"),
    ("BUILD_ORIENTATION", "SLM Ti-6Al-4V fatigue anisotropy build direction microstructure"),
    ("BUILD_ORIENTATION", "EBM Ti-6Al-4V vertical horizontal fatigue crack growth"),
    ("BUILD_ORIENTATION", "DED Ti-6Al-4V build orientation fatigue behavior"),
    ("PROCESS_PARAMETER", "L-PBF Ti-6Al-4V laser power scan speed fatigue life"),
    ("PROCESS_PARAMETER", "SLM Ti-6Al-4V volumetric energy density fatigue performance"),
    ("PROCESS_PARAMETER", "electron beam melting Ti-6Al-4V process parameters fatigue"),
    ("PROCESS_PARAMETER", "direct energy deposition Ti-6Al-4V fatigue crack growth"),
    ("CRACK_INITIATION", "Ti-6Al-4V crystallographic facet fatigue crack initiation"),
    ("CRACK_INITIATION", "Ti-6Al-4V slip localization fatigue crack nucleation"),
    ("CRACK_INITIATION", "Ti-6Al-4V subsurface fatigue crack initiation high cycle"),
    ("CRACK_INITIATION", "additive Ti-6Al-4V fatigue crack initiation surface roughness"),
    ("CRACK_INITIATION", "titanium alloy dwell fatigue facet nucleation microtexture"),
    ("SHORT_CRACK", "Ti-6Al-4V microstructurally short crack retardation grain boundary"),
    ("SHORT_CRACK", "Ti-6Al-4V small crack growth closure threshold"),
    ("SHORT_CRACK", "Ti-6Al-4V short crack growth load ratio"),
    ("SHORT_CRACK", "Ti-6Al-4V short crack long crack fatigue threshold comparison"),
    ("SHORT_CRACK", "titanium alloy small fatigue crack growth microstructure"),
    ("CRACK_PROPAGATION", "Ti-6Al-4V fatigue crack growth Paris law parameters"),
    ("CRACK_PROPAGATION", "Ti-6Al-4V fatigue crack growth Forman equation stress ratio"),
    ("CRACK_PROPAGATION", "Ti-6Al-4V fatigue crack threshold Delta K stress ratio"),
    ("CRACK_PROPAGATION", "Ti-6Al-4V crack closure effective stress intensity range"),
    ("CRACK_PROPAGATION", "additive Ti-6Al-4V fatigue crack propagation microstructure"),
    ("CRACK_PROPAGATION", "Ti-17 fatigue crack propagation stress ratio"),
    ("CRACK_PROPAGATION", "Ti-6246 fatigue crack growth microstructure"),
    ("CRACK_PROPAGATION", "beta titanium alloy near threshold fatigue crack growth"),
    ("CRACK_PROPAGATION", "titanium alloy mixed mode fatigue crack propagation"),
    ("CRACK_PROPAGATION", "Ti-6Al-4V overload retardation fatigue crack growth"),
    ("HCF_VHCF", "Ti-6Al-4V ultrasonic fatigue gigacycle crack initiation"),
    ("HCF_VHCF", "additive Ti-6Al-4V high cycle fatigue S N curve"),
    ("HCF_VHCF", "Ti-6Al-4V very high cycle fatigue temperature"),
    ("HCF_VHCF", "Ti-6Al-4V low cycle fatigue cyclic deformation"),
    ("HCF_VHCF", "Ti-6Al-4V strain controlled low cycle fatigue"),
    ("HCF_VHCF", "titanium alloy fatigue life scatter high cycle"),
    ("FORMULA_MODEL", "Ti-6Al-4V Basquin fatigue strength exponent coefficient"),
    ("FORMULA_MODEL", "Ti-6Al-4V Coffin Manson fatigue ductility parameters"),
    ("FORMULA_MODEL", "Ti-6Al-4V Walker crack growth stress ratio model"),
    ("FORMULA_MODEL", "Ti-6Al-4V modified Paris law crack closure model"),
    ("FORMULA_MODEL", "titanium alloy probabilistic S N fatigue model"),
    ("FORMULA_MODEL", "additive Ti-6Al-4V defect tolerant fatigue model Kitagawa"),
    ("ENVIRONMENT", "Ti-6Al-4V high temperature fatigue crack propagation oxidation"),
    ("ENVIRONMENT", "Ti-6Al-4V salt water corrosion fatigue crack growth"),
    ("ENVIRONMENT", "Ti-6Al-4V fretting fatigue crack initiation"),
    ("ENVIRONMENT", "Ti-6Al-4V dwell fatigue cold creep crack growth"),
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def formal_ids(base_dir: Path = ROOT) -> set[str]:
    return {
        str(row.get("paper_id"))
        for row in _read_jsonl(base_dir / "data" / "paper_manifest.jsonl")
        if row.get("library_status") == "FORMAL"
        and row.get("rag_status") == "INDEXED_STAGE3_UNIFIED"
        and row.get("pdf_valid") is True
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _recoverable_formal_ids(base_dir: Path, paper_ids: set[str]) -> set[str]:
    manifest = {
        str(row.get("paper_id") or ""): row
        for row in _read_jsonl(base_dir / "data" / "paper_manifest.jsonl")
    }
    recoverable: set[str] = set()
    failures: list[str] = []
    for paper_id in sorted(paper_ids):
        row = manifest.get(paper_id) or {}
        pdf_path = Path(str(row.get("canonical_pdf_path") or ""))
        status_path = base_dir / "data" / "deep_read" / paper_id / "extraction_status.json"
        pages_path = base_dir / "data" / "deep_read" / paper_id / "page_records.jsonl"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
        page_count = len(_read_jsonl(pages_path))
        expected_sha = str(row.get("file_hash_sha256") or "").lower()
        valid = (
            row.get("library_status") == "FORMAL"
            and row.get("pdf_valid") is True
            and pdf_path.is_file()
            and bool(expected_sha)
            and _sha256(pdf_path) == expected_sha
            and status.get("status") == "COMPLETED"
            and status.get("deep_read_complete") is True
            and int(status.get("real_page_count") or 0) == page_count
            and page_count > 0
        )
        if valid:
            recoverable.add(paper_id)
        else:
            failures.append(paper_id)
    if failures:
        raise RuntimeError(
            "FORMAL_WHITELIST_SHRINK_BLOCKED_INVALID_PRIOR_ASSETS:"
            + ",".join(failures)
        )
    return recoverable


def refresh_formal_whitelist(base_dir: Path = ROOT) -> set[str]:
    """Protect every currently accepted formal RAG paper, including new intake."""
    whitelist_path = base_dir / "data" / "system" / "formal_rag_whitelist.json"
    previous_payload = (
        json.loads(whitelist_path.read_text(encoding="utf-8"))
        if whitelist_path.is_file()
        else {}
    )
    previous = {str(value) for value in previous_payload.get("paper_ids") or []}
    current = formal_ids(base_dir)
    missing_previous = previous - current
    if missing_previous:
        current |= _recoverable_formal_ids(base_dir, missing_previous)
    _atomic_json(
        whitelist_path,
        {
            "paper_ids": sorted(current),
            "paper_count": len(current),
            "source": "DYNAMIC_FORMAL_INDEXED_AND_STAGE3_UNIFIED",
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    return current


def record_counts(base_dir: Path = ROOT) -> dict[str, int]:
    rag = base_dir / "data" / "rag"
    return {
        "formal": len(formal_ids(base_dir)),
        "evidence": len(_read_jsonl(rag / "evidence_documents.jsonl")),
        "condition": len(_read_jsonl(rag / "condition_documents.jsonl")),
        "formula": len(_read_jsonl(rag / "formula_documents.jsonl")),
    }


def build_coverage(base_dir: Path = ROOT, *, phase: str) -> list[dict[str, Any]]:
    manifest = {
        str(row.get("paper_id")): row
        for row in _read_jsonl(base_dir / "data" / "paper_manifest.jsonl")
        if str(row.get("paper_id")) in formal_ids(base_dir)
    }
    paper_text: dict[str, list[str]] = defaultdict(list)
    for name in ("evidence_documents.jsonl", "formula_documents.jsonl"):
        for row in _read_jsonl(base_dir / "data" / "rag" / name):
            paper_id = str(row.get("paper_id") or "")
            if paper_id in manifest:
                paper_text[paper_id].append(str(row.get("text") or row.get("claim") or "")[:1200])
    coverage: Counter[str] = Counter()
    paper_topics: dict[str, list[str]] = {}
    for paper_id, paper in manifest.items():
        text = " ".join([str(paper.get("title") or ""), *paper_text.get(paper_id, [])])
        topics = document_topics(text)
        paper_topics[paper_id] = topics
        coverage.update(topics)
    rows = []
    total = len(manifest)
    for topic in TOPIC_PATTERNS:
        count = coverage[topic]
        rows.append({
            "topic": topic,
            "formal_paper_count": count,
            "formal_library_share": round(count / total, 4) if total else 0.0,
            "coverage_state": "LOW" if count < 10 else "MEDIUM" if count < 25 else "HIGH",
        })
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUTS / f"formal_library_coverage_{phase}_expansion.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    defect = coverage["DEFECT"]
    markdown = [
        f"# Formal library coverage {phase} expansion", "",
        f"- Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- Formal RAG papers: {total}",
        f"- Defect-topic share: {(defect / total if total else 0):.1%}", "",
        "| Topic | Papers | Share | State |", "|---|---:|---:|---|",
    ]
    markdown.extend(
        f"| {row['topic']} | {row['formal_paper_count']} | {row['formal_library_share']:.1%} | {row['coverage_state']} |"
        for row in rows
    )
    (OUTPUTS / f"formal_library_coverage_{phase}_expansion.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return rows


def _batch_report(batch: int, topic: str, result: dict[str, Any], before: dict[str, int], after: dict[str, int], cumulative: int) -> dict[str, Any]:
    details = result.get("results") or []
    duplicate = sum("DUPLICATE" in str(item.get("download_status") or item.get("failure_reason") or "") for item in details)
    invalid = sum("INVALID" in str(item.get("download_status") or item.get("failure_reason") or "") for item in details)
    irrelevant = max(0, int(result.get("search_candidate_count") or 0) - int(result.get("oa_candidate_count") or 0))
    return {
        "batch": batch,
        "topic": topic,
        "query": result.get("query"),
        "candidate_count": result.get("search_candidate_count", 0),
        "oa_candidate_count": result.get("oa_candidate_count", 0),
        "download_attempt_count": result.get("download_attempt_count", 0),
        "download_success_count": result.get("download_success_count", 0),
        "duplicate_count": duplicate,
        "irrelevant_count": irrelevant,
        "invalid_pdf_count": invalid,
        "deep_read_complete_count": sum(item.get("deep_read_status") == "DEEP_READ_COMPLETE" for item in details),
        "formal_gate_pass_count": int(result.get("completed_count") or 0),
        "new_evidence_count": after["evidence"] - before["evidence"],
        "new_condition_count": after["condition"] - before["condition"],
        "new_formula_count": after["formula"] - before["formula"],
        "deepseek_request_count": 0,
        "deepseek_token_count": 0,
        "cumulative_formal_additions": cumulative,
        "source_results": result.get("source_results") or [],
        "errors": result.get("errors") or [],
        "papers": details,
    }


def expand(target: int, batch_size: int, max_batches: int, base_dir: Path = ROOT) -> dict[str, Any]:
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = TASK_DIR / "checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8")) if checkpoint_path.exists() else {}
    if checkpoint.get("cleanup_policy_version") != "dynamic-formal-v2-protected-existing":
        checkpoint = {}
        # Remove any interrupted candidate while protecting the complete
        # current formal set. This also repairs runs made with a stale static
        # whitelist without touching accepted legacy papers.
        refresh_formal_whitelist(base_dir)
        apply_plan(base_dir, build_plan(base_dir))
    initial_ids = set(checkpoint.get("initial_formal_ids") or formal_ids(base_dir))
    reports = list(checkpoint.get("batch_reports") or [])
    attempted_dois = {
        str(paper.get("doi") or "")
        for report in reports
        for paper in (report.get("papers") or [])
        if paper.get("doi")
    }
    attempted_titles = {
        str(paper.get("title") or "")
        for report in reports
        for paper in (report.get("papers") or [])
        if paper.get("title")
    }
    batch = int(checkpoint.get("next_batch") or 1)
    while len(formal_ids(base_dir) - initial_ids) < target and batch <= max_batches:
        topic, query = QUERY_PLAN[(batch - 1) % len(QUERY_PLAN)]
        before = record_counts(base_dir)
        result = run_auto_oa_discovery(
            query,
            max_new=batch_size,
            base_dir=base_dir,
            excluded_dois=attempted_dois,
            excluded_titles=attempted_titles,
        )
        # The formal whitelist protects every accepted paper and recycles any
        # failed/non-formal PDF plus its active records before the checkpoint.
        refresh_formal_whitelist(base_dir)
        cleanup = apply_plan(base_dir, build_plan(base_dir))
        after = record_counts(base_dir)
        cumulative = len(formal_ids(base_dir) - initial_ids)
        report = _batch_report(batch, topic, result, before, after, cumulative)
        report["cleanup"] = cleanup
        reports.append(report)
        attempted_dois.update(str(paper.get("doi") or "") for paper in report["papers"] if paper.get("doi"))
        attempted_titles.update(str(paper.get("title") or "") for paper in report["papers"] if paper.get("title"))
        _atomic_json(TASK_DIR / f"batch_{batch:02d}.json", report)
        _atomic_json(checkpoint_path, {
            "status": "RUNNING" if cumulative < target else "COMPLETED",
            "target": target,
            "batch_size": batch_size,
            "initial_formal_ids": sorted(initial_ids),
            "next_batch": batch + 1,
            "batch_reports": reports,
            "cleanup_policy_version": "dynamic-formal-v2-protected-existing",
            "cumulative_formal_additions": cumulative,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        print(json.dumps({"batch": batch, "topic": topic, "added": report["formal_gate_pass_count"], "cumulative": cumulative}, ensure_ascii=False), flush=True)
        batch += 1
    final = {
        "status": "COMPLETED" if len(formal_ids(base_dir) - initial_ids) >= target else "MAX_BATCHES_REACHED",
        "target": target,
        "formal_additions": len(formal_ids(base_dir) - initial_ids),
        "batch_count": len(reports),
        "final_counts": record_counts(base_dir),
    }
    _atomic_json(TASK_DIR / "summary.json", final)
    return final


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    coverage = sub.add_parser("coverage")
    coverage.add_argument("--phase", choices=("before", "after"), required=True)
    expansion = sub.add_parser("expand")
    expansion.add_argument("--target", type=int, default=100)
    expansion.add_argument("--batch-size", type=int, default=10)
    expansion.add_argument("--max-batches", type=int, default=20)
    args = parser.parse_args()
    if args.command == "coverage":
        print(json.dumps(build_coverage(phase=args.phase), ensure_ascii=False))
    else:
        print(json.dumps(expand(args.target, min(10, max(1, args.batch_size)), args.max_batches), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
