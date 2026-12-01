"""Generate the current TitaniumFatigueChat formal library audit (2026-08-06)."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.research_topics import document_topics


OUT_DIR = ROOT / "outputs" / "literature_expansion_20260806"

TOPIC_BUCKETS: dict[str, tuple[str, ...]] = {
    "material_manufacturing": (
        "ti-6al-4v", "ti6al4v", "tc4", "l-pbf", "laser powder bed fusion",
        "slm", "selective laser melting", "ebm", "electron beam melting",
        "ded", "lens", "waam", "wire arc", "wrought", "forged", "rolled",
        "additive manufacturing",
    ),
    "defect_surface": (
        "pore", "porosity", "lack of fusion", "keyhole", "defect",
        "surface roughness", "surface waviness", "machining", "polishing",
        "shot peening", "laser shock peening", "surface treatment",
        "electropolishing", "chemical polishing", "surface integrity",
    ),
    "microstructure": (
        "alpha prime", "alpha'", "martensite", "alpha lath", "alpha colony",
        "prior beta", "texture", "phase fraction", "grain boundary", "slip",
        "heat treatment", "annealing", "solution treatment", "aging", "hip",
        "hot isostatic pressing", "ebsd", "colony size", "lamellar",
        "bimodal", "equiaxed", "widmanstatten", "basketweave",
    ),
    "residual_stress": (
        "residual stress", "stress relaxation", "cyclic relaxation",
        "xrd", "neutron diffraction", "synchrotron", "hole drilling",
        "contour method", "stress redistribution", "residual stresses",
    ),
    "fatigue_performance": (
        "s-n", "sn curve", "hcf", "vhcf", "lcf", "fatigue limit",
        "run-out", "runout", "crack initiation", "short crack", "small crack",
        "long crack", "da/dn", "crack growth", "crack propagation",
        "threshold", "crack closure", "dwell fatigue", "multiaxial fatigue",
        "fatigue life", "fatigue strength",
    ),
    "loading_environment": (
        "stress ratio", "load ratio", "frequency", "load sequence",
        "overload", "underload", "variable amplitude", "multiaxial",
        "temperature", "vacuum", "corrosion", "air", "oxygen", "hydrogen",
        "saltwater", "dwell", "fretting",
    ),
    "characterization": (
        "sem", "fractography", "ebsd", "tem", "xct", "micro-ct",
        "xrd", "dic", "replica", "in-situ", "in situ", "synchrotron",
        "acoustic emission", "tomography",
    ),
    "mechanism_model": (
        "defect-controlled", "surface-controlled", "internal initiation",
        "microstructure-sensitive", "residual stress effect",
        "crack closure", "effective stress intensity", "delta k effective",
        "deltak", "k effective", "transition", "probabilistic", "weakest-link",
        "weakest link", "extreme value", "multiscale", "kitagawa",
        "el haddad", "paris", "walker", "forman", "nasgro", "murakami",
        "basquin", "coffin-manson", "swt", "goodman", "gerber",
    ),
}

P0_THEMES: dict[str, tuple[tuple[str, str], ...]] = {
    "residual_stress_short_crack": (
        ("residual_stress", r"\bresidual stress"),
        ("short_crack", r"\b(?:short|small|microstructurally short|physically short)(?: fatigue)? crack"),
    ),
    "microstructure_short_crack": (
        ("microstructure", r"\b(?:alpha lath|alpha colony|martensite|alpha prime|prior beta|texture|ebsd)"),
        ("short_crack", r"\b(?:short|small|microstructurally short|physically short)(?: fatigue)? crack"),
    ),
    "interaction": (
        ("residual_stress", r"\bresidual stress"),
        ("microstructure", r"\b(?:alpha lath|alpha colony|martensite|alpha prime|prior beta|texture|ebsd|grain boundary)"),
        ("short_crack", r"\b(?:short|small|microstructurally short|physically short)(?: fatigue)? crack"),
    ),
    "short_to_long_transition": (
        ("transition", r"\b(?:transition|Kitagawa|El Haddad|small-crack anomaly|closure establishment|threshold transition|Paris regime transition)"),
    ),
    "crack_closure_effective_k": (
        ("closure", r"\b(?:crack closure|Delta K effective|K effective|Kopen|K open|closure load)"),
    ),
    "residual_stress_relaxation": (
        ("relaxation", r"\b(?:stress relaxation|cyclic relaxation|redistribution|relaxation of residual)"),
    ),
    "null_effect_keyword_mentions": (
        ("null", r"\b(?:no significant|not significant|no effect|no change|did not|unaffected|remains unchanged|contrary|reverse|negative effect)"),
    ),
    "formula_keyword_mentions": (
        ("formula", r"\b(?:Paris|Walker|Forman|NASGRO|Murakami|Kitagawa|El Haddad|Basquin|Coffin-Manson|Smith-Watson-Topper|Goodman|Gerber)"),
    ),
}

PRIMARY_BUCKET_ORDER = (
    "residual_stress",
    "microstructure",
    "defect_surface",
    "short_crack_fatigue",
    "fatigue_performance",
    "loading_environment",
    "characterization",
    "mechanism_model",
    "material_manufacturing",
)

PRIMARY_BUCKET_TERMS: dict[str, tuple[str, ...]] = {
    "residual_stress": TOPIC_BUCKETS["residual_stress"],
    "microstructure": TOPIC_BUCKETS["microstructure"],
    "defect_surface": TOPIC_BUCKETS["defect_surface"],
    "short_crack_fatigue": (
        "short crack", "small crack", "microstructurally short",
        "physically short", "long crack", "crack closure", "delta k",
        "da/dn", "kitagawa", "el haddad",
    ),
    "fatigue_performance": TOPIC_BUCKETS["fatigue_performance"],
    "loading_environment": TOPIC_BUCKETS["loading_environment"],
    "characterization": TOPIC_BUCKETS["characterization"],
    "mechanism_model": TOPIC_BUCKETS["mechanism_model"],
    "material_manufacturing": TOPIC_BUCKETS["material_manufacturing"],
}

MISSING_FIELD_KEYS = (
    "alloy_grade",
    "manufacturing_process",
    "heat_treatment",
    "hip",
    "surface_treatment",
    "surface_roughness",
    "defect_type",
    "defect_size",
    "stress_ratio_R",
    "frequency",
    "fatigue_regime",
    "loading_mode",
    "temperature",
    "environment",
    "specimen_geometry",
    "da_dN",
    "delta_K",
    "crack_initiation_location",
    "fracture_mechanism",
    "ebsd",
    "sem",
    "cycle_count",
)

CONFERENCE_HINTS = (
    "procedia", "proeng", "procedia engineering", "procedia structural integrity",
    "conference", "proceedings", "msf", "materials science forum",
    "matpr", "journal of physics: conference",
)
PREPRINT_HINTS = ("arxiv", "ssrn", "research square", "preprint", "preprints.org")
REVIEW_HINTS = (
    "review", "overview", "state of the art", "advances in", "recent progress",
    "critical assessment", "perspective", "retrospective",
)


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _lower(text: Any) -> str:
    return " ".join(str(text or "").lower().split())


def _bucket_matches(text: str, bucket: str) -> bool:
    return any(token in text for token in TOPIC_BUCKETS[bucket])


def _theme_matches(text: str, theme: str) -> bool:
    for _, pattern in P0_THEMES[theme]:
        if not re.search(pattern, text, re.I):
            return False
    return True


def primary_bucket(lower_text: str) -> str:
    scores: dict[str, int] = {}
    for bucket, terms in PRIMARY_BUCKET_TERMS.items():
        scores[bucket] = sum(lower_text.count(token) for token in terms)
    best = max(PRIMARY_BUCKET_ORDER, key=lambda bucket: scores.get(bucket, 0))
    return best if scores.get(best, 0) else "unclassified"


def classify_document_type(row: dict[str, Any], title: str, source_url: str, doi: str) -> str:
    document_type = str(row.get("document_type") or "").upper()
    if "REVIEW" in document_type or "REVIEW" in title.upper():
        return "review"
    lower_title = _lower(title)
    if any(hint in lower_title for hint in REVIEW_HINTS):
        return "review"
    lower_url = _lower(source_url)
    if any(hint in lower_url for hint in PREPRINT_HINTS) or any(hint in _lower(doi) for hint in PREPRINT_HINTS):
        return "preprint"
    lower_doi = _lower(doi)
    if any(hint in lower_doi or hint in lower_url for hint in CONFERENCE_HINTS):
        return "conference"
    return "original_research"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("before", "after"), default="before")
    parser.add_argument("--base-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    base_dir = args.base_dir.resolve()
    out_dir = base_dir / "outputs" / "literature_expansion_20260806"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = _read_jsonl(base_dir / "data" / "paper_manifest.jsonl")
    whitelist = {
        str(value)
        for value in (_read_json(base_dir / "data" / "system" / "formal_rag_whitelist.json", {}).get("paper_ids") or [])
    }
    formal_rows = [
        row for row in manifest
        if str(row.get("paper_id") or "") in whitelist
        or (
            row.get("library_status") == "FORMAL"
            and row.get("rag_status") == "INDEXED_STAGE3_UNIFIED"
            and row.get("pdf_valid") is True
        )
    ]
    by_id = {str(row.get("paper_id") or ""): row for row in formal_rows}
    paper_ids = list(by_id)

    evidence = [row for row in _read_jsonl(base_dir / "data" / "rag" / "evidence_documents.jsonl")]
    conditions = _read_jsonl(base_dir / "data" / "evidence" / "condition_evidence_records.jsonl")
    formulas = _read_jsonl(base_dir / "data" / "rag" / "formula_documents.jsonl")
    trusted = []
    trusted_path = base_dir / "data" / "evidence" / "trusted_evidence.csv"
    if trusted_path.exists():
        with trusted_path.open("r", encoding="utf-8-sig", newline="") as handle:
            trusted = [dict(row) for row in csv.DictReader(handle)]

    evidence_by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    condition_by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    formula_by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    trusted_by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evidence:
        pid = str(row.get("paper_id") or "")
        if pid in by_id:
            evidence_by_paper[pid].append(row)
    for row in conditions:
        pid = str(row.get("canonical_paper_id") or row.get("paper_id") or "")
        if pid in by_id:
            condition_by_paper[pid].append(row)
    for row in formulas:
        pid = str(row.get("paper_id") or row.get("source_paper") or "")
        if pid in by_id:
            formula_by_paper[pid].append(row)
    for row in trusted:
        pid = str(row.get("paper_id") or row.get("canonical_paper_id") or "")
        if pid in by_id:
            trusted_by_paper[pid].append(row)

    rows: list[dict[str, Any]] = []
    for paper_id in sorted(by_id):
        row = by_id[paper_id]
        title = str(row.get("title") or "")
        doi = str(row.get("doi") or "")
        source_url = str(row.get("source_url") or row.get("source_path") or "")
        text_pool = " ".join([
            title,
            *[str(item.get("original_text") or item.get("text") or item.get("claim") or "")[:2000] for item in evidence_by_paper[paper_id]],
            *[str(item.get("original_text") or item.get("text") or item.get("claim") or "")[:500] for item in formula_by_paper[paper_id]],
        ])
        lower_text = _lower(text_pool)
        topics = list(document_topics(text_pool[:200000]))
        buckets = [bucket for bucket in TOPIC_BUCKETS if _bucket_matches(lower_text, bucket)]
        primary = primary_bucket(lower_text)
        themes = [theme for theme in P0_THEMES if _theme_matches(lower_text, theme)]

        ev = evidence_by_paper[paper_id]
        direct_ev = [item for item in ev if str(item.get("directness") or "").upper() == "DIRECT"]
        ev_missing_page = [
            item for item in ev
            if str(item.get("page_number") or "").strip() in {"", "0", "None", "null"}
        ]
        ce = condition_by_paper[paper_id]
        missing_fields: list[str] = []
        for field in MISSING_FIELD_KEYS:
            reported = any(
                str(item.get(field) or "").strip()
                not in {"", "NOT_REPORTED", "not reported", "None", "null", "[]", "{}"}
                for item in ce
            )
            if not reported:
                missing_fields.append(field)

        deep_root = base_dir / "data" / "deep_read" / paper_id
        status = _read_json(deep_root / "extraction_status.json", {})
        page_records = _read_jsonl(deep_root / "page_records.jsonl")
        real_pages = int(status.get("real_page_count") or row.get("real_page_count") or 0)
        page_coverage_ratio = float(status.get("page_coverage_ratio") or row.get("page_coverage_ratio") or 0.0)
        extraction_status = str(status.get("status") or row.get("extraction_status") or "UNKNOWN")
        incomplete_parse = (
            extraction_status != "COMPLETED"
            or not bool(status.get("deep_read_complete"))
            or real_pages < 1
            or len(page_records) != real_pages
            or page_coverage_ratio < 1.0
        )

        duplicate_status = str(row.get("duplicate_status") or "UNKNOWN")
        linked_versions = list(row.get("linked_versions") or [])
        rows.append({
            "paper_id": paper_id,
            "title": title,
            "authors": str(row.get("authors") or ""),
            "year": str(row.get("year") or row.get("publication_date") or ""),
            "doi": doi,
            "source": str(row.get("metadata_source") or row.get("source_type") or ""),
            "document_type": classify_document_type(row, title, source_url, doi),
            "domain_scope": str(row.get("domain_scope") or ""),
            "library_status": str(row.get("library_status") or ""),
            "rag_status": str(row.get("rag_status") or ""),
            "pdf_valid": bool(row.get("pdf_valid")),
            "real_page_count": real_pages,
            "page_record_count": len(page_records),
            "page_coverage_ratio": round(page_coverage_ratio, 4),
            "extraction_status": extraction_status,
            "incomplete_parse": incomplete_parse,
            "evidence_count": len(ev),
            "direct_evidence_count": len(direct_ev),
            "condition_evidence_count": len(ce),
            "formula_candidate_count": len(formula_by_paper[paper_id]),
            "trusted_evidence_count": len(trusted_by_paper[paper_id]),
            "evidence_missing_page_count": len(ev_missing_page),
            "missing_condition_fields": ";".join(missing_fields),
            "missing_condition_count": len(missing_fields),
            "topics": ";".join(topics),
            "topic_buckets": ";".join(buckets),
            "primary_topic_bucket": primary,
            "p0_themes": ";".join(themes),
            "duplicate_status": duplicate_status,
            "linked_versions": ";".join(linked_versions),
            "duplicate_of": str(row.get("duplicate_of") or ""),
        })

    counts = {
        "formal_paper_count": len(rows),
        "document_types": dict(Counter(row["document_type"] for row in rows)),
        "incomplete_parse_count": sum(row["incomplete_parse"] for row in rows),
        "papers_with_evidence_missing_page": sum(row["evidence_missing_page_count"] > 0 for row in rows),
        "papers_with_condition_gaps": sum(row["missing_condition_count"] > 0 for row in rows),
        "duplicate_or_version_count": sum(
            row["duplicate_status"] != "UNIQUE" or bool(row["linked_versions"]) or bool(row["duplicate_of"])
            for row in rows
        ),
    }

    topic_stats: dict[str, dict[str, int]] = {}
    for bucket in TOPIC_BUCKETS:
        matching = [row for row in rows if bucket in (row["topic_buckets"] or "").split(";")]
        primary_matching = [row for row in rows if row["primary_topic_bucket"] == bucket]
        topic_stats[bucket] = {
            "paper_count": len(matching),
            "primary_paper_count": len(primary_matching),
            "evidence_count": sum(row["evidence_count"] for row in matching),
            "direct_evidence_count": sum(row["direct_evidence_count"] for row in matching),
            "condition_count": sum(row["condition_evidence_count"] for row in matching),
            "formula_count": sum(row["formula_candidate_count"] for row in matching),
        }

    theme_stats: dict[str, dict[str, int]] = {}
    for theme in P0_THEMES:
        matching = [row for row in rows if theme in (row["p0_themes"] or "").split(";")]
        theme_stats[theme] = {
            "paper_count": len(matching),
            "evidence_count": sum(row["evidence_count"] for row in matching),
            "direct_evidence_count": sum(row["direct_evidence_count"] for row in matching),
        }

    missing_field_stats: dict[str, dict[str, int]] = {}
    for field in MISSING_FIELD_KEYS:
        missing_field_stats[field] = {
            "papers_missing": sum(field in (row["missing_condition_fields"] or "").split(";") for row in rows),
            "papers_total": len(rows),
        }

    source_stats = dict(Counter(row["source"] for row in rows))
    year_counter = Counter(row["year"] for row in rows if row["year"])
    coverage = {
        "generated_at": _now(),
        "phase": args.phase,
        "summary": counts,
        "topic_buckets": topic_stats,
        "p0_themes": theme_stats,
        "missing_condition_fields": missing_field_stats,
        "source_distribution": source_stats,
        "year_distribution": dict(sorted(year_counter.items())),
        "over_represented_buckets": [
            bucket for bucket, stats in topic_stats.items()
            if len(rows) and stats["primary_paper_count"] / len(rows) > 0.25
        ],
        "under_represented_buckets": [
            bucket for bucket, stats in topic_stats.items()
            if len(rows) and stats["primary_paper_count"] / len(rows) < 0.05
        ],
        "primary_bucket_distribution": dict(
            sorted(Counter(row["primary_topic_bucket"] for row in rows).items())
        ),
    }

    audit_md_path = out_dir / f"current_library_audit{'_' + args.phase if args.phase == 'after' else ''}.md"
    csv_path = out_dir / f"current_library_audit{'_' + args.phase if args.phase == 'after' else ''}.csv"
    matrix_path = out_dir / f"current_coverage_matrix{'_' + args.phase if args.phase == 'after' else ''}.json"
    _write_csv(csv_path, rows)
    _write_json(matrix_path, coverage)
    _write_json(out_dir / f"current_coverage_matrix.json", coverage)
    _write_json(out_dir / f"current_library_audit.json", coverage)

    lines = [
        "# TitaniumFatigueChat 当前正式文献库审计",
        "",
        f"- 生成时间：{_now()}",
        f"- 审计阶段：{args.phase}",
        f"- 正式文献数：{len(rows)}",
        "",
        "## 文献构成",
        "",
        "| 类型 | 数量 |",
        "|---|---:|",
    ]
    lines.extend(f"| {name} | {count} |" for name, count in sorted(counts["document_types"].items()))
    lines += [
        "",
        "## 完整性与证据质量",
        "",
        f"- PDF/深读不完整：{counts['incomplete_parse_count']} 篇",
        f"- 存在无页码证据的文献：{counts['papers_with_evidence_missing_page']} 篇",
        f"- 存在实验条件缺口的文献：{counts['papers_with_condition_gaps']} 篇",
        f"- 重复或版本关系记录：{counts['duplicate_or_version_count']} 条",
        "",
        "## 主题桶覆盖",
        "",
        "| 主题桶 | 文献数 | 主主题数 | 证据数 | 直接证据 | 条件数 | 公式候选 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for bucket, stats in topic_stats.items():
        lines.append(
            f"| {bucket} | {stats['paper_count']} | {stats['primary_paper_count']} | "
            f"{stats['evidence_count']} | {stats['direct_evidence_count']} | "
            f"{stats['condition_count']} | {stats['formula_count']} |"
        )
    lines += [
        "",
        "主主题按每篇文献正文证据中术语命中数分配；"
        "主主题占比超过25%视为偏多，低于5%视为不足。",
    ]
    lines += [
        "",
        "## 旗舰问题证据主题",
        "",
        "| 主题 | 文献数 | 证据数 | 直接证据 |",
        "|---|---:|---:|---:|",
    ]
    for theme, stats in theme_stats.items():
        lines.append(
            f"| {theme} | {stats['paper_count']} | {stats['evidence_count']} | {stats['direct_evidence_count']} |"
        )
    lines += [
        "",
        "## 主要实验条件缺口（缺失该字段的文献数）",
        "",
        "| 字段 | 缺失文献数 | 总文献数 |",
        "|---|---:|---:|",
    ]
    for field, stats in missing_field_stats.items():
        lines.append(f"| {field} | {stats['papers_missing']} | {stats['papers_total']} |")
    lines += [
        "",
        "## 数据来源",
        "",
        "本审计直接读取 `paper_manifest.jsonl`、`formal_rag_whitelist.json`、"
        "RAG 五层文档、`trusted_evidence.csv`、`condition_evidence_records.jsonl` "
        "和 `deep_read/*/extraction_status.json`；未使用关键词数量代替证据级覆盖。",
    ]
    audit_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({**counts, "over": coverage["over_represented_buckets"], "under": coverage["under_represented_buckets"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
