"""User-triggered smart search with evidence-first degradation behavior."""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

from src.answer_quality import precise_refusal, validate_answer_quality
from src.claim_verification import apply_claim_guard
from src.api_keys import get_deepseek_settings
from src.deepseek_client import (
    DeepSeekClient,
    DeepSeekConfigurationError,
    DeepSeekRequestError,
)
from src.evidence_bundle import build_evidence_bundle
from src.query_frame import parse_query_frame
from src.query_understanding import understand_user_query
from src.outbound_evidence import (
    build_minimal_outbound_input,
    new_outbound_run_id,
    record_outbound_evidence,
)
from src.research_skills.common import is_noisy_evidence_excerpt
from src.research_skills.contracts import SkillInput
from src.research_skills.router import get_research_skill
from src.science_output_postprocessor import postprocess_science_output, science_text_quality_audit
from src.feature_flags import feature_enabled
from src.task_telemetry import SkillRunTelemetry
from src.unified_rag import answer_research_question
from src.variable_mapper import extract_variable_pair


ProgressCallback = Callable[[dict[str, Any]], None]
PORE_PATTERN = re.compile(r"孔隙|孔洞|气孔|pore|porosity", re.IGNORECASE)
OUT_OF_SCOPE_PATTERN = re.compile(
    r"锂离子|电池|正极|负极|电解液|光伏|芯片|天气|烹饪|股票|量子计算|"
    r"lithium[- ]?ion|battery|cathode|anode|electrolyte|photovoltaic|semiconductor",
    re.IGNORECASE,
)

_FORMULA_QUERY_FAMILIES = {
    "paris": "Paris",
    "walker": "Walker",
    "nasgro": "NASGRO",
    "forman": "Forman",
    "murakami": "Murakami",
    "basquin": "Basquin",
    "coffin": "Coffin-Manson",
    "goodman": "Goodman",
    "swt": "SWT",
    "el haddad": "El Haddad / Kitagawa-Takahashi",
    "kitagawa": "El Haddad / Kitagawa-Takahashi",
}

ENTITY_LABELS = {
    "pore_size": "孔隙尺寸（√area）",
    "fatigue_life": "疲劳寿命（Nf）",
    "fatigue_life_Nf": "疲劳寿命（Nf）",
    "fatigue_limit": "疲劳极限（σw）",
    "da_dn": "裂纹扩展速率（da/dN）",
    "delta_k": "应力强度因子范围（ΔK）",
    "surface_roughness": "表面粗糙度（Ra/Rz）",
    "pore_location": "孔隙距表面距离",
    "stress_amplitude": "应力幅（σa）",
    "stress_ratio": "应力比（R）",
    "heat_treatment": "热处理/HIP状态",
    "microstructure": "微观组织",
    "residual_stress": "残余应力",
    "porosity": "孔隙率",
    "paris_c_m": "Paris参数（C、m）",
    "build_orientation": "建造方向",
    "short_crack": "短裂纹",
    "long_crack": "长裂纹",
    "alpha_lath_width": "α片层宽度",
    "prior_beta_grain": "先前β晶粒",
    "crystallographic_texture": "织构",
    "near_surface_defect": "近表面缺陷",
    "environmental_medium": "环境介质",
    "loading_frequency": "加载频率",
    "fatigue_regime": "HCF/VHCF疲劳区间",
    "short_crack_growth_rate": "短裂纹扩展速率",
    "effective_delta_k": "有效应力强度因子范围（ΔKeff）",
    "crack_growth_rate_da_dn": "裂纹扩展速率（da/dN）",
    "delta_k_threshold": "裂纹扩展阈值（ΔKth）",
    "paris_parameters": "Paris参数（C、m）",
    "crack_initiation": "裂纹起裂",
    "crack_origin_location": "裂纹起源位置",
    "fatigue_performance": "疲劳性能",
}


def resolve_question_entities(question: str) -> dict[str, Any]:
    """Resolve concrete scientific entities before any answer template runs."""
    independent, dependent, classification = extract_variable_pair(question)
    frame = parse_query_frame(question).as_dict()
    lowered = str(question).lower()
    aliases = (
        (("建造方向", "build orientation", "build direction"), "build_orientation"),
        (("短裂纹", "小裂纹", "short crack", "small crack"), "short_crack"),
        (("长裂纹", "long crack", "long-crack"), "long_crack"),
        (("内部孔隙", "internal pore", "near-surface pore"), "pore_size"),
    )
    mentioned = [canonical for terms, canonical in aliases if any(term in lowered for term in terms)]
    if mentioned:
        if independent in {None, "fatigue_life", "da_dn"}:
            independent = mentioned[0]
        elif dependent is None and mentioned[0] != independent:
            dependent = mentioned[0]
    # Questions phrased as “whether X changes Y” should preserve causal order.
    if independent in {"fatigue_life", "fatigue_limit", "da_dn"} and dependent in {
        "heat_treatment", "surface_roughness", "residual_stress", "microstructure",
    }:
        independent, dependent = dependent, independent
    if not independent and re.search(r"paris|c/m|c和m|c、m|公式|方程", lowered):
        independent, dependent, classification = "delta_k", "da_dn", "equation_query"
    if dependent is None and independent in {"build_orientation", "short_crack", "long_crack"}:
        if independent == "short_crack" and (
            "长裂纹" in lowered or "long crack" in lowered
        ):
            dependent = "long_crack"
        else:
            dependent = "fatigue_life"
        classification = "quantitative_relation"
    # The legacy variable mapper intentionally recognizes a small core
    # vocabulary. Prefer the richer scientific query frame whenever it found
    # explicit causal variables and outcomes. This keeps downstream Skills
    # aligned with the user's actual topic instead of a nearby generic pair.
    frame_independent = frame.get("independent_variables") or []
    frame_dependent = frame.get("dependent_variables") or []
    if frame_independent:
        independent = frame_independent[0]
    if frame_dependent:
        dependent = frame_dependent[0]
    if independent and dependent:
        classification = "quantitative_relation"
    return {
        "independent": independent,
        "dependent": dependent,
        "independent_label": ENTITY_LABELS.get(independent, independent or ""),
        "dependent_label": ENTITY_LABELS.get(dependent, dependent or ""),
        "classification": classification,
        "specific": bool(independent and dependent),
    }


@functools.lru_cache(maxsize=4)
def _confirmed_formula_index(
    base_dir_text: str, dataset_version: str
) -> tuple[dict[str, Any], ...]:
    from src.data_cache import load_literature_formulas_cached
    from src.formula_validation import CONFIRMED, validate_formula_collection

    rows = load_literature_formulas_cached(base_dir_text, dataset_version)
    return tuple(
        row
        for row in validate_formula_collection(rows)
        if row.get("validation_status") == CONFIRMED
    )


def _confirmed_formulas_for_query(
    question: str,
    *,
    base_dir: Path,
    dataset_version: str,
) -> list[dict[str, Any]]:
    query = " ".join(str(question or "").casefold().split())
    requested = {
        family for marker, family in _FORMULA_QUERY_FAMILIES.items() if marker in query
    }
    if not requested and any(
        marker in query
        for marker in ("裂纹扩展", "短裂纹", "长裂纹", "da/dn", "crack growth")
    ):
        requested.add("Paris")
    if not requested:
        return []

    selected = [
        row
        for row in _confirmed_formula_index(
            str(Path(base_dir).resolve()), dataset_version
        )
        if str(row.get("formula_family") or "") in requested
    ]
    output = []
    for row in selected[:8]:
        conditions = row.get("applicable_conditions") or []
        output.append(
            {
                "doc_id": row.get("formula_id"),
                "formula_id": row.get("formula_id"),
                "paper_id": row.get("paper_id"),
                "title": row.get("paper_title") or "题名未报告",
                "page_number": row.get("page_number"),
                "section": row.get("section") or "",
                "index_type": "formula",
                "equation": row.get("formula_expression")
                or row.get("original_formula"),
                "original_text": row.get("context_before_after") or "",
                "parameters": row.get("confirmed_variables")
                or row.get("symbol_definitions")
                or [],
                "units": row.get("confirmed_units")
                or row.get("symbol_units")
                or [],
                "applicable_conditions": {
                    "source_scope": conditions if isinstance(conditions, list) else conditions
                },
                "equation_number": row.get("equation_number") or "",
                "review_status": "CONFIRMED",
                "raw_review_status": "CONFIRMED",
                "material_scope": row.get("material_scope") or "",
                "fatigue_stage": row.get("fatigue_stage") or "",
                "crack_stage": row.get("crack_stage") or "",
                "stress_ratio_scope": row.get("stress_ratio_scope") or "",
                "assumptions": row.get("confirmed_assumptions") or [],
                "confidence": row.get("extraction_confidence") or 1.0,
            }
        )
    return output


def validate_generated_answer(answer: str, question: str, module: str) -> dict[str, Any]:
    """Hard gate against vague placeholders leaking into user-facing output."""
    banned = ("目标因素", "问题中的目标因素", "某个因素", "疲劳响应")
    hits = [term for term in banned if term in answer]
    entities = resolve_question_entities(question)
    missing_entities = []
    if entities["specific"]:
        for label in (entities["independent_label"], entities["dependent_label"]):
            if label and label.split("（", 1)[0] not in answer and label not in answer:
                missing_entities.append(label)
    return {
        "passed": not hits and not missing_entities,
        "banned_terms": hits,
        "missing_entities": missing_entities,
        "module": module,
    }


def smart_search_dataset_version(base_dir: Path) -> str:
    from src.evidence_consumption import consumption_version
    from src.read_completed_rag import version
    graph_pointer=Path(base_dir)/'data/scientific_graph/literature/active.json'
    from src.read_completed_rag import sha
    graph_version=sha(graph_pointer) if graph_pointer.is_file() else 'disabled'
    return _base_smart_search_dataset_version(base_dir) + consumption_version(base_dir) + ':read-completed:' + version(base_dir)+':literature-graph:'+graph_version


def _base_smart_search_dataset_version(base_dir: Path) -> str:
    from src.cloud_evidence_bundle import (
        cloud_bundle_required,
        require_cloud_bundle,
    )

    if cloud_bundle_required(base_dir):
        bundle = require_cloud_bundle(base_dir)
        assert bundle is not None
        return bundle.dataset_version
    parts = []
    for relative in ("data/rag/manifest.json", "data/system/corpus_statistics.json"):
        path = Path(base_dir) / relative
        try:
            payload = path.read_bytes()
        except OSError:
            payload = b"missing"
        parts.append(hashlib.sha256(payload).hexdigest())
    return ":".join(parts)


def _explicitly_out_of_scope(question: str) -> bool:
    """Reject an explicitly different discipline before touching local RAG."""
    return bool(OUT_OF_SCOPE_PATTERN.search(str(question or "")))


@functools.lru_cache(maxsize=64)
def _cached_retrieval(
    base_dir_text: str,
    dataset_version: str,
    question: str,
    query_frame_hash: str,
    top_k: int,
) -> dict[str, Any]:
    del dataset_version, query_frame_hash
    return answer_research_question(
        question, top_k=top_k, base_dir=Path(base_dir_text)
    )


@functools.lru_cache(maxsize=64)
def _cached_first_stage_retrieval(
    base_dir_text: str,
    dataset_version: str,
    question: str,
    query_frame_hash: str,
    top_k: int,
) -> dict[str, Any]:
    del dataset_version, query_frame_hash
    return answer_research_question(
        question,
        top_k=top_k,
        base_dir=Path(base_dir_text),
        include_counter=False,
    )


def clear_smart_search_cache() -> None:
    _cached_retrieval.cache_clear()
    _cached_first_stage_retrieval.cache_clear()


def _compact_conditions(value: Any) -> str:
    conditions = value if isinstance(value, dict) else {}
    labels = {
        "alloy_grade": "材料", "material": "材料",
        "manufacturing_process": "制造工艺", "process": "制造工艺",
        "build_orientation": "建造方向", "stress_ratio_R": "应力比",
        "heat_treatment": "热处理", "hip": "HIP",
        "surface_treatment": "表面处理", "surface_state": "表面状态",
        "fatigue_regime": "疲劳区间", "temperature": "温度",
        "environment": "环境", "frequency": "频率",
    }
    reported = []
    for key, item in conditions.items():
        if key not in labels or item in (None, "", [], {}, "NOT_REPORTED"):
            continue
        if isinstance(item, (list, tuple, set)):
            text = "、".join(str(value) for value in item if value not in (None, "", "NOT_REPORTED"))
        else:
            text = str(item).strip().strip('"')
        if text and text != "NOT_REPORTED":
            reported.append(f"{labels[key]}：{text}")
    return "；".join(reported) if reported else "该证据未完整报告实验条件。"


def _human_metadata(value: Any, fallback: str = "未报告") -> str:
    """Hide internal recovery/status sentinels from user-facing evidence cards."""
    text = str(value or "").strip()
    normalized = text.upper()
    if not text or "NOT_REPORTED" in normalized or normalized in {"UNKNOWN", "NONE", "NULL"}:
        return fallback
    return text


def _evidence_markdown(
    result: dict[str, Any],
    *,
    per_group_limit: int = 10,
    original_text_limit: int | None = None,
) -> str:
    sufficiency = result["evidence_sufficiency"]
    lines = ["## 文献证据", ""]
    groups = (
        ("文献直接支持", result["supporting_evidence"]),
        ("真正反证", result["counter_evidence"]),
        ("条件依赖证据", result["condition_dependent_evidence"]),
        ("替代机制", result.get("alternative_mechanism_evidence") or []),
        ("支持性背景", result.get("supporting_context_evidence") or []),
    )
    for label, rows in groups:
        lines.extend(["", f"### {label}", ""])
        rows = [row for row in rows if not is_noisy_evidence_excerpt(row.get("original_text"))]
        if not rows:
            lines.append("本地证据不足。")
            continue
        for row in rows[:per_group_limit]:
            original_text = str(row.get("original_text") or "")
            if original_text_limit and len(original_text) > original_text_limit:
                original_text = original_text[:original_text_limit].rstrip() + "..."
            lines.extend([
                f"#### {_human_metadata(row.get('title'), '题名未报告')}",
                f"- 作者与年份：{_human_metadata(row.get('authors'))}，{_human_metadata(row.get('year'))}",
                f"- 证据作用：{label.replace('证据', '')}",
                f"- 原文摘录：{original_text}",
                f"- 页码：{_human_metadata(row.get('page_number'))}；章节：{_human_metadata(row.get('section'))}",
                f"- Evidence ID：{_human_metadata(row.get('doc_id') or row.get('evidence_id'))}",
                f"- 关键实验条件：{_compact_conditions(row.get('experimental_conditions'))}",
                "",
            ])
    return "\n".join(lines)


def _first_stage_markdown(
    result: dict[str, Any], understood: dict[str, Any]
) -> tuple[str, list[dict[str, Any]]]:
    """Render five compact paper rows while preserving each evidence role."""
    selected: list[tuple[str, dict[str, Any]]] = []
    seen_papers: set[str] = set()
    groups = (
        ("直接支持", result.get("supporting_evidence") or [], 2),
        ("真正反证", result.get("counter_evidence") or [], 1),
        ("条件依赖", result.get("condition_dependent_evidence") or [], 1),
        ("替代机制", result.get("alternative_mechanism_evidence") or [], 1),
    )
    for label, rows, limit in groups:
        added = 0
        for row in rows:
            paper_id = str(row.get("paper_id") or row.get("doc_id") or "")
            if not paper_id or paper_id in seen_papers:
                continue
            seen_papers.add(paper_id)
            selected.append((label, row))
            added += 1
            if added >= limit or len(selected) >= 5:
                break
    if len(selected) < 5:
        for label, rows, _ in groups:
            for row in rows:
                paper_id = str(row.get("paper_id") or row.get("doc_id") or "")
                if not paper_id or paper_id in seen_papers:
                    continue
                seen_papers.add(paper_id)
                selected.append((label, row))
                if len(selected) >= 5:
                    break
            if len(selected) >= 5:
                break

    lines = [
        "## 检索结果",
        "",
        f"- 识别主题：{understood.get('task_intent') or 'general_explanation'}",
        f"- 检索边界：Formal RAG（{int(result.get('formal_paper_count') or 0)} 篇）及独立已读来源分区（{int((result.get('read_completed_retrieval') or {}).get('extended_paper_count') or 0)} 篇；来源收录不代表科学认证",
        f"- 召回文献数：{len({str(r.get('paper_id')) if isinstance(r,dict) else str(r) for r in [*(result.get('retrieved_papers') or []),*(result.get('read_completed_sources') or [])]})}",
        "",
        "### 首批证据",
        "",
    ]
    preview_rows: list[dict[str, Any]] = []
    for label, row in selected:
        preview = str(row.get("original_text") or "").strip()
        if len(preview) > 240:
            preview = preview[:240].rstrip() + "..."
        preview_rows.append(
            {
                "role": label,
                "title": str(row.get("title") or "题名未报告"),
                "evidence_id": str(row.get("doc_id") or ""),
                "page_number": row.get("page_number"),
                "section": str(row.get("section") or "NOT_REPORTED"),
                "preview": preview,
            }
        )
        lines.extend(
            [
                f"- **[{label}] {row.get('title') or '题名未报告'}**",
                f"  - Evidence ID：{row.get('doc_id')}；页码：{row.get('page_number')}；章节：{row.get('section') or 'NOT_REPORTED'}",
                f"  - 原文：{preview}",
            ]
        )
    lines.extend(["", "完整综合正在生成；完整证据、反向证据与条件依赖证据将在下一阶段显示。"])
    extra=[r for r in result.get('read_completed_sources',[]) if r.get('source_status')=='READ_COMPLETED / NOT_FORMAL']
    if extra:
        lines.extend(['','### 已读原文来源（NOT_FORMAL，未独立L2认证）',''])
        for row in extra[:3]:
            lines.extend([f"- **{row['title']}** · READ_COMPLETED / NOT_FORMAL",
                f"  Source ID：{row['doc_id']}；PDF第{row['page_number']}页；用于来源分析，不能当作已认证事实。"])
    return "\n".join(lines), preview_rows


def _build_skill_input(
    question: str,
    parsed_entities: dict[str, Any],
    result: dict[str, Any],
    dataset_version: str,
    base_dir: Path | None = None,
) -> SkillInput:
    support = list(result.get("supporting_evidence") or [])
    counter = list(result.get("counter_evidence") or [])
    conditional = list(result.get("condition_dependent_evidence") or [])
    alternative = list(result.get("alternative_mechanism_evidence") or [])
    supporting_context = list(result.get("supporting_context_evidence") or [])
    retrieved = list(result.get("retrieved_evidence_pool") or support + counter + conditional + alternative + supporting_context)
    retrieved.extend(
        _confirmed_formulas_for_query(
            question,
            base_dir=base_dir or Path.cwd(),
            dataset_version=dataset_version,
        )
    )
    condition_evidence = [
        row for row in retrieved if row.get("experimental_conditions")
    ]
    query_frame = parse_query_frame(question, parsed_entities)
    bundle = build_evidence_bundle(
        question, support, counter, conditional,
        alternative=alternative,
        supporting_context=supporting_context,
        retrieved_pool=retrieved,
        query_frame=query_frame.as_dict(), dataset_version=dataset_version,
    )
    formula_records = list(bundle.formulas)
    bundle_payload = bundle.as_dict()
    bundle_payload["source_evidence_ids"] = sorted({
        str(row.get("doc_id") or row.get("evidence_id") or "").strip()
        for row in [*support, *counter, *conditional, *alternative, *supporting_context, *retrieved]
        if row.get("doc_id") or row.get("evidence_id")
    })
    return SkillInput(
        user_query=question,
        parsed_entities=parsed_entities,
        retrieved_evidence=retrieved,
        condition_evidence=condition_evidence,
        formula_records=formula_records,
        support_evidence=support,
        counter_evidence=counter,
        condition_dependent_evidence=conditional,
        dataset_version=dataset_version,
        evidence_bundle=bundle_payload,
        query_frame=query_frame.as_dict(),
        alternative_mechanism_evidence=alternative,
        supporting_context_evidence=supporting_context,
        read_completed_context=list(result.get('read_completed_sources') or []),
    )


def run_smart_search(
    question: str,
    *,
    base_dir: Path,
    use_llm: bool = True,
    top_k: int = 10,
    progress_callback: ProgressCallback | None = None,
    module: str = "research_analysis",
    selected_source_ids: list[str] | None = None,
    selected_graph_version: str | None = None,
    prior_paper_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    from src.cloud_evidence_bundle import (
        FAIL_CLOSED_MESSAGE,
        cloud_bundle_status,
    )

    started = time.perf_counter()
    telemetry = SkillRunTelemetry() if feature_enabled("TFC_SKILL_TELEMETRY", default=True) else None
    bundle_status = cloud_bundle_status(base_dir)
    if bundle_status["required"] and not bundle_status["ready"]:
        elapsed = round(time.perf_counter() - started, 4)
        return {
            "answer": FAIL_CLOSED_MESSAGE,
            "first_stage": {
                "retrieval_scope": "CLOUD_BUNDLE_FAIL_CLOSED",
                "retrieved_paper_count": 0,
                "evidence_count": 0,
                "elapsed_seconds": elapsed,
            },
            "research_result": {
                "supporting_evidence": [],
                "counter_evidence": [],
                "condition_dependent_evidence": [],
                "alternative_mechanism_evidence": [],
                "supporting_context_evidence": [],
                "retrieved_evidence_pool": [],
                "insufficient": True,
            },
            "query_understanding": {},
            "skill_output": {
                "skill_name": "cloud_bundle_fail_closed",
                "quality_gate": {"passed": False},
            },
            "diagnostics": {
                "total_elapsed_seconds": elapsed,
                "cloud_bundle_ready": False,
                "cloud_bundle_error": bundle_status.get("error"),
                "llm_executed": False,
                "fail_closed": True,
            },
        }
    # Ordinary literature QA is not gated on independent L2/L3 fact certification.
    # Dedicated research-gap/hypothesis/design skills and explicit graph selections
    # retain their existing qualification and experiment-attribution rules.
    if module == "research_analysis" and selected_source_ids is None and feature_enabled("TFC_LITERATURE_QA", default=True):
        from src.read_completed_context import answer_literature_question
        options = {'prior_paper_ids': prior_paper_ids} if prior_paper_ids else {}
        return answer_literature_question(question, base_dir=base_dir, use_llm=use_llm, top_k=top_k,
                                          progress_callback=progress_callback, **options)

    started_epoch_ms = time.time_ns() / 1_000_000
    if progress_callback:
        progress_callback({"stage": "UNDERSTANDING", "message": "正在识别查询意图与主题。"})
    understood = understand_user_query(question)
    effective = understood.get("corrected_query") or question
    scope_guard_applied = bool(not PORE_PATTERN.search(question) and PORE_PATTERN.search(effective))
    if scope_guard_applied:
        effective = question
    if _explicitly_out_of_scope(effective):
        answer = (
            "## 直接结论\n\n"
            "该问题超出当前正式文献库范围。TitaniumFatigueChat的本地证据只覆盖钛合金疲劳，"
            "不能使用钛合金疲劳证据强行回答其他学科问题，也不会虚构本地引文。\n\n"
            "## 结论边界\n\n"
            "当前回答仅确认范围不匹配；需要切换到对应领域的正式文献库后再进行检索和分析。\n\n"
            "## 文献证据\n\n当前钛合金疲劳文献库不提供该主题证据。"
        )
        elapsed = round(time.perf_counter() - started, 4)
        if progress_callback:
            progress_callback({"stage": "COMPLETE", "message": "问题超出当前正式文献库范围。", "total_elapsed_seconds": elapsed})
        return {
            "answer": answer,
            "first_stage": {"retrieval_scope": "OUT_OF_SCOPE", "retrieved_paper_count": 0, "evidence_count": 0, "elapsed_seconds": elapsed},
            "research_result": {"supporting_evidence": [], "counter_evidence": [], "condition_dependent_evidence": [], "retrieved_evidence_pool": []},
            "query_understanding": understood,
            "skill_output": {"skill_name": "scope_guard", "quality_gate": {"passed": True}},
            "diagnostics": {"total_elapsed_seconds": elapsed, "scope_guard_out_of_domain": True, "llm_executed": False, "specificity_gate": {"passed": True, "failures": []}},
        }
    normalization_complete_epoch_ms = time.time_ns() / 1_000_000
    dataset_version = smart_search_dataset_version(base_dir)
    if telemetry:
        telemetry.transition("RETRIEVING")
    retrieval_started = time.perf_counter()
    retrieval_started_epoch_ms = time.time_ns() / 1_000_000
    # All four skills require support, counter and condition-dependent evidence.
    # ``use_llm`` controls synthesis only and never weakens retrieval.
    retrieval_function = _cached_retrieval
    cache_before = retrieval_function.cache_info()
    query_frame_hash = parse_query_frame(effective, understood).cache_key(dataset_version)
    result = copy.deepcopy(
        retrieval_function(
            str(Path(base_dir).resolve()), dataset_version, effective, query_frame_hash, top_k
        )
    )
    if bundle_status["required"] and bundle_status["ready"]:
        from src.cloud_evidence_bundle import cloud_records, load_cloud_bundle

        cloud_bundle = load_cloud_bundle(base_dir)
        manifest = {
            str(row.get("paper_id") or ""): row
            for row in cloud_records(cloud_bundle.formal_literature)
        }
    else:
        try:
            from src.dataset_versioning import load_active_dataset_manifest

            verified_payload = load_active_dataset_manifest(Path(base_dir))
            verified_ids = {
                str(row.get("document_id") or row.get("paper_id") or "")
                for row in (
                    verified_payload.get("papers")
                    or verified_payload.get("documents")
                    or []
                )
                if row.get("document_id") or row.get("paper_id")
            }
            manifest = {
                row["paper_id"]: row
                for row in (
                    json.loads(line)
                    for line in (Path(base_dir) / "data" / "paper_manifest.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                    if line.strip()
                )
                if verified_ids is None or str(row.get("paper_id") or "") in verified_ids
            }
        except (OSError, json.JSONDecodeError, KeyError, RuntimeError):
            manifest = {}
    for key in (
        "supporting_evidence", "counter_evidence", "condition_dependent_evidence",
        "alternative_mechanism_evidence", "supporting_context_evidence", "retrieved_evidence_pool",
    ):
        for row in result.get(key) or []:
            paper = manifest.get(str(row.get("paper_id") or ""), {})
            row["authors"] = paper.get("authors") or ""
            row["year"] = paper.get("publication_date") or paper.get("year") or ""
            row["doi"] = paper.get("doi") or ""
    result["formal_paper_count"] = len(manifest)
    from src.read_completed_context import retrieve_literature_sources, markdown as source_markdown, split_analysis, validate_analysis, annotate_source_status
    from src.read_completed_rag import read as read_source_config, pointer as source_pointer
    if selected_source_ids is not None:
        from src.read_completed_context import selected_literature_sources
        source_search=selected_literature_sources(selected_source_ids,base_dir=base_dir,graph_version=selected_graph_version)
        # A user-selected source span cannot import unrelated Formal claims from
        # a fresh retrieval. Qualification still runs through safe_skill_input.
        chosen=set(selected_source_ids)
        for key in ('supporting_evidence','counter_evidence','condition_dependent_evidence',
                    'alternative_mechanism_evidence','supporting_context_evidence','retrieved_evidence_pool',
                    'limitation_evidence','review_background_evidence','selected_evidence_bundle'):
            result[key]=[r for r in result.get(key,[]) if (r.get('evidence_id') or r.get('doc_id')) in chosen]
        result['selected_source_ids']=list(selected_source_ids)
    else:
        source_search = (retrieve_literature_sources(effective, base_dir=base_dir, top_k=8,
            formal_rows=list(result.get('retrieved_evidence_pool') or result.get('supporting_evidence') or []))
            if read_source_config(source_pointer(base_dir)).get('enabled') else {'results':[],'extension_status':'DISABLED','errors':[]})
    result['read_completed_sources'] = source_search['results']
    result['read_completed_retrieval'] = {k:v for k,v in source_search.items() if k!='results'}
    cache_after = retrieval_function.cache_info()
    retrieval_elapsed = time.perf_counter() - retrieval_started
    retrieval_complete_epoch_ms = time.time_ns() / 1_000_000
    diagnostics = result.setdefault("retrieval_diagnostics", {})
    diagnostics["intent"] = understood.get("task_intent")
    diagnostics["corrected_query"] = effective
    diagnostics["llm_executed"] = False
    diagnostics["llm_error"] = ""
    diagnostics["generation_status"] = "OUTPUT_INVALID"
    diagnostics["completion_class"] = "EVIDENCE_GATE_REJECTED"
    diagnostics["model_error_category"] = ""
    diagnostics["dataset_version"] = dataset_version
    diagnostics["retrieval_elapsed_seconds"] = round(retrieval_elapsed, 4)
    diagnostics["retrieval_cache_hit"] = cache_after.hits > cache_before.hits
    diagnostics["scope_guard_prevented_unsolicited_porosity"] = scope_guard_applied
    phase_seconds = result.get("retrieval_phase_seconds") or {}
    if diagnostics["retrieval_cache_hit"]:
        bm25_epoch_ms = retrieval_complete_epoch_ms
        vector_epoch_ms = retrieval_complete_epoch_ms
        rerank_epoch_ms = retrieval_complete_epoch_ms
    else:
        bm25_epoch_ms = retrieval_started_epoch_ms + 1000 * float(
            phase_seconds.get("bm25_complete") or 0
        )
        vector_epoch_ms = retrieval_started_epoch_ms + 1000 * float(
            phase_seconds.get("vector_complete") or 0
        )
        rerank_epoch_ms = retrieval_started_epoch_ms + 1000 * float(
            phase_seconds.get("rerank_complete") or 0
        )
    diagnostics["stage_timestamps_epoch_ms"] = {
        "t2_normalization": round(normalization_complete_epoch_ms, 3),
        "t3_bm25": round(bm25_epoch_ms, 3),
        "t4_vector": round(vector_epoch_ms, 3),
        "t5_rerank": round(rerank_epoch_ms, 3),
        "t6_first_evidence_ready": round(retrieval_complete_epoch_ms, 3),
    }
    evidence_markdown = _evidence_markdown(result)
    first_stage_markdown, preview_rows = _first_stage_markdown(result, understood)
    first_stage = {
        "identified_topic": understood.get("task_intent") or "general_explanation",
        "retrieval_scope": "FORMAL_AND_READ_COMPLETED_SOURCES" if source_search['results'] else "CURRENT_FORMAL_RAG",
        "retrieved_paper_count": len({str(r.get('paper_id')) if isinstance(r,dict) else str(r) for r in [*(result.get('retrieved_papers') or []),*source_search['results']]}),
        "extended_paper_count": source_search.get('extended_paper_count',0),
        "unified_paper_count": len(manifest)+int(source_search.get('extended_paper_count',0)),
        "source_context_count": len(source_search['results']),
        "evidence_count": sum(
            len(result.get(key) or [])
            for key in (
                "supporting_evidence",
                "counter_evidence",
                "condition_dependent_evidence",
                "alternative_mechanism_evidence",
                "supporting_context_evidence",
            )
        ),
        "preview_paper_count": first_stage_markdown.count("- **["),
        "preview_evidence_count": len(preview_rows),
        "preview_rows": preview_rows,
        "formal_paper_count": len(manifest),
        "elapsed_seconds": round(retrieval_elapsed, 4),
        "cache_hit": diagnostics["retrieval_cache_hit"],
        "evidence_markdown": first_stage_markdown,
    }
    if progress_callback:
        progress_callback(
            {
                "stage": "EVIDENCE_READY",
                "message": "首批证据已完成召回与重排序，正在生成完整科研回答。",
                **first_stage,
            }
        )
    parsed_entities = resolve_question_entities(question)
    try:
        from src.data_cache import load_skill_router_cached

        skill = load_skill_router_cached().get_research_skill(module)
    except Exception:
        skill = get_research_skill(module)
    skill_input = _build_skill_input(
        question, parsed_entities, result, dataset_version, base_dir
    )
    # Sanitize the fact lane once before synthesis. Source-only context remains
    # separate and cannot populate supporting claims, formulas or Graph inputs.
    from src.evidence_consumption import safe_skill_input
    skill_input = safe_skill_input(skill_input)
    outbound_input, outbound_summary = build_minimal_outbound_input(skill_input)
    outbound_prompt = skill.build_prompt(outbound_input)
    outbound_run_id = new_outbound_run_id()
    diagnostics["outbound_evidence"] = {
        "run_id": outbound_run_id,
        "policy": "MINIMAL_OUTBOUND_EVIDENCE",
        "evidence_count": outbound_summary["evidence_count"],
        "semantic_preservation": outbound_summary["semantic_preservation"],
    }
    if telemetry:
        telemetry.count(
            retrieved_papers=len(result.get("retrieved_papers") or []),
            evidence=sum(len(result.get(key) or []) for key in ("supporting_evidence", "counter_evidence", "condition_dependent_evidence", "alternative_mechanism_evidence", "supporting_context_evidence")),
        )
        telemetry.transition("VERIFYING")

    def validated_deterministic_fallback():
        fallback_output = skill.generate(skill_input)
        fallback_answer = postprocess_science_output(skill.render_output(fallback_output))
        fallback_quality = validate_answer_quality(
            fallback_answer,
            question=question,
            skill_name=fallback_output.skill_name,
            evidence_bundle=skill_input.evidence_bundle,
            skill_output=fallback_output,
        )
        return fallback_output, fallback_answer, fallback_quality

    synthesis = ""
    selected_model_output = ""
    model_outputs: list[dict[str, str]] = []
    llm_call_count = 0
    model_service_error: Exception | None = None
    client = None
    client_usage_before = {}
    settings = get_deepseek_settings()
    from src.experiment_config import load_paper_experiment_config

    experiment_config = load_paper_experiment_config(base_dir)
    model_config = experiment_config["model"]
    if telemetry:
        telemetry.transition("REASONING")
    if use_llm and settings.configured:
        try:
            from src.data_cache import load_llm_client

            client = load_llm_client() or DeepSeekClient(settings)
            client_usage_before = client.usage_snapshot()
            llm_started = time.perf_counter()
            diagnostics["stage_timestamps_epoch_ms"]["t9_deepseek_start"] = round(
                time.time_ns() / 1_000_000, 3
            )
            outbound_record = record_outbound_evidence(
                base_dir=base_dir,
                run_id=outbound_run_id,
                model=getattr(settings, "model", "deepseek-chat"),
                phase="INITIAL_SYNTHESIS",
                prompt=outbound_prompt,
                summary=outbound_summary,
            )
            diagnostics["outbound_evidence"].update({
                "character_count": outbound_record["character_count"],
                "estimated_token_count": outbound_record["estimated_token_count"],
                "manifest_path": outbound_record["manifest_path"],
            })
            synthesis = client.chat(
                [
                    {"role": "system", "content": "你是钛合金疲劳科研助手，必须严格服从证据引用约束。"},
                    {"role": "user", "content": outbound_prompt},
                ],
                temperature=float(model_config["temperature"]),
                max_tokens=int(model_config["max_tokens"]),
                timeout=int(model_config["timeout_seconds"]),
                connect_timeout=int(model_config["connect_timeout_seconds"]),
                max_retries=int(model_config["max_retries"]),
            )
            selected_model_output = synthesis
            model_outputs.append({"phase": "INITIAL_SYNTHESIS", "output": synthesis})
            synthesis, _ = split_analysis(synthesis)
            llm_call_count += 1
            diagnostics["llm_executed"] = True
            diagnostics["llm_usage"] = client.usage_snapshot()
            diagnostics["llm_elapsed_seconds"] = round(
                time.perf_counter() - llm_started, 4
            )
        except (DeepSeekRequestError, DeepSeekConfigurationError, ValueError, OSError) as exc:
            model_service_error = exc
            diagnostics["llm_error"] = f"{type(exc).__name__}:{exc}"
            diagnostics["model_error_category"] = getattr(exc, "category", "MODEL_SERVICE_ERROR")
            diagnostics["generation_status"] = "MODEL_SERVICE_ERROR"
    elif use_llm and not settings.configured:
        model_service_error = DeepSeekConfigurationError("DEEPSEEK_API_KEY is not configured.")
        diagnostics["llm_error"] = "DeepSeekConfigurationError:DEEPSEEK_API_KEY is not configured."
        diagnostics["model_error_category"] = "CONFIGURATION_ERROR"
        diagnostics["generation_status"] = "MODEL_SERVICE_ERROR"
    skill_output = skill.generate(skill_input, synthesis=synthesis)
    final_output_source = "INITIAL_MODEL_OUTPUT" if synthesis else "DETERMINISTIC_FALLBACK"
    answer = postprocess_science_output(skill.render_output(skill_output))
    quality = validate_answer_quality(
        answer,
        question=question,
        skill_name=skill_output.skill_name,
        evidence_bundle=skill_input.evidence_bundle,
        skill_output=skill_output,
    )
    repair_attempted = False
    if model_service_error is not None:
        final_output_source = "MODEL_SERVICE_ERROR"
        answer = (
            "## 模型服务暂时不可用\n\n"
            "DeepSeek模型服务本次未能完成请求，系统没有将网络故障解释为证据不足，"
            "也没有生成未经模型调用确认的科研结论。请稍后重试。\n\n"
            f"服务状态：MODEL_SERVICE_ERROR（{diagnostics.get('model_error_category') or 'MODEL_SERVICE_ERROR'}）"
        )
        quality = {
            "passed": False,
            "valid": False,
            "successful": False,
            "state": "MODEL_SERVICE_ERROR",
            "status": "MODEL_SERVICE_ERROR",
            "completion_class": "MODEL_SERVICE_ERROR",
            "failures": [],
            "scientific_failures": [],
            "format_failures": [],
        }
    elif diagnostics["llm_executed"] and not quality["passed"]:
        repair_attempted = True
        try:
            repair_prompt = skill.build_repair_prompt(
                outbound_input,
                draft=answer,
                failures=quality.get("scientific_failures") or quality["failures"],
            )
            record_outbound_evidence(
                base_dir=base_dir,
                run_id=outbound_run_id,
                model=getattr(settings, "model", "deepseek-chat"),
                phase="QUALITY_REPAIR",
                prompt=repair_prompt,
                summary=outbound_summary,
            )
            repaired = client.chat(
                [
                    {"role": "system", "content": "你是科研回答质量修复器。只能使用给定EvidenceBundle，不得新增事实或引用。"},
                    {"role": "user", "content": repair_prompt},
                ],
                temperature=float(model_config["repair_temperature"]),
                max_tokens=int(model_config["repair_max_tokens"]),
                timeout=int(model_config["timeout_seconds"]),
                connect_timeout=int(model_config["connect_timeout_seconds"]),
                max_retries=int(model_config["max_retries"]),
            )
            model_outputs.append({"phase": "QUALITY_REPAIR", "output": repaired})
            llm_call_count += 1
            repaired_formal, _ = split_analysis(repaired)
            repaired_output = skill.generate(skill_input, synthesis=repaired_formal)
            repaired_answer = postprocess_science_output(skill.render_output(repaired_output))
            repaired_quality = validate_answer_quality(
                repaired_answer,
                question=question,
                skill_name=repaired_output.skill_name,
                evidence_bundle=skill_input.evidence_bundle,
                skill_output=repaired_output,
            )
            if repaired_quality["passed"]:
                skill_output, answer, quality = repaired_output, repaired_answer, repaired_quality
                selected_model_output = repaired
                final_output_source = "REPAIRED_MODEL_OUTPUT"
            else:
                fallback_output, fallback_answer, fallback_quality = validated_deterministic_fallback()
                if fallback_quality["passed"]:
                    skill_output, answer, quality = fallback_output, fallback_answer, fallback_quality
                    final_output_source = "DETERMINISTIC_FALLBACK_AFTER_MODEL_REJECTION"
                else:
                    quality = fallback_quality
                    final_output_source = "PRECISE_REFUSAL_AFTER_MODEL_REJECTION"
                    answer = precise_refusal(
                        skill_output.skill_name,
                        quality.get("scientific_failures") or quality["failures"],
                        skill_input.evidence_bundle,
                    )
        except (DeepSeekRequestError, DeepSeekConfigurationError, ValueError, OSError) as exc:
            diagnostics["llm_error"] = f"REPAIR_{type(exc).__name__}:{exc}"
            diagnostics["model_error_category"] = getattr(exc, "category", "MODEL_SERVICE_ERROR")
            diagnostics["generation_status"] = "MODEL_SERVICE_ERROR"
            fallback_output, fallback_answer, fallback_quality = validated_deterministic_fallback()
            if fallback_quality["passed"]:
                skill_output, answer, quality = fallback_output, fallback_answer, fallback_quality
                final_output_source = "DETERMINISTIC_FALLBACK_AFTER_REPAIR_ERROR"
            else:
                quality = fallback_quality
                # Keep the generated draft visible; a failed repair is a model
                # service problem, never an evidence-gate refusal.
    elif not quality["passed"]:
        final_output_source = "PRECISE_REFUSAL"
        answer = precise_refusal(
            skill_output.skill_name,
            quality.get("scientific_failures") or quality["failures"],
            skill_input.evidence_bundle,
        )
    if quality.get("state") == "CANDIDATE_EVIDENCE_GAP":
        answer = answer.replace(
            "A. 得到支持的具体研究空白",
            "B. 候选证据缺口，尚需外部文献验证",
        ).replace("confirmed_gap", "candidate_evidence_gap")
        scope = "范围限定：以下‘未发现/缺少’均指当前已验证语料，不代表整个外部文献中不存在。"
        if scope not in answer:
            answer = f"{scope}\n\n{answer}"
        answer = answer.replace(
            "该模型尚未被任何已知研究拟合",
            "当前已验证语料未找到该模型已被拟合的直接证据",
        )
    skill_output.quality_gate = dict(quality)
    skill_output.specific_fields["result_state"] = quality.get("state")
    claim_guard = {"enabled": False, "changed_claim_count": 0}
    if feature_enabled("TFC_CLAIM_VERIFICATION", default=True):
        answer, claim_guard = apply_claim_guard(answer, skill_input.evidence_bundle)
    diagnostics["claim_guard"] = claim_guard
    answer = postprocess_science_output(answer)
    source_analysis = ''
    source_quality = {'passed':False,'failures':['NO_MODEL_SOURCE_ANALYSIS'],'scientific_correctness_certified':False}
    for output in reversed(model_outputs):
        _, candidate = split_analysis(output['output'])
        if not candidate:continue
        if selected_source_ids is not None:
            from src.read_completed_context import canonical_source_citations
            candidate=canonical_source_citations(candidate)
        candidate = annotate_source_status(candidate, skill_input.read_completed_context)
        checked = validate_analysis(candidate, skill_input.read_completed_context)
        source_quality = checked
        if checked['passed']:
            source_analysis = candidate
            break
    diagnostics['read_completed_analysis_quality'] = source_quality
    diagnostics['read_completed_source_count'] = len(skill_input.read_completed_context)
    result['read_completed_analysis'] = source_analysis
    if source_analysis:
        answer += '\n\n## 已读原文分析（来源报告与候选推断，未独立L2认证）\n\n' + source_analysis
    if skill_input.read_completed_context:
        answer += '\n\n' + source_markdown(skill_input.read_completed_context)
    diagnostics["scientific_text_quality"] = science_text_quality_audit(answer)
    if telemetry:
        telemetry.transition("PUBLISHING")
    answer += "\n\n" + evidence_markdown
    diagnostics["total_elapsed_seconds"] = round(time.perf_counter() - started, 4)
    diagnostics["stage_timestamps_epoch_ms"]["t10_final_answer"] = round(
        time.time_ns() / 1_000_000, 3
    )
    diagnostics["timeout_exceeded"] = diagnostics["total_elapsed_seconds"] > 30
    diagnostics["specificity_gate"] = quality
    if diagnostics.get("generation_status") != "MODEL_SERVICE_ERROR":
        diagnostics["generation_status"] = quality.get("state") or "OUTPUT_INVALID"
        diagnostics["completion_class"] = quality.get("completion_class") or (
            "VALID_SCIENTIFIC_OUTPUT" if quality.get("valid") else "EVIDENCE_GATE_REJECTED"
        )
    else:
        diagnostics["completion_class"] = "MODEL_SERVICE_ERROR"
    diagnostics["llm_call_count"] = llm_call_count
    if client is not None:
        diagnostics['llm_usage'] = {k:v-client_usage_before.get(k,0) for k,v in client.usage_snapshot().items()}
    diagnostics["model_outputs"] = model_outputs
    diagnostics["final_output_source"] = final_output_source
    diagnostics["quality_repair_attempted"] = repair_attempted
    diagnostics["identified_topics"] = result.get("identified_topics") or []
    diagnostics["evidence_bundle_paper_count"] = len(skill_input.evidence_bundle.get("papers") or [])
    diagnostics["plausible_formula_count"] = len(skill_input.evidence_bundle.get("formulas") or [])
    from src.skill_scientific_evaluation import evaluate_skill_output

    claim_audit = (
        (claim_guard.get("after") if isinstance(claim_guard, dict) else None)
        or quality.get("claim_verification")
        or {}
    )
    diagnostics["skill_scientific_evaluation"] = evaluate_skill_output(
        module,
        answer=answer,
        claim_audit=claim_audit,
        evidence_bundle=skill_input.evidence_bundle,
        skill_output=skill_output.as_dict(),
        generation_state=str(diagnostics.get("generation_status") or ""),
    )
    if telemetry:
        telemetry.count(model_calls=llm_call_count)
        telemetry.transition("COMPLETED")
        diagnostics["skill_run_telemetry"] = telemetry.as_dict()
    from src.run_snapshot import create_run_snapshot
    import inspect

    snapshot_result=result
    if selected_source_ids is not None:
        # Audit the actual literature sources, without inserting them into the
        # independently qualified EvidenceBundle used by scientific gates.
        snapshot_result={**result,'selected_evidence_bundle':[
            dict(s,verified_evidence_role='LITERATURE_SOURCE_ANALYSIS_ONLY') for s in result['read_completed_sources']]}
    snapshot = create_run_snapshot(
        base_dir=base_dir,
        question=question,
        skill=str(skill_output.skill_name),
        prompt_version=str(getattr(skill, "PROMPT_VERSION", "UNVERSIONED")),
        prompt_template=inspect.getsource(skill.build_prompt),
        prompt=outbound_prompt,
        dataset_version=dataset_version,
        model=str(getattr(settings, "model", "deepseek-chat")),
        temperature=float(model_config["temperature"]),
        top_p=model_config.get("top_p"),
        seed=model_config.get("seed"),
        top_k=top_k,
        research_result=snapshot_result,
        raw_model_output=selected_model_output or synthesis,
        cleaned_output=answer,
        response_time=float(diagnostics["total_elapsed_seconds"]),
        token_usage=dict(diagnostics.get("llm_usage") or {}),
        generation_status=str(diagnostics.get("generation_status") or ""),
        completion_class=str(diagnostics.get("completion_class") or ""),
    )
    diagnostics["run_snapshot"] = {
        "run_id": snapshot["run_id"],
        "snapshot_path": snapshot["snapshot_path"],
    }
    if progress_callback:
        progress_callback(
            {
                "stage": "COMPLETE",
                "message": "完整科研回答已生成。" if not diagnostics["timeout_exceeded"] else "完整回答超过30秒，已保留全部检索证据并标明超时。",
                "total_elapsed_seconds": diagnostics["total_elapsed_seconds"],
            }
        )
    return {
        "answer": answer,
        "first_stage": first_stage,
        "research_result": result,
        "query_understanding": understood,
        "skill_output": skill_output.as_dict(),
        "diagnostics": diagnostics,
    }
