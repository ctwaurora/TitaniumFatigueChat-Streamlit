"""Claim-local citation verification for the published source-QA route."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from src.qa_citation_support import (
    CITATION, _metadata_only, _quantities, _scope_conflict, _validate_request_tokens,
    annotated_citations, normalize_citations,
)
from src.qa_mechanics_formula_guard import guard_stress_amplitude_formula
from src.qa_li_evidence import (PAPER as LI_PAPER, check_li_inline_fracture, check_li_inline_runout, check_li_table,
                                li_inline_fracture_row, li_inline_runout_row, li_prose_error, li_runout_annotation,
                                li_table_row_type)
from src.qa_method_guard import method_terms
from src.qa_scientific_guard import check_scientific_units
from src.qa_table_binding import (groups as table_groups, han_reported_quantities, han_stress_check, han_table_field,
                                  han_table_scalar, plain, scoped_unknown, typed_cell, zang_ratio_error,
                                  zang_reliability_error)

# Protect scientific decimal points and delimiters inside annotations.
_TOKEN_OR_STOP = re.compile(r"\[[^\]\n]*\]|［[^］\n]*］|（[^）\n]*）|\([^)\n]*\)|"
                            r"[。！？；;]|(?<!\d)(?<!\bp)\.(?=\s|$)")
_LABEL = re.compile(r"^\s*(?:[-*+] |\d+[.)] )?\*{0,2}([^：:]{1,25})[：:]\*{0,2}\s*")
_DECORATION = re.compile(r"^\s*(?:#{1,6} .*|(?:[-*_ ]{3,})|(?:\|\s*:?-+:?\s*)+\|)\s*$")
_TABLE_CAPTION = re.compile(r"^\*{0,2}(?:证据表|组别对照表|实验组对照表)(?:[（(](?:同篇同组，(?:物理页按系统绑定|PDF\s*物理页)|逐项，单元格(?:就近)?引用|物理页见各S编号)[）)])?\*{0,2}[：:]?$")
_CELL_POINTER = re.compile(r"^同(左|上|HC|HU|DU)[。.]?$", re.I)
_ROW_REFERENCE = (
    r"(?:[\[［]S[1-9]\d*(?:\s*[;；,，]\s*页码\s*[:：]\s*\d+)?[\]］]|S[1-9]\d*)"
    r"(?:\s*(?:p\.?\s*\d+|page\s*\d+|第\s*\d+\s*页|"
    r"[（(]\s*(?:(?:table\s*2|表\s*2)\s*[,，]?\s*)?"
    r"(?:PDF\s*)?(?:物理\s*)?(?:第\s*\d+\s*页|p\.?\s*\d+|page\s*\d+)\s*[）)]))?"
)
_ROW_REFERENCES = re.compile(rf"(?:据|由)?{_ROW_REFERENCE}(?:\s*[,，、/]?\s*{_ROW_REFERENCE})*"
                            r"(?:按(?:R)?定义|FEM两值)?", re.I)
_TABLE_REPORTED = re.compile(r"原文(?:表内|表值|表格|报告|数值)?|原始观察")
_TABLE_CALCULATED = re.compile(r"(?:本回答|系统)?计算(?:[:：].+)?")
_CALCULATION_SOURCE_CELL = {"", "本回答", "本回答计算", "系统计算"}
_PAGE_MARK = re.compile(r"(?:PDF\s*(?:物理|physical)?\s*|物理\s*)?(?:第\s*(\d+)\s*页|"
                        r"(?:p(?:age)?[.]?|页码|页序)\s*[:：.]?\s*(\d+))", re.I)
_GROUP = re.compile(r"(?<![A-Za-z0-9])(?:HCF-[A-E]|FCG-[A-E]|HC|HU|DU|UHF|CVF|TA11)(?![A-Za-z0-9])", re.I)
_QUESTION_LIMITATION = re.compile(
    r"未知|未召回|尚(?:无|不能)|不宜|不等同|不能|不可|不得|不支持|需(?:要|另)|缺乏|仍须|不能据此")
_PROVENANCE = re.compile(r"前报|前人|转引|转载|引用|二手|Junet|Biswal|prior|reproduced|review", re.I)
_QUALIFIER = re.compile(r"可能|假设|推测|推断|提示|尚未|未证实|无直接|作者.{0,5}(?:解释|认为)|may|could", re.I)
_BATCH_CONFOUNDING = re.compile(r"批次.{0,8}(?:混杂|不同|差异)|(?:混杂|不同|差异).{0,8}批次")
_JOINT_GEOMETRY_CHANGE = re.compile(r"(?:频率.{0,8}几何|几何.{0,8}频率).{0,5}同时变化")
_MARKERS = (
    (r"孔隙|气孔|porosity|pores?", r"孔隙|气孔|porosity|pores?"),
    (r"退火|anneal", r"退火|anneal"),
    (r"喷丸|shot.peen", r"喷丸|shot.peen"),
    (r"锻(?:造|件|材)|wrought", r"锻(?:造|件|材)|wrought"),
    (r"超声|ultrasonic", r"超声|ultrasonic"),
    (r"伺服液压|servo.hydraulic", r"伺服液压|servo.hydraulic"),
    (r"抛光|磨抛|polish", r"抛光|磨抛|polish|ground"),
    (r"消应力|stress.relief", r"消应力|stress.relief"),
    (r"正弦|sinusoidal|sine wave", r"正弦|sinusoidal|sine wave"),
    (r"载荷控制|力控(?:制)?|load.control|force.control", r"载荷控制|力控|load.control|force.control"),
    (r"内部起裂|内(?:部)?萌生", r"内部.{0,8}(?:起裂|萌生)|internal.{0,45}(?:initiat|crack)|from the interior"),
    (r"疲劳寿命|总寿命|fatigue life", r"fatigue li(?:fe|ves)|cycles to failure|疲劳寿命|总寿命|cycles.{0,20}fracture"),
    (r"粗(?:糙度|组织)|roughness", r"roughness|coarse|粗(?:糙度|组织)"),
    (r"裂纹扩展|crack growth|da/dN", r"crack (?:growth|propagation)|裂纹扩展|da/dn"),
    (r"未断|右删失|runout|run-out", r"unbroken|un.?fractured|without failure|run.?out|未断|右删失"),
    (r"频率下降|共振下降", r"drop|decreas|shift|频率下降"),
    (r"夹杂|inclusion", r"夹杂|inclusion"),
    (r"残余应力|residual stress", r"残余应力|residual stress"),
    (r"过载|恒载|overload", r"过载|恒载|overload|constant"),
    (r"外推|模型|extrapolat", r"外推|模型|model|predict|calculated|extrapolat|expected"),
    (r"人工.{0,5}缺陷|预制.{0,5}缺陷", r"人工.{0,5}缺陷|预制.{0,5}缺陷|artificial|pre.?crack|fabricated defect|preset"),
)


def _atoms(text):
    start = 0
    for match in _TOKEN_OR_STOP.finditer(text):
        if len(match[0]) != 1:
            if not re.match(r"\[S\d+", match[0]):
                continue
            comma = re.match(r"\s*[，,]\s*", text[match.end():])
            if not comma or not re.search(r"\[S\d+", text[match.end()+comma.end():]):
                continue
            end = match.end() + comma.end()
            if end > start:
                yield start, end, text[start:end]
                start = end
            continue
        end = match.end()
        # A citation placed just after a stop still qualifies the preceding claim.
        attached = re.match(r"\s*(?:\[(?:S\d+)[^\]\n]*\]\s*)+", text[end:])
        if attached:
            end += attached.end()
        if end <= start:
            continue
        yield start, end, text[start:end]
        start = end
    if start < len(text):
        yield start, len(text), text[start:]


def _pdf_identity(row, cache, resolve_pdf=None):
    sha = row.get("file_hash_sha256") or ""
    paper = row.get("paper_id")
    if not (paper and row.get("doc_id") and re.fullmatch(r"[0-9a-fA-F]{64}", sha)):
        return "SOURCE_IDENTITY_MISSING"
    path = Path(row.get("source_pdf_path") or "")
    key = (path, sha.lower()) if path.is_absolute() else (paper, sha.lower())
    if key not in cache:
        try:
            from src.pdf_storage import _source_digest
            import fitz
            source = path if path.is_absolute() else resolve_pdf(row) if resolve_pdf else None
            if isinstance(source, bytes):
                if hashlib.sha256(source).hexdigest() != key[1]:
                    cache[key] = None
                else:
                    with fitz.open(stream=source, filetype="pdf") as pdf:
                        cache[key] = len(pdf)
            elif source is None or not Path(source).is_absolute():
                return "SOURCE_IDENTITY_MISSING"
            else:
                stat = Path(source).stat()
                if _source_digest(str(source), stat.st_mtime_ns, stat.st_size) == key[1]:
                    with fitz.open(source) as pdf:
                        cache[key] = len(pdf)
                else:
                    cache[key] = None
        except (ValueError, OSError, RuntimeError):
            cache[key] = None
    if cache[key] is None:
        return "PDF_IDENTITY_MISMATCH"
    page = row.get("page_number")
    if not isinstance(page, int) or not 1 <= page <= cache[key]:
        return "PDF_PHYSICAL_PAGE_UNAVAILABLE"
    return ""


def _source_text(row):
    records = row.get("structured_evidence") or []
    # Summaries are usable only for a source row produced by the checked PDF overlay.
    return (row.get("context_excerpt") or "") + "\n" + "\n".join(
        record["summary"] for record in records if row.get("structured_binding_verified"))


def _relationship_error(claim, evidence, rows, groups):
    if _BATCH_CONFOUNDING.search(claim) and not re.search(r"\bbatch(?:es)?\b|批次", evidence, re.I):
        return "BATCH_EFFECT_NOT_SUPPORTED"
    if re.search(r"UNKNOWN.{0,60}(?<![不未])(?:存在|构成|发生)(?:记录)?冲突", claim, re.I):
        return "UNKNOWN_IS_NOT_CONTRADICTORY_EVIDENCE"
    if re.search(r"(?:频率|共振)下降.{0,14}判据.{0,16}观察.{0,14}解释.{0,8}混合", claim):
        return "STOP_CRITERION_CLASSIFIED_AS_OBSERVATION"
    if re.search(r"内部起裂.{0,12}寿命.{0,8}(?:更高|较高|更长).{0,45}均为作者解释", claim):
        return "OBSERVATION_CLASSIFIED_AS_EXPLANATION"
    if len(groups & {"HC", "HU", "DU"}) > 1:
        methods = {record["group_id"]: record["fields"] for row in rows if row.get("structured_binding_verified")
                   for record in row.get("structured_evidence", [])
                   if record["experiment_id"] == "frequency-geometry-fatigue"
                   and record.get("group_id") in groups and "minimum_diameter_mm" in record["fields"]}
        if groups == {"HC", "HU"} and re.search(
                r"(?:尺寸|最小直径|过渡半径).{0,5}(?:相同|一致|不变)|几何.{0,4}完全(?:相同|一致)", claim):
            dimensions = {(fields["minimum_diameter_mm"], fields["transition_radius_mm"])
                          for fields in methods.values()}
            if len(dimensions) > 1:
                return "SAME_PROFILE_DOES_NOT_ESTABLISH_SAME_DIMENSIONS"
        if (methods.get("HC", {}).get("cooling") == "UNKNOWN" and
                re.search(r"冷却.{0,15}(?:同时不同|同时变化|有差异|均不同|也不同|方式不同)", claim)):
            return "HC_COOLING_COMPARISON_UNVERIFIED"
        if ({"HU", "DU"} <= methods.keys() and re.search(r"(?:仅|只有|唯一).{0,4}几何.{0,5}(?:不同|差异|变化)", claim)
                and not re.search(r"已核|已报告|已知|明确报告", claim)):
            return "ONLY_KNOWN_DIFFERENCES_ESTABLISHED"
    if _JOINT_GEOMETRY_CHANGE.search(claim) and len(groups) > 1:
        records = [record for row in rows if row.get("structured_binding_verified")
                   for record in row.get("structured_evidence", [])
                   if record.get("group_id") in groups and record["fields"].get("geometry")]
        geometry = {record["group_id"]: tuple(record["fields"].get(key) for key in
                    ("geometry", "minimum_diameter_mm", "transition_radius_mm"))
                    for record in records}
        if groups <= geometry.keys() and len(set(geometry.values())) < len(groups):
            return "GEOMETRY_DIFFERS_ONLY_FOR_SOME_PAIRS"
        frequency = {record["group_id"]: record["fields"]["frequency_hz"] for record in records
                     if record["fields"].get("frequency_hz") is not None}
        if groups <= frequency.keys() and len(set(frequency.values())) < len(groups):
            return "FREQUENCY_DIFFERS_ONLY_FOR_SOME_PAIRS"
    return ""


def _assessment(claim, rows, *, group_ids=(), stress_context="", earlier_table_groups=()):
    evidence = "\n".join(_source_text(row) for row in rows)
    if not evidence.strip():
        return "EMPTY_PAGE_EXCERPT"
    if all(_metadata_only(row) for row in rows):
        return "BIBLIOGRAPHIC_SOURCE_ONLY"
    if (any(row.get("paper_id") == "PAPER_FC8312BF5DA4C693" for row in rows)
            and re.search(r"(?:为|是|达到|相当于)[^，。；;]{0,40}?(?:as[- ]built|原态|原始状态|未处理组)"
                          r"[^，。；;]{0,10}?\s*250\s*%", claim, re.I)):
        return "EP_INCREASE_MISSTATED_AS_RATIO"
    _, withdrawals = check_scientific_units(claim, rows)
    if withdrawals:
        return withdrawals[0]["reason"]
    if li_error := li_prose_error(claim, rows):
        return li_error
    if guard_stress_amplitude_formula(claim)["failure"]:
        return "INVALID_MECHANICS_DEFINITION"
    stress_error, _ = han_stress_check(claim, rows)
    if stress_error is not None:
        return stress_error
    if len(rows) == 1 and (conflict := _scope_conflict(claim, evidence)):
        return conflict
    ratio_error = zang_ratio_error(claim, rows, group_ids=group_ids, stress_context=stress_context,
                                  earlier_table_groups=earlier_table_groups)
    if ratio_error:
        return ratio_error
    reliability_error = zang_reliability_error(claim, rows)
    if reliability_error:
        return reliability_error
    groups = set(_GROUP.findall(claim.upper()))
    if groups and not groups <= set(_GROUP.findall(evidence.upper())):
        return "EXPERIMENT_GROUP_NOT_SUPPORTED"
    relationship_error = _relationship_error(claim, evidence, rows, groups)
    if relationship_error:
        return relationship_error
    if (re.search(r"(?:合并|合池|合拟|池化).{0,8}(?:Basquin|拟合|回归)", claim, re.I)
            and re.search(r"同(?:为|一)?材料.{0,6}(?:同R|同应力比)", claim, re.I)
            and any(item.get("experiment_id") == "frequency-geometry-fatigue"
                    for row in rows for item in row.get("structured_evidence", []))
            and not re.search(r"不能|不可|不宜|避免|不得|不要|分层|分组参数|协变量|交互", claim)):
        return "GROUP_POOLING_ASSUMPTION_UNSUPPORTED"
    if (re.search(r"各向异性.{0,5}(?:减弱|降低)", claim) and
            re.search(r"suggested to become less anisotropic", evidence, re.I) and not _QUALIFIER.search(claim)):
        return "AUTHOR_QUALIFIER_REQUIRED"
    if "全文" in claim and re.search(r"未报告|没有报告", claim):
        return "FULL_PAPER_ABSENCE_NOT_ESTABLISHED"
    for clause in re.split(r"[，,。；;]", claim):
        if (re.search(r"残余应力.{0,12}(?:改变|降低|增加|重新分布|释放)|(?:产生|引入|降低|改变).{0,8}残余应力", clause)
                and not _QUALIFIER.search(clause) and not re.search(
                    r"residual stress.{0,50}(?:measured|measurement|quantified)|残余应力.{0,15}(?:实测|测得)", evidence, re.I)):
            return "RESIDUAL_STRESS_CHANGE_NOT_MEASURED"
    if re.search(r"未断|run.?out|右删失", claim, re.I) and re.search(
            r"(?:用作|当作|视作|作为).{0,12}(?:精确寿命|精确(?:断裂|失效)|寿命标签)", claim):
        if not _QUESTION_LIMITATION.search(claim) and "不得" not in claim:
            return "CENSORED_RECORD_AS_EXACT_LIFETIME"
    if re.search(r"力控|载荷控制|轴向(?:疲劳|加载)|超声", claim) and _PROVENANCE.search(evidence):
        if re.search(r"Junet|人工内部缺陷", claim, re.I) and not _PROVENANCE.search(claim):
            return "PRIOR_WORK_MISATTRIBUTED"
    scope_boundary = bool(_QUESTION_LIMITATION.search(claim))
    need_methods = method_terms(claim)
    def correction_factor(text):
        return {float(value) for value in re.findall(r"K[_ ]?t\s*[=＝]\s*(\d+(?:\.\d+)?)", text, re.I)}
    if correction_factor(claim) - correction_factor(evidence):
        return "REPORTED_VALUE_OR_UNIT_NOT_SUPPORTED"
    own_quantities = _quantities(claim)
    cell_error, reported_quantities = han_reported_quantities(claim, rows)
    if cell_error:
        return cell_error
    evidence_quantities = _quantities(evidence) | reported_quantities
    def frequencies(text):
        return {float(value) * (1000 if kilo else 1)
                for value, kilo in re.findall(r'(?<![\d.])(\d+(?:\.\d+)?)\s*(k?)Hz(?![A-Za-z])', text, re.I)}
    if frequencies(claim) - frequencies(evidence):
        return "FREQUENCY_NOT_SUPPORTED_BY_BOUND_PAGE"
    # Calculations and endpoint distinctions have dedicated mechanics/scope guards.
    computed = re.search(r"计算|推导|σ[am]|σmin|Δσ|应力幅|平均应力", claim, re.I)
    if (own_quantities - evidence_quantities and not (
            computed and any(item.get("layout") or item["fields"].get("nominal_maximum_stress_MPa")
                             for row in rows if row.get("paper_id") != "PAPER_078957D521602C16"
                             for item in row.get("structured_evidence", [])))):
        return "REPORTED_VALUE_OR_UNIT_NOT_SUPPORTED"
    if need_methods - method_terms(evidence) and not re.search(r"未(?:报告|确认|说明)|未知", claim):
        return "METHOD_NOT_SUPPORTED_BY_BOUND_PAGE"
    concepts = [(claim_pattern, source_pattern) for claim_pattern, source_pattern in _MARKERS
                if re.search(claim_pattern, claim, re.I)]
    if not scope_boundary and any(not re.search(pattern, evidence, re.I) for _, pattern in concepts):
        return "CLAIM_CONCEPT_NOT_SUPPORTED_BY_BOUND_PAGE"
    words = set(re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", claim.casefold())) - {"pdf", "table", "fig"}
    overlap = any(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", evidence, re.I) for word in words)
    if not (groups or own_quantities or need_methods or concepts or overlap or scope_boundary
            or ratio_error == "" or reliability_error == ""):
        return "SEMANTIC_SUPPORT_NOT_ESTABLISHED"
    return ""


def validate_assertions(raw, rows, *, resolve_pdf=None):
    """Bind each clause/cell to its exact request sources without rewriting page numbers."""
    known = {row["citation_id"]: row for row in rows}
    counts = {key: sum(r["citation_id"] == key for r in rows) for key in known}
    audit, used, cache, tables = [], set(), {}, []
    response_sha = hashlib.sha256(raw.encode()).hexdigest()

    def validate(atom, position, qualifier="", cell=None, inherited=None, stress_context="",
                 earlier_table_groups=(), scalar=None):
        stripped = atom.strip()
        if not stripped or _DECORATION.fullmatch(stripped) or re.fullmatch(
                r"\*{0,2}(?:—+|不适用)\*{0,2}", stripped):
            return atom
        if _TABLE_CAPTION.fullmatch(stripped) or stripped in {"未召回不等于原文未报告。", "未召回不等于原文未报告"}:
            return atom
        if stripped.startswith(("本回答由机器", "以上为机器", "机器整理")) and "。" not in stripped[:-1]:
            return atom
        own_text = stripped.replace("［", "[").replace("］", "]")
        have_citation = bool(re.search(r"(?<![A-Za-z0-9_])S\d+", own_text))
        added = scalar["citation"] if scalar else ""
        cell_text = plain(normalize_citations(own_text))
        target_text = inherited["text"] if inherited else cell_text
        pointer = bool(cell and _CELL_POINTER.fullmatch(cell_text))
        if cell and not scalar and not have_citation and not added and not (pointer and inherited is None):
            typed_error, proposals = typed_cell(target_text, cell["field_header"], cell["group_ids"], rows)
            # A new citation is built only for a completely matched condition
            # in a structured row. Explicit citations are never replaced.
            if typed_error == "":
                added = " ".join(dict.fromkeys(f'[{row["citation_id"]}]' for row, _ in proposals))
        combining = f"{own_text} {added}".strip() if added else own_text
        normalized, errors, page_checks = _validate_request_tokens(combining, known)
        annotation = annotated_citations(normalize_citations(normalized), known)
        normalized = annotation["answer"]
        tokens = list(CITATION.finditer(normalized))
        citations = {}
        for match in tokens:
            citations.setdefault(match[1], set()).update([int(match[2])] if match[2] else [])
        for page_check in page_checks:
            citations.setdefault(page_check["source"], set()).update(page_check["declared_pdf_pages"])
        for sid in re.findall(r"(?<![A-Za-z0-9_])S[1-9]\d*(?![A-Za-z0-9_])", combining):
            if sid not in known and errors:
                citations.setdefault(sid, set())
        reasons = list(dict.fromkeys([*errors, *annotation["errors"]]))
        bound, refs = [], []
        for sid, pages in citations.items():
            row = known.get(sid, {})
            page = row.get("page_number")
            excerpt = row.get("context_excerpt")
            identity_error = "SOURCE_IDS_NOT_UNIQUE" if counts.get(sid) != 1 else _pdf_identity(row, cache, resolve_pdf)
            page_error = "EXPLICIT_PDF_PAGE_SOURCE_MISMATCH" if pages and pages != {page} else ""
            if identity_error or page_error:
                reasons.extend(error for error in (identity_error, page_error) if error)
            else:
                bound.append(row)
            refs.append({"source_id": sid, "paper_id": row.get("paper_id"),
                         "pdf_sha256": row.get("file_hash_sha256"), "physical_page": page,
                         "declared_pages": sorted(pages), "excerpt": excerpt,
                         "excerpt_sha256": hashlib.sha256(excerpt.encode()).hexdigest() if excerpt else None,
                         "identity_status": identity_error or "VERIFIED",
                         "page_status": page_error or ("VERIFIED" if not identity_error else "NOT_VERIFIED"),
                         "semantic_status": "NOT_EVALUATED"})
        bare = CITATION.sub("", normalized).replace("|", " ")
        bare = re.sub(r"〔来源说明[^〕]*〕", "", bare)
        if not any(ch.isalnum() for ch in bare) and not reasons:
            return atom
        kind, supporting = None, []
        if scalar and scalar["error"]:
            reasons.append(scalar["error"])
        if not reasons and cell and pointer and inherited is None:
            reasons.append("UNRESOLVED_TABLE_CELL_INHERITANCE")
        if not reasons and cell and not bound and re.fullmatch(r"未知|未报告|未说明|未召回", cell_text):
            reasons.append("UNKNOWN_SCOPE_NOT_ESTABLISHED")
        if not reasons and bound:
            scoped = f"{qualifier} {bare}"
            semantic_error = None
            if scalar:
                individual = []
                for row in bound:
                    error, record = scalar["check"](target_text, [row])
                    individual.append(error)
                    if not error and record:
                        supporting.append((row, record))
                supplemental = scalar.get("supplemental", {})
                semantic_error = next((error for error in individual if error and error not in supplemental), "")
                if not semantic_error and all(individual):
                    semantic_error = scalar["requires_primary"]
                kind = scalar["kind"]
            elif cell:
                header, named = cell["field_header"], cell["group_ids"]
                if item := scoped_unknown(target_text, header, named, bound):
                    semantic_error, supporting, kind = "", [item], "SCOPED_UNKNOWN"
                else:
                    semantic_error, supporting = typed_cell(target_text, header, named, bound)
                    if semantic_error == "":
                        kind = "ORIGINAL_OBSERVATION"
                    elif pointer and semantic_error is None:
                        semantic_error = "UNRESOLVED_TABLE_CELL_INHERITANCE"
                    elif semantic_error is None and re.fullmatch(r"(?:所核方法段)?(?:方法段)?(?:未知|未报告|未说明|未召回)", cell_text):
                        semantic_error = "UNKNOWN_SCOPE_NOT_ESTABLISHED"
                    elif (semantic_error is None and header.strip() in {"归属", "证据类型"} and
                            re.fullmatch(r"直接实验(?:\+作者数值)?|原始观察|作者解释|机器推断", cell_text)):
                        semantic_error, kind = "", "TABLE_PROVENANCE_LABEL"
                        cell["label_only"] = True
                    elif semantic_error is None and typed_cell(target_text, header, named, rows)[0] is not None:
                        semantic_error = "CITED_PAGE_LACKS_GROUP_FIELD"
            if semantic_error is None:
                semantic_error = _assessment(scoped, bound, group_ids=cell["group_ids"] if cell else (),
                                             stress_context=stress_context, earlier_table_groups=earlier_table_groups)
            supporting_ids = {row["citation_id"] for row, _ in supporting}
            if not scalar:
                individual = [("" if row["citation_id"] in supporting_ids else
                               _assessment(scoped, [row], group_ids=cell["group_ids"] if cell else (),
                                           stress_context=stress_context, earlier_table_groups=earlier_table_groups))
                              for row in bound]
            if semantic_error:
                reasons.append(semantic_error)
            for ref, error in zip(refs, individual):
                if scalar and not semantic_error and error in scalar.get("supplemental", {}):
                    ref["semantic_status"] = scalar["supplemental"][error]
                    ref["combined_support_assessed"] = True
                    continue
                ref["semantic_status"] = (semantic_error or "NO_INDIVIDUAL_SUPPORT") if error else "SUPPORTS_ASSERTION"
                if not semantic_error and error:
                    ref["combined_support_assessed"] = True
        elif not citations and not reasons and not _QUESTION_LIMITATION.search(bare):
            reasons.append("NO_BOUND_EVIDENCE")
        elif not citations and not reasons and re.search(r"(?:\d+\s*(?:MPa|[kK]?Hz|μm|%|K)|本文|原文|作者|全文)", bare):
            # Absence/qualification must specify present evidence, not a paper-wide finding.
            if not re.search(r"本次|当前|所核|片段|所给|证据范围", bare):
                reasons.append("UNBOUND_PAPER_SPECIFIC_CLAIM")
        key = hashlib.sha256(f"{response_sha}:{position}:{stripped}".encode()).hexdigest()[:12]
        claim_id = f"C{len(audit)+1:03d}-{key}"
        reasons = list(dict.fromkeys(reasons))
        status = "WITHDRAWN" if reasons else "VERIFIED" if citations else "QUALIFIED_SCOPE_LIMIT"
        if kind is None and status == "VERIFIED":
            _, kind = han_stress_check(scoped, bound)
        if kind is None and status == "VERIFIED" and (re.search(r"作者(?:称|.{0,8}(?:解释|认为|判为|推测|指出|数值))", bare)
                or zang_reliability_error(bare, bound) == ""):
            kind = "AUTHOR_INTERPRETATION_OR_REPORT"
        if kind is None and status == "QUALIFIED_SCOPE_LIMIT":
            kind = "MACHINE_SCOPE_INFERENCE"
        audit.append({"claim_id": claim_id, "raw": stripped,
                      "raw_offsets": [position, position + len(atom)], "status": status,
                      "reasons": reasons, "sources": refs, "table_scope": qualifier or None,
                      "cell_id": cell["cell_id"] if cell else None, "evidence_kind": kind})
        if scalar:
            audit[-1]["row_binding"] = scalar["binding"]
        if cell:
            cell.setdefault("claim_ids", []).append(claim_id)
            cell.setdefault("sources", []).extend({k: ref[k] for k in
                ("source_id", "paper_id", "pdf_sha256", "physical_page", "identity_status", "page_status")}
                for ref in refs)
            cell.setdefault("structures", []).extend(dict(record["layout"]) for _, record in supporting if record.get("layout"))
            if inherited and not reasons:
                cell["inherits_from"] = inherited["cell_id"]
        if reasons:
            return f"〔撤回 {claim_id}〕"
        used.update(citations)
        if kind == "SCOPED_UNKNOWN":
            return " 所引物理页方法段未确认 " + " ".join(f"[{sid}]" for sid in citations) + " "
        if pointer:
            return " " + target_text + " " + " ".join(f"[{sid}]" for sid in citations) + " "
        if scalar and not scalar.get("keep_inline_citations"):
            display = scalar.get("display", target_text)
            if scalar.get("show_citations"):
                display += " " + " ".join(f"[{sid}]" for sid in citations)
            return " " + display + " "
        clean = CITATION.sub(lambda m: f"[{m[1]}]", normalized)
        clean = re.sub(r"〔来源说明[^〕]*〕", "", clean)
        if kind in {"MACHINE_CALCULATION", "REPORTED_AND_CALCULATED"}:
            clean = ("〔系统计算〕" if kind == "MACHINE_CALCULATION" else "〔含系统计算〕") + clean.strip()
        if cell and kind == "ORIGINAL_OBSERVATION" and "制造" in cell["field_header"]:
            clean = clean.replace("无缺陷", "无预置缺陷")
        if added and stripped.endswith(("；", ";")) and clean.strip()[-1:] != stripped[-1:]:
            clean = clean.strip() + stripped[-1]
        return (" " if atom[:1].isspace() else "") + clean.strip() + (" " if atom[-1:].isspace() else "")

    def han_scalar_row(cells, row_id, field, operands, inputs):
        ref_idx = len(cells) - 2
        source = cells[ref_idx].strip()
        note = cells[3].strip() if ref_idx == 4 else ""
        has_source = bool(_ROW_REFERENCES.fullmatch(source))
        basis = [inputs[operand] for operand in operands if operand in inputs]
        from_operands = (not has_source and bool(operands) and len(basis) == len(operands)
                         and source in _CALCULATION_SOURCE_CELL and
                         bool(_TABLE_CALCULATED.fullmatch(note) or _TABLE_CALCULATED.fullmatch(source)))
        citation = source if has_source else ""
        if from_operands:
            # Require shared evidence for both operands, not a union of unrelated references.
            citation = " ".join(sorted(set.intersection(*(item["citations"] for item in basis))))
        error = ""
        if field != "specimen_id" and "specimen_id" not in inputs:
            error = "STRESS_SPECIMEN_SCOPE_UNRESOLVED"
        elif ((operands and note and not _TABLE_CALCULATED.fullmatch(note)) or
              (not operands and note and not _TABLE_REPORTED.fullmatch(note))):
            error = "TABLE_VALUE_PROVENANCE_CONFLICT"
        elif not has_source and source and (not operands or source not in _CALCULATION_SOURCE_CELL):
            error = "TABLE_SOURCE_CELL_AMBIGUOUS"
        binding = {
            "source_cell_id": f"{row_id}C{ref_idx}" if has_source else None,
            "specimen_cell_id": inputs.get("specimen_id", {}).get("cell_id"),
            "operand_cell_ids": [item["cell_id"] for item in basis] if from_operands else [],
            "model_expression_displayed": False,
        }
        return {"check": lambda value, refs: han_table_scalar(value, field, bool(operands), refs),
                "kind": "MACHINE_CALCULATION" if operands else "ORIGINAL_OBSERVATION",
                "citation": citation, "error": error, "binding": binding}

    def li_fact_row(cells, row_id, row_type):
        title = cells[1].strip()
        source = cells[4].strip()
        has_source = bool(_ROW_REFERENCES.fullmatch(source))
        content, provenance = (cell.strip() for cell in cells[2:4])
        return {
            "check": lambda _, refs: check_li_table(title, content, provenance, refs),
            "display": title,
            "kind": ("AUTHOR_INTERPRETATION_OR_REPORT" if row_type in {"result", "self_heating_overclaim"}
                     else "ORIGINAL_OBSERVATION"),
            "citation": source if has_source else "",
            "error": "TABLE_SOURCE_CELL_AMBIGUOUS" if source and not has_source else "",
            "binding": {"subject_cell_id": f"{row_id}C1", "content_cell_id": f"{row_id}C2",
                        "source_cell_id": f"{row_id}C4" if has_source else None},
        }

    rendered = []
    position = 0
    table = None
    has_han_row = han_table_scalar("121", "specimen_id", False, rows)[0] == ""
    has_li_evidence = any(row.get("paper_id") == LI_PAPER and row.get("structured_binding_verified") for row in rows)
    han_inputs = {}
    han_scope_declared = False
    for line in raw.splitlines(keepends=True):
        text = line.rstrip("\r\n")
        separator = line[len(text):]
        if text.lstrip().startswith("|") and text.rstrip().endswith("|"):
            cells = re.split(r"(?<!\\)\|", text)
            divider = _DECORATION.fullmatch(text.lstrip())
            if table is None or divider:
                if table is None:
                    index = len(tables)+1
                    table = {"table_id": f"T{index}", "columns": [
                        {"column_id": f"T{index}C{i}", "header": value.strip()}
                        for i, value in enumerate(cells[1:-1])], "rows": [], "merged_cells": []}
                    tables.append(table)
                if not divider and re.search(r"S[1-9]\d*[^|]{0,25}(?:p[.]?\s*\d|页)", text, re.I):
                    checked_header = validate(text, position)
                    rendered.append((checked_header if "|" in checked_header else "| " + checked_header +
                                     " |" + " — |" * (len(cells)-3)) + separator)
                else:
                    rendered.append(line)
                position += len(line)
                continue
            previous = table["rows"][-1] if table["rows"] else None
            row_id = f'{table["table_id"]}R{len(table["rows"])+1}'
            row_title = cells[1].strip()
            row = {"row_id": row_id, "label": row_title, "cells": []}
            table["rows"].append(row)
            cursor, new_cells = position, [cells[0]]
            earlier_table_groups = tuple(group for older in table["rows"][:-1]
                                         for group in table_groups(older["label"]))
            scalar_field, operands, displayed_title = han_table_field(row_title) if has_han_row else (None, (), row_title)
            headers = [column["header"] for column in table["columns"]]
            han_schema = (len(cells) == len(headers) + 2 and len(headers) in {3, 4}
                          and headers[0] in {"项目", "字段", "指标"}
                          and headers[1] in {"值", "数值", "数值/状态", "数值/内容", "数值或状态"}
                          and headers[-1] in {"来源", "引用", "出处", "原文来源"}
                          and (len(headers) == 3 or headers[2] in {"性质", "类型", "证据类型", "归属"}))
            if han_schema and scalar_field == "specimen_id":
                han_inputs.clear()
                han_scope_declared = han_scope_declared or bool(re.match(r"\s*121(?!\d)", cells[2]))
            if han_scope_declared and not scalar_field and re.search(
                    r"(?:试件|试样|样品|specimen|sample)\s*(?:编号|号)?\s*[:：#]?\s*\d+", row_title, re.I):
                han_inputs.clear()
            scalar = (han_scalar_row(cells, row_id, scalar_field, operands, han_inputs)
                      if han_scope_declared and han_schema and scalar_field else None)
            li_type = (li_table_row_type(row_title) if has_li_evidence and len(cells) == 6 and len(headers) == 4
                       and headers[:2] == ["项目", "内容"] and headers[2] in {"类型", "性质", "证据类型"}
                       and headers[3] == "来源" else None)
            li_fact = li_fact_row(cells, row_id, li_type) if li_type else None
            li_inline_schema = has_li_evidence and len(headers) >= 2 and len(cells) == len(headers) + 2
            li_fracture = li_inline_schema and li_inline_fracture_row(headers, row_title, cells[2])
            li_inline = li_inline_schema and not li_fracture and li_inline_runout_row(headers, row_title)
            li_observation = None
            scalar_claim = None
            for n, content in enumerate(cells[1:-1], 1):
                cursor += len(cells[n-1]) + 1
                column = table["columns"][n-1] if n <= len(table["columns"]) else {"column_id": f'C{n}', "header": ""}
                header, group_ids = column["header"], table_groups(row_title) or table_groups(column["header"])
                field = header if table_groups(row_title) else row_title
                cell = {**column, "cell_id": f"{row_id}C{n}", "row_id": row_id, "column_index": n,
                        "raw": content.strip(), "raw_offsets": [cursor, cursor+len(content)],
                        "group_ids": group_ids, "field_header": field}
                row["cells"].append(cell)
                if (li_inline or li_fracture) and n == 2:
                    check_observation = check_li_inline_fracture if li_fracture else check_li_inline_runout
                    basis = {
                        "check": lambda _, refs: check_observation(row_title, content, refs),
                        "kind": "ORIGINAL_OBSERVATION", "citation": "", "error": "", "keep_inline_citations": True,
                        "binding": {"subject_cell_id": f"{row_id}C1", "content_cell_id": cell["cell_id"]},
                    }
                    if li_fracture:
                        basis["supplemental"] = {"LI_FRACTURE_ROW_VALUES_ONLY": "SUPPORTS_ROW_VALUES"}
                        basis["requires_primary"] = "LI_FIGURE7_PANEL_MISSING"
                    before = len(audit)
                    new_cells.append(validate(content, cursor, cell=cell, scalar=basis))
                    if len(audit) == before or audit[-1]["status"] != "VERIFIED":
                        new_cells[1] = " 〔组别与数值未核实〕 "
                    elif li_inline:
                        li_observation = audit[-1]
                    continue
                if li_inline and n > 2:
                    cell_text = plain(normalize_citations(content))
                    prior_cell = previous["cells"][n-1] if previous and len(previous["cells"]) >= n else {}
                    from_above = bool(re.fullmatch(r"同上", cell_text))
                    interpretation = (prior_cell.get("li_annotation") if from_above
                                      else li_runout_annotation(header, cell_text))
                    if interpretation:
                        kind, label = interpretation
                        inherited = {"text": label, "cell_id": prior_cell["cell_id"]} if from_above else None
                        refs = " ".join(f'[{ref["source_id"]}]' for ref in (li_observation or {}).get("sources", ()))
                        basis = {
                            "check": lambda _, sources: check_li_inline_runout(row_title, cells[2], sources),
                            "kind": kind,
                            "citation": "" if re.search(r"(?<![A-Za-z0-9_])S\d+", content) else refs,
                            "error": "" if li_observation else "LI_ANNOTATION_REQUIRES_OBSERVATION",
                            "display": label, "show_citations": True,
                            "binding": {"observation_cell_id": f"{row_id}C2",
                                        "observation_claim_id": (li_observation or {}).get("claim_id"),
                                        "annotation_cell_id": cell["cell_id"]},
                        }
                        before = len(audit)
                        new_cells.append(validate(content, cursor, cell=cell, inherited=inherited, scalar=basis))
                        if len(audit) > before and audit[-1]["status"] == "VERIFIED":
                            cell["li_annotation"] = interpretation
                        continue
                if li_fact:
                    if n == 1:
                        before = len(audit)
                        new_cells.append(validate(content, cursor, cell=cell, scalar=li_fact))
                        if len(audit) > before:
                            scalar_claim = audit[-1]
                    elif not scalar_claim or scalar_claim["status"] != "VERIFIED":
                        new_cells.append(" — ")
                    elif n == len(headers):
                        refs = " ".join(f'[{ref["source_id"]}]' for ref in scalar_claim["sources"])
                        new_cells.append(f" {refs} ")
                    else:
                        new_cells.append(content)
                    if n > 1 and scalar_claim:
                        cell["supports_claim_id"] = scalar_claim["claim_id"]
                    continue
                if scalar and n == 1:
                    new_cells.append(f" {displayed_title.rstrip()} ")
                    continue
                if scalar and n == 2:
                    before = len(audit)
                    new_cells.append(validate(content, cursor, cell=cell, scalar=scalar))
                    if len(audit) > before:
                        scalar_claim = audit[-1]
                        if scalar_claim["status"] == "VERIFIED" and not operands:
                            han_inputs[scalar_field] = {
                                "cell_id": cell["cell_id"],
                                "citations": {f'[{ref["source_id"]}；页码：{ref["physical_page"]}]'
                                              for ref in scalar_claim["sources"]},
                            }
                        elif not operands:
                            han_inputs.pop(scalar_field, None)
                    continue
                if scalar and n > 2:
                    if not scalar_claim or scalar_claim["status"] != "VERIFIED":
                        new_cells.append(" — ")
                    elif n == len(headers):
                        refs = " ".join(f'[{ref["source_id"]}]' for ref in scalar_claim["sources"])
                        new_cells.append(f" {refs} ")
                    else:
                        new_cells.append(" 系统计算 " if operands else " 原文表值 ")
                    if scalar_claim:
                        cell["supports_claim_id"] = scalar_claim["claim_id"]
                    continue
                if n == 1 and not re.search(r"S\d", content):
                    new_cells.append(content)
                    continue
                pointer = _CELL_POINTER.fullmatch(plain(normalize_citations(content)))
                left = row["cells"][:-1]
                antecedent = None
                if pointer:
                    direction = pointer[1].upper()
                    if direction == "左" and n > 2:
                        antecedent = left[-1]
                    elif direction == "上" and previous and n <= len(previous["cells"]):
                        antecedent = previous["cells"][n-1]
                    elif direction in {"HC", "HU", "DU"}:
                        antecedent = next((v for v in reversed(left) if tuple(v["group_ids"]) == (direction,)), None)
                inherited = ({"text": antecedent["resolved_text"], "cell_id": antecedent["cell_id"]}
                             if antecedent and antecedent.get("resolved_text") else None)
                stress_context = next((v["resolved_text"] for v in left if "加载" in v["field_header"]
                                       and v.get("resolved_text")), "")
                before = len(audit)
                pieces = [validate(value, cursor+start, cell=cell, inherited=inherited, stress_context=stress_context,
                                   earlier_table_groups=earlier_table_groups)
                          for start, _, value in _atoms(content)]
                if len(audit) > before and all(claim["status"] == "VERIFIED" and
                        claim["evidence_kind"] == "ORIGINAL_OBSERVATION" for claim in audit[before:]):
                    cell["resolved_text"] = inherited["text"] if inherited else plain(normalize_citations(content)).rstrip("。;；")
                new_cells.append("".join(pieces))
            rendered.append("|".join([*new_cells, cells[-1]]) + separator)
        else:
            table = None
            han_inputs.clear()
            han_scope_declared = False
            if _DECORATION.fullmatch(text) or not text.strip():
                rendered.append(line)
            else:
                rendered.append("".join(validate(value, position+start) for start, _, value in _atoms(text)) + separator)
        position += len(line)
    return {"answer": "".join(rendered), "claims": audit, "used": used, "tables": tables,
            "withdrawn": sum(a["status"] == "WITHDRAWN" for a in audit)}


_REASON_LABELS = {'EXPLICIT_PDF_PAGE_SOURCE_MISMATCH': '引用所写物理页与来源绑定不一致', 'UNKNOWN_OR_UNBOUND_REQUEST_SOURCE': '本次检索未绑定该来源', 'SOURCE_IDENTITY_MISSING': '原件身份不完整', 'PDF_IDENTITY_MISMATCH': '原 PDF SHA 校验失败', 'PDF_PHYSICAL_PAGE_UNAVAILABLE': '原 PDF 物理页不可用', 'REPORTED_VALUE_OR_UNIT_NOT_SUPPORTED': '所引原文没有支持该值或单位', 'FREQUENCY_NOT_SUPPORTED_BY_BOUND_PAGE': '所引原文未确认该频率', 'NO_BOUND_EVIDENCE': '断言缺少直接关联引用', 'SEMANTIC_SUPPORT_NOT_ESTABLISHED': '所引原文未建立断言的语义支持', 'CLAIM_CONCEPT_NOT_SUPPORTED_BY_BOUND_PAGE': '所引原文只支持部分主张', 'RESIDUAL_STRESS_CHANGE_NOT_MEASURED': '残余应力变化无直接测量证据', 'CENSORED_RECORD_AS_EXACT_LIFETIME': '未断下界不能作为精确断裂寿命',
                  'TYPED_GROUP_CELL_CONTRADICTION': '原页表格或图面不支持该实验组的字段、数值或单位',
                  'CITED_PAGE_LACKS_GROUP_FIELD': '引文物理页没有该实验组字段的绑定依据',
                  'AUTHOR_QUALIFIER_REQUIRED': '原文使用作者推测语气，结论需保留限定',
                  'GROUP_POOLING_ASSUMPTION_UNSUPPORTED': '共同材料与应力比不足以支持忽略组间条件和删失后合并拟合',
                  'STRESS_SPECIMEN_SCOPE_UNRESOLVED': '应力断言未唯一绑定到试件 121',
                  'STRESS_TABLE_ROW_NOT_BOUND': '所引来源未核验表 2 的试件 121 应力行',
                  'STRESS_VALUE_OR_UNIT_MISMATCH': '应力值、单位或算式与所引试件行不一致',
                  'STRESS_CALCULATION_ATTRIBUTED_TO_PAPER': '该值由原文数据计算得出，原文表格未直接给出',
                  'HAN_REPORTED_CELL_MISMATCH': '数值与表 2 中试件 121 的对应列不一致',
                  'TABLE_VALUE_PROVENANCE_CONFLICT': '表格对数值性质的标注与原文或计算关系冲突',
                  'TABLE_SOURCE_CELL_AMBIGUOUS': '同一行的来源列无法解析为明确引用',
                  'ENDPOINT_EQUIVALENCE_UNSUPPORTED': '试验停机判据或未断下界属于不同的终点类型',
                  'UNPROVEN_CENSORING_BIAS_DIRECTION': '所引记录缺少确定本数据拟合偏差方向的证据',
                  'RUNOUT_AS_OBSERVED_FRACTURE': '原文标记该记录终止时试件仍未断裂',
                  'RUNOUT_GROUP_MISMATCH': '表内右删失记录属于 HU 组，所引页不支持该组别',
                  'RUNOUT_STRESS_CYCLE_PAIR_MISMATCH': '应力幅与未断周次没有对应于原表同一条记录',
                  'LI_TABLE_ROW_MISMATCH': '所引页未支持 Li 实验中这一行的组别、数值或出处',
                  'LI_ANNOTATION_REQUIRES_OBSERVATION': '该行需先核验带星号的未断观测才能保留相应解释',
                  'LI_STAR_AS_EXACT_FAILURE': '原表星号表示试样停试时仍未断，不能作为精确断裂寿命',
                  'LI_LIFE_TREND_REQUIRES_STRESS_SCOPE': '作者只在相对较低应力幅下报告超声组寿命更长',
                  'LI_SELF_HEATING_SCOPE_OVERCLAIM': '原文将较低应力幅下自热可忽略表述为作者推测，未建立含550 MPa的确定阈值',
                  'EP_INCREASE_MISSTATED_AS_RATIO': '原文报告平均寿命约高250%，其含义不是基线的250%',
                  'LI_FIGURE7_SPECIMEN_MISMATCH': '图 7 没有支持该组别、应力、周次与起裂位置的组合',
                  'LI_FIGURE7_PANEL_MISSING': '需引用图 7 的相符子图才能确认起裂位置',
                  'LI_HC_COOLING_NOT_REPORTED': '原方法只说明超声试验使用压缩冷空气',
                  'LI_KT_ALREADY_APPLIED': '原图的 HC 应力幅已包含应力集中修正 Kt=1.05',
                  'LI_FIGURE5_CURVE_ROLE_MISMATCH': '原图实线为 HC 拟合，虚线为 HU 与 DU 联合拟合',
                  'UNKNOWN_SCOPE_NOT_ESTABLISHED': '未报告的判断缺少已核原页和明确字段',
                  'UNRESOLVED_TABLE_CELL_INHERITANCE': '指定的单元格或继承依据未核实',
                  'ZANG_HCF_RATIO_STRESS_MISMATCH': '寿命比值必须匹配原结果的名义最大应力',
                  'ZANG_HCF_RATIO_GROUP_DIRECTION_MISMATCH': '寿命比值必须明确为 HCF-B 相对于 HCF-A',
                  'ZANG_HCF_RATIO_ENDPOINT_MISMATCH': '原文比值是平均疲劳总寿命，不能移用于萌生、扩展或中位寿命',
                  'ZANG_HCF_RATIO_RESULT_NOT_BOUND': '寿命比值需引用原文结果页',
                  'ZANG_RELIABILITY_RESULT_NOT_BOUND': '可靠性判断需引用相应疲劳总寿命或裂纹扩展结果页',
                  'ZANG_RELIABILITY_STATISTICAL_TEST_NOT_SUPPORTED': '原文该结论不支持所称可靠性显著性检验',
                  'ZANG_RELIABILITY_DIRECTION_OR_QUALIFIER_MISMATCH': '原文对可靠性的限定不能写成可靠性提高、离散消失或绝对无变化',
                  'ZANG_RELIABILITY_QUALIFIER_NOT_ESTABLISHED': '原文未支持该可靠性表述',
                  'ZANG_RELIABILITY_COMPARATOR_NOT_BOUND': '原文未支持该可靠性对照方向或比较范围',
                  'BATCH_EFFECT_NOT_SUPPORTED': '原文没有给出批次混杂的证据',
                  'UNKNOWN_IS_NOT_CONTRADICTORY_EVIDENCE': '未确认字段不足以构成记录冲突',
                  'STOP_CRITERION_CLASSIFIED_AS_OBSERVATION': '预设停试判据的证据类型标注不准确',
                  'OBSERVATION_CLASSIFIED_AS_EXPLANATION': '实验观察与作者解释需要分别标注',
                  'GEOMETRY_DIFFERS_ONLY_FOR_SOME_PAIRS': '只有部分组对的试件几何不同',
                  'FREQUENCY_DIFFERS_ONLY_FOR_SOME_PAIRS': '只有部分组对的加载频率不同',
                  'SAME_PROFILE_DOES_NOT_ESTABLISH_SAME_DIMENSIONS': '原图所列最小直径和过渡半径存在组间差异',
                  'HC_COOLING_COMPARISON_UNVERIFIED': '超声组使用压缩冷空气，所核 HC 方法未说明冷却',
                  'ONLY_KNOWN_DIFFERENCES_ESTABLISHED': '组对比较限于已核原文条件'}

def reason_label(code):
    return _REASON_LABELS.get(code, "来源或条件不满足核验要求（" + code + "）")
