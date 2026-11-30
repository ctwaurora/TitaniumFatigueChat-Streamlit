"""Bind reported fatigue methods to the cited physical PDF page."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import unicodedata

import fitz


CITATION = re.compile(r"\[(S[1-9]\d*)(?:\s*[；;，,]\s*页码\s*[：:]\s*\d+)?\]")
METHODS = {
    "THREE_POINT_BENDING": (r"(?:三|3)\s*点\s*(?:弯曲|弯|加载|疲劳)", r"(?:three|3)[-\s]*point\s+(?:bending|flexur\w*|loading|fatigue)"),
    "FOUR_POINT_BENDING": (r"(?:四|4)\s*点\s*(?:弯曲|弯|加载|疲劳)", r"(?:four|4)[-\s]*point\s+(?:bending|flexur\w*|loading|fatigue)"),
    "ROTATING_BENDING": (r"旋转(?:梁|弯曲)疲劳|旋转弯曲", r"rotat\w*\s+(?:beam\s+fatigue|bending)"),
    "PLANE_BENDING": (r"平面弯曲", r"plane\s+bending"),
    "AXIAL": (r"轴向.{0,8}(?:加载|疲劳|拉压|试验|测试)", r"(?:uni)?axial\s+(?:loading|fatigue|test\w*)"),
    "STRESS_CONTROL": (r"应力控制", r"stress[-\s]*control(?:led)?\s+(?:fatigue|test\w*|loading)"),
    "STRAIN_CONTROL": (r"应变控制", r"strain[-\s]*control(?:led)?\s+(?:fatigue|test\w*|loading)"),
    "LOAD_CONTROL": (r"载荷控制", r"load[-\s]*control(?:led)?"),
    "AXIAL_TORSIONAL": (r"轴向.{0,8}扭转(?:复合|联合|加载|疲劳)?", r"axial[-\s–]*torsional\s+load\w*", r"axial and torsional load\w*"),
}
SOURCE_CLAIM = re.compile(r"试验|实验|加载|采用|该文|文中|研究|报告|测试|tests?|loading|conducted|performed", re.I)
PRIOR_WORK = re.compile(r"前报|前人|文献值|引用文献|previous|prior|earlier|et\s+al|\[\d+\]", re.I)
DIRECT_METHOD = re.compile(r"本研究|本文|本试验|all tests in this work|tests? (?:were|was) (?:conducted|performed)|fatigue tests? (?:were|was)|series of .{0,40}tests? was designed|試験.{0,12}(?:行|実施)", re.I)
MISSING_CONTEXT = re.compile(r"(?:本次|所给|提供的|检索|片段)[^。！？\n]{0,70}(?:未(?:报告|出现|找到|提供)|无法(?:核对|确认))|(?:未(?:报告|出现|找到|提供))[^。！？\n]{0,40}(?:片段|来源)|不能(?:补默认值|据此确认)", re.I)
POSITIVE_ASSERTION = re.compile(r"(?:采用|使用|加载(?:方式)?为|试验分(?:为|两类)|疲劳试验[:：])", re.I)
SOURCE_SPECIFIC = re.compile(r"该文|本文|本研究|作者|文中|报告|研究(?:表明|发现)|\bS\d+\b|"
                             r"\b(?:this study|these experiments|reported|conducted|performed)\b", re.I)
NEGATED_REPORT = re.compile(r"(?:未|没有|无法|不能)[^。！？；;\n]{0,35}(?:报告|证实|确认|确定|说明|显示|找到|核对)|(?:不等于|不能推断|不能证明)", re.I)


def method_terms(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", text).replace("−", "-")
    return {name for name, patterns in METHODS.items()
            if any(re.search(pattern, normalized, re.I) for pattern in patterns)}


def _bound_excerpt(row: dict, cache: dict) -> bool:
    sha, page, path_value = row.get("file_hash_sha256"), row.get("page_number"), row.get("source_pdf_path")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha) or not isinstance(page, int) or page < 1 or not isinstance(path_value, str):
        return False
    path = Path(path_value)
    if not path.is_absolute():
        return False
    key = (str(path), sha.casefold(), page)
    if key not in cache:
        try:
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha.casefold():
                cache[key] = None
            else:
                with fitz.open(path) as pdf:
                    cache[key] = pdf[page - 1].get_text() if page <= len(pdf) else None
        except (OSError, ValueError, RuntimeError, IndexError):
            cache[key] = None
    excerpt = row.get("context_excerpt")
    if not cache[key] or not isinstance(excerpt, str) or not excerpt.strip():
        return False
    source = "".join(cache[key].split())
    if row.get("structured_binding_verified") and row.get("method_quote_segments"):
        segments = row["method_quote_segments"]
        return ("\n\n".join(segments) == excerpt and all(
            segment.strip() and "".join(segment.split()) in source for segment in segments))
    return "".join(excerpt.split()) in source


def audit_method_claims(answer: str, rows: list[dict]) -> list[dict]:
    known = {row.get("citation_id"): row for row in rows}
    cache, findings = {}, []
    for clause in re.split(r"(?<=[。！？\n])", answer):
        citations = list(CITATION.finditer(clause))
        groups = []
        cursor = 0
        for citation in citations:
            if groups and not CITATION.sub("", clause[cursor:citation.start()]).strip():
                groups[-1][1].append(citation.group(1))
            else:
                groups.append((clause[cursor:citation.start()], [citation.group(1)]))
            cursor = citation.end()
        trailing = clause[cursor:]
        if trailing.strip():
            groups.append((trailing, []))
        if not citations:
            groups = [(clause, [])]
        for span, source_ids in groups:
            claim = span.strip()
            methods = method_terms(claim)
            negative = NEGATED_REPORT.search(claim)
            positive = POSITIVE_ASSERTION.search(claim)
            if (not methods or not SOURCE_CLAIM.search(claim)
                    or (negative and (not positive or negative.start() < positive.start()))
                    or (MISSING_CONTEXT.search(claim) and not positive)):
                continue
            if not source_ids:
                # Check attributed experimental methods. General definitions
                # have no PDF attribution to certify through this gate.
                if not SOURCE_SPECIFIC.search(claim) and not positive:
                    continue
                findings.append({"status": "METHOD_CLAIM_WITHOUT_SOURCE", "methods": sorted(methods), "claim": claim})
                continue
            bound = []
            for sid in source_ids:
                row = known.get(sid)
                item = {"citation_id": sid, "claim": claim, "methods": sorted(methods)}
                if row is None:
                    findings.append(dict(item, status="UNKNOWN_SOURCE"))
                    continue
                item.update(paper_id=row.get("paper_id"), pdf_sha256=row.get("file_hash_sha256"),
                            pdf_page=row.get("page_number"), doc_id=row.get("doc_id"))
                if not row.get("paper_id") or not _bound_excerpt(row, cache):
                    findings.append(dict(item, status="SOURCE_PAGE_BINDING_FAILED"))
                    continue
                bound.append((item, row))
            for method in methods:
                supporting = next(((item, row) for item, row in bound
                                   if method in method_terms(row["context_excerpt"])), None)
                if supporting is None:
                    if bound:
                        item, row = bound[0]
                        observed = method_terms(row["context_excerpt"])
                        findings.append(dict(item, status="CONTRADICTED_METHOD" if observed else "METHOD_NOT_IN_RETRIEVED_PAGE",
                                             methods=[method], source_methods=sorted(observed)))
                    continue
                item, row = supporting
                excerpt = row["context_excerpt"]
                matching = [line for line in re.split(r"(?<=[.!?。！？])\s+|\n", excerpt) if method in method_terms(line)]
                direct = any(DIRECT_METHOD.search(line) and not PRIOR_WORK.search(line) for line in matching)
                findings.append(dict(item, status="PAGE_BOUND_DIRECT_METHOD" if direct else "PAGE_BOUND_METHOD_DIRECTNESS_UNASSESSED",
                                     methods=[method], source_methods=sorted(method_terms(excerpt)),
                                     source_quote=matching[0][:400] if matching else ""))
    return findings


def guard_model_answer(answer: str, rows: list[dict]) -> dict:
    audit = audit_method_claims(answer, rows)
    blocked = [item for item in audit if item["status"] not in
               {"PAGE_BOUND_DIRECT_METHOD", "PAGE_BOUND_METHOD_DIRECTNESS_UNASSESSED"}]
    return {"accepted": not blocked, "audit": audit, "blocked": blocked,
            "failure": "METHOD_SOURCE_UNVERIFIED" if blocked else "",
            "public_answer": answer if not blocked else
            "本次回答包含未获所引论文原文支持的实验方法断言，不能作为可追溯结论。"
            "当前来源页未提供依据，并不表示论文没有报告该方法；请核对原始PDF方法页。"}
