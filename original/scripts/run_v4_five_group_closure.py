"""One bounded V4 cache-window experiment-attribution check for five frozen papers.

This does not alter source Evidence, Formal state, RAG, or the frozen V3 verdict.
DeepSeek nominates a link; deterministic anchors and the V4.1 gate decide whether
the selected group/condition/result is actually source-aligned.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.formal_gate_semantics_v4 import RULE_VERSION, assemble_claim_window, norm
from scripts.run_full_source_reader import parse_json_answer
from src.deepseek_client import DeepSeekClient, DeepSeekRequestError


COHORT = ROOT / "outputs/FORMAL_GATE_REMEDIATION_V3_FIRST_50"
OUT = ROOT / "outputs/FORMAL_GATE_V4_FIVE_GROUP_CLOSURE"
INCOMING = ROOT / "paper/incoming/expansion_1000/oa_pilot_20260925"
FIVE = (
    "GAP-6C448C535974ACF2", "GAP-3A2B4D04CC237D6D",
    "GAP-245A91763EA214B0", "OAI-C2A3513A6BCBDF38",
    "GAP-19A0B423947537ED",
)
FATIGUE = re.compile(r"fatigue|crack|cycles|life|stress|fractur|疲劳", re.I)
METHOD = re.compile(r"test|specimen|stress|temperature|treat|heat|microstructure|surface|weld|ratio|load", re.I)
TEMPERATURE = re.compile(r"(?<!\d)([-+]?\d+(?:\.\d+)?)\s*[°º◦]\s*C\b|(?<!\d)([-+]?\d+(?:\.\d+)?)\s*K\b", re.I)
RATIO = re.compile(r"\bR\s*[=:]\s*(-?\d+(?:\.\d+)?)\b", re.I)


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def save(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def context(page: str, quote: str, radius: int = 240) -> str:
    # Exact bytes in the cache are preferred; do not reconstruct a passage.
    at = page.casefold().find(quote.casefold())
    if at < 0:
        return quote if norm(quote) in norm(page) else ""
    return page[max(0, at-radius):min(len(page), at+len(quote)+radius)]


def condition_fields(source: str, cached: dict) -> dict:
    found = {}
    for key, value in (cached or {}).items():
        if value and norm(value) in norm(source):
            found[key] = value
    temperature = TEMPERATURE.search(source)
    if temperature:
        found.setdefault("temperature", temperature.group(0))
    ratio = RATIO.search(source)
    if ratio:
        found.setdefault("stress_ratio_R", ratio.group(1))
    return found


def prepare(candidate_id: str, *, required_method_fact_id: str = "") -> dict:
    directory = INCOMING / candidate_id
    paper_id = "PAPER_" + candidate_id.split("-", 1)[1]
    decision_path = COHORT / "model_decisions" / f"{candidate_id}.json"
    decision = read(decision_path).get("decision") if decision_path.is_file() else {}
    cache = read(directory / "cached_condition_bundles_v2.json")
    pages_path = directory / "isolated_evidence_workspace/data/deep_read" / paper_id / "page_records.jsonl"
    pages = {int(row["page_number"]): str(row.get("raw_text") or row.get("cleaned_text") or "")
             for row in jsonl(pages_path)}
    evidence_path = directory / "isolated_evidence_workspace/data/evidence/trusted_evidence.csv"
    evidence = rows(evidence_path)
    evidence_by_id = {row["evidence_id"]: row for row in evidence}
    preferred = list(decision.get("condition_supported_evidence_ids") or [])
    preferred += [eid for eid in decision.get("supporting_evidence_ids") or [] if eid not in preferred]
    result_windows = []
    for evidence_id in preferred:
        row = evidence_by_id.get(evidence_id)
        if not row or not FATIGUE.search(str(row.get("original_text") or "")):
            continue
        page = int(float(row.get("page_number") or 0))
        quote = str(row.get("original_text") or "").strip()
        excerpt = context(pages.get(page, ""), quote)
        if not excerpt or len(quote) < 45:
            continue
        result_windows.append({"evidence_id": evidence_id, "page": page,
                               "section": row.get("section"), "quote": quote,
                               "source_context": excerpt})
        if len(result_windows) == 3:
            break
    methods = []
    for bundle in cache.get("bundles") or []:
        if bundle.get("role") != "method" or bundle.get("contiguous") is not True:
            continue
        quote = str(bundle.get("full_source_quote") or "").strip()
        if len(quote) < 45 or not METHOD.search(quote):
            continue
        page = int(bundle.get("pdf_page") or 0)
        excerpt = context(pages.get(page, ""), quote)
        if not excerpt:
            continue
        fields = condition_fields(excerpt, bundle.get("condition_fields") or {})
        if not fields:
            continue
        methods.append({"fact_id": str(bundle["fact_id"]), "page": page,
                        "section": bundle.get("section"), "quote": quote,
                        "source_context": excerpt, "condition_fields": fields})
    methods.sort(key=lambda item: (-len(item["condition_fields"]),
                                   not bool(FATIGUE.search(item["source_context"])),
                                   item["page"]))
    nominated = next((item for item in methods if item["fact_id"] == required_method_fact_id), None)
    methods = methods[:8]
    if nominated is not None and nominated not in methods:
        methods.append(nominated)  # Revalidate the frozen prior answer, never call the model again.
    return {"candidate_id": candidate_id, "document_id": paper_id,
            "pdf_sha256": cache["pdf_sha256"], "pages": pages,
            "result_windows": result_windows, "method_windows": methods,
            "evidence_by_id": evidence_by_id,
            "source_cache": str((directory / "cached_condition_bundles_v2.json").resolve()),
            "source_page_cache": str(pages_path.resolve()),
            "prior_decision": str(decision_path.resolve())}


def verify(prepared: dict, answer: dict) -> dict:
    base = {"candidate_id": prepared["candidate_id"], "document_id": prepared["document_id"],
            "rule_version": RULE_VERSION, "status": "UNRESOLVED", "reason": "",
            "model_resolved_ignored_as_gate": True, "pages_used": [], "model_calls": 1}
    result = next((row for row in prepared["result_windows"]
                   if row["evidence_id"] == answer.get("evidence_id")), None)
    method = next((row for row in prepared["method_windows"]
                   if row["fact_id"] == str(answer.get("method_fact_id") or "")), None)
    label = str(answer.get("source_group_label") or "").strip()
    if not result or not method or not label or answer.get("link_supported") is not True:
        base["reason"] = "MODEL_DID_NOT_NOMINATE_SUPPORTED_SOURCE_PAIR"
        return base
    if method["page"] == 1 and str(method.get("section") or "").casefold() == "unclassified":
        base["reason"] = "ABSTRACT_ONLY_METHOD_GROUP_NEEDS_METHODS_ANCHOR"
        return base
    if (method["page"] == result["page"] and
            norm(label) not in norm(method["quote"])):
        base["reason"] = "SAME_PAGE_CONTEXT_IS_NOT_GROUP_ATTRIBUTION_PROOF"
        return base
    if norm(label) not in norm(result["source_context"]) or norm(label) not in norm(method["source_context"]):
        base["reason"] = "GROUP_LABEL_NOT_IN_BOTH_SOURCE_ANCHORS"
        return base
    fields = {key: value for key, value in method["condition_fields"].items()
              if norm(value) in norm(method["source_context"])}
    labelled_temperature = TEMPERATURE.search(label)
    if labelled_temperature:
        source_temperature = TEMPERATURE.search(method["source_context"])
        if not source_temperature or norm(label) not in norm(method["source_context"]):
            base["reason"] = "GROUP_TEMPERATURE_NOT_IN_METHOD_SOURCE"
            return base
        recorded = str(fields.get("temperature") or "")
        if recorded and norm(recorded) != norm(label):
            base.update(status="ATTRIBUTION_CONFLICT", reason="GROUP_METHOD_TEMPERATURE_CONFLICT")
            return base
        fields["temperature"] = label
    if not fields:
        base["reason"] = "METHOD_CONDITION_NOT_SOURCE_EXPLICIT"
        return base
    internal = "EXP_" + hashlib.sha1((prepared["document_id"] + "|" + norm(label)).encode()).hexdigest()[:12].upper()
    result_bundle = {"fact_id": "RESULT_" + result["evidence_id"], "role": "result",
                     "pdf_sha256": prepared["pdf_sha256"], "pdf_page": result["page"],
                     "experiment_id": internal, "source_group_label": label,
                     "source_group_page": result["page"],
                     "source_group_quote": result["source_context"],
                     "evidence_ids": [result["evidence_id"]],
                     "full_source_quote": result["quote"]}
    method_bundle = {"fact_id": method["fact_id"], "role": "method",
                     "pdf_sha256": prepared["pdf_sha256"], "pdf_page": method["page"],
                     "experiment_id": internal, "source_group_label": label,
                     "source_group_page": method["page"],
                     "source_group_quote": method["source_context"],
                     "contiguous": True, "condition_fields": fields,
                     "full_source_quote": method["quote"]}
    claim = {"claim_id": "CLAIM_" + result["evidence_id"],
             "evidence_id": result["evidence_id"], "critical": True,
             "experiment_id": internal, "required_condition_fields": sorted(fields),
             # This is an extractive claim: the claim is the exact source quote.
             # It does not assert that every critical paper-level claim is covered.
             "independently_audited_support": norm(result["quote"]) in norm(
                 prepared["pages"].get(result["page"], ""))}
    proof = assemble_claim_window(claim, [prepared["evidence_by_id"][result["evidence_id"]]],
                                  [result_bundle, method_bundle], prepared["pages"], prepared["pdf_sha256"])
    base.update(status="GROUP_CONDITION_RESULT_SOURCE_ALIGNED" if proof["status"] == "SOURCE_ALIGNED"
                else proof["status"], reason=proof["reason"],
                experiment_id=internal, source_group_label=label,
                evidence_id=result["evidence_id"], method_fact_id=method["fact_id"],
                source_pages={"result": result["page"], "method": method["page"]},
                pages_used=proof["pages_used"], condition_fields=fields,
                source_quote_sha256={"result": hashlib.sha256(result["source_context"].encode()).hexdigest(),
                                     "method": hashlib.sha256(method["source_context"].encode()).hexdigest()},
                paper_formal_gate_pass=False)
    return base


def main() -> int:
    selected = {row["candidate_id"] for row in read(COHORT / "selected_50.json")}
    if not set(FIVE) <= selected:
        raise RuntimeError("FIVE_NOT_SUBSET_OF_FROZEN_FIRST_50")
    client = None
    results = []
    for candidate_id in FIVE:
        output = OUT / f"{candidate_id}.json"
        previous = read(output) if output.is_file() else {}
        required_method = str((previous.get("model_answer") or {}).get("method_fact_id") or "")
        prepared = prepare(candidate_id, required_method_fact_id=required_method)
        if output.is_file():
            if isinstance(previous.get("model_answer"), dict):
                rechecked = verify(prepared, previous["model_answer"])
                rechecked.update({key: value for key, value in previous.items()
                                  if key in {"prompt_sha256", "source_cache", "source_page_cache",
                                             "prior_decision", "model_answer"}})
                save(output, rechecked)
                results.append(rechecked)
            else:
                results.append(previous)
            continue
        if not prepared["result_windows"] or not prepared["method_windows"]:
            result = {"candidate_id": candidate_id, "document_id": prepared["document_id"],
                      "rule_version": RULE_VERSION, "status": "UNRESOLVED",
                      "reason": "BOUNDED_SOURCE_WINDOWS_UNAVAILABLE", "model_calls": 0}
            save(output, result)
            results.append(result)
            continue
        if client is None:
            client = DeepSeekClient()
        prompt = {"task": "Choose at most one explicitly supported same-experiment condition-result pair. "
                          "Group label must appear verbatim in BOTH quoted source contexts. "
                          "Do not infer from same paper/page/material. Do not guess figure values. "
                          "If no reliable pair, link_supported=false. Return JSON only: "
                          "{evidence_id,method_fact_id,source_group_label,link_supported,reason}.",
                  "document_id": prepared["document_id"],
                  "results": prepared["result_windows"],
                  "methods": prepared["method_windows"]}
        prompt_text = json.dumps(prompt, ensure_ascii=False)
        prompt_sha = hashlib.sha256(prompt_text.encode()).hexdigest()
        try:
            raw = client.chat([{"role": "system", "content": "You are a conservative scientific source-attribution checker. JSON only."},
                               {"role": "user", "content": prompt_text}],
                              temperature=0, max_tokens=450, timeout=75, max_retries=0)
            answer = parse_json_answer(raw)
            result = verify(prepared, answer)
            result["prompt_sha256"] = prompt_sha
            result["source_cache"] = prepared["source_cache"]
            result["source_page_cache"] = prepared["source_page_cache"]
            result["prior_decision"] = prepared["prior_decision"]
            result["model_answer"] = answer
        except DeepSeekRequestError as exc:
            result = {"candidate_id": candidate_id, "document_id": prepared["document_id"],
                      "rule_version": RULE_VERSION, "status": "MODEL_SERVICE_UNAVAILABLE",
                      "reason": exc.category, "model_calls": 1, "prompt_sha256": prompt_sha}
            save(output, result)
            results.append(result)
            break
        save(output, result)
        results.append(result)
    save(OUT / "summary.json", {"rule_version": RULE_VERSION, "papers": len(results),
                                "source_aligned_links": sum(r.get("status") == "GROUP_CONDITION_RESULT_SOURCE_ALIGNED" for r in results),
                                "model_calls": sum(int(r.get("model_calls") or 0) for r in results),
                                "whole_paper_rereads": 0,
                                "results": [{key: r.get(key) for key in ("candidate_id", "status", "reason", "pages_used")}
                                            for r in results]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
