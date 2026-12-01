"""Conservative, opt-in method/outcome pairing for one named specimen scope.

This grammar accepts only direct English prose with a natural group and scope
name in the specimen subject of both statements. It does not resolve tables,
pronouns, cross-sentence references, or infer missing experimental conditions.
Page text is injected; this module never opens a PDF or production database.
"""

import re
from collections.abc import Mapping


KINDS = {"measured_failure_life", "runout_lower_bound", "fitted_relation",
         "qualitative_observation"}
REQUIRED = ("paper_id", "pdf_sha", "source_id", "physical_page", "quote",
            "experiment_group_id", "specimen_scope_id", "test_role")
CLAUSE = re.compile(r"[.;\n]|\b(?:whereas|while|but)\b", re.I)
SUBJECT = re.compile(r"\b(?:[\w-]+\s+){0,8}(?:specimens?|samples?|coupons?)\b", re.I)
METHOD = re.compile(
    r"\b(?:fatigue\s+tests?|(?:stress|strain)[ -]controlled\s+fatigue\s+tests?)\s+"
    r"(?:were|was)\s+(?:conducted|performed|carried\s+out)\b|"
    r"\b(?:specimens?|samples?|coupons?)\s+(?:were|was)\s+"
    r"(?:fatigue\s+)?tested\s+(?:under|in|at|using)\b", re.I)
FATIGUE = re.compile(r"\b(?:fatigue|cycles?|runout|endurance)\b", re.I)
UNSUPPORTED = re.compile(
    r"\b(?:not|never|no\s+tests?|without\s+(?:fatigue\s+)?test(?:s|ing)?|"
    r"hypothetical(?:ly)?|"
    r"proposed|planned|expected|predicted|might|may|could|would|will|should|"
    r"previous|prior|earlier|published|other\s+stud(?:y|ies)|et\s+al)\b|"
    r"\b(?:reported|described)\s+by\s+(?!us\b|our\b)\w+", re.I)
PREPARATION = re.compile(r"\b(?:tensile|precondition(?:ing|ed)?|heat[ -]treat(?:ment|ed)?|"
                         r"anneal(?:ing|ed)?|prepared|preparation)\b", re.I)
TABLE = re.compile(r"[|\t]|\b(?:table|figure)\s+\d+\b", re.I)
COLLECTIVE = re.compile(r"\b(?:all|both|either|several|various|different)\b", re.I)
MULTIPLE = re.compile(r"\b(?:and|or|versus|vs\.?|compared\s+with)\b", re.I)
NUMBER = r"(?<![\w.])\d+(?:[,.]\d+)*(?:[eE][+-]?\d+)?(?![\w.])"
LIFE = re.compile(rf"(?P<value>{NUMBER})\s*(?P<unit>cycles?)\b", re.I)
NON_POINT = re.compile(r"\b(?:about|approximately|around|roughly|at\s+least|"
                       r"more\s+than|less\s+than|up\s+to|between)\b|"
                       r"[<>~≈]|\d\s*(?:-|–|—|to)\s*\d", re.I)
FAILURE = re.compile(r"\b(?:fail(?:ed|ure)?|fractur(?:ed|e)|fatigue\s+life|"
                     r"cycles?\s+to\s+failure)\b", re.I)
POINT_FAILURE = re.compile(r"\b(?:fail(?:ed|ure)?|fractur(?:ed|e)|"
                           r"cycles?\s+to\s+failure)\b", re.I)
RUNOUT = re.compile(r"\b(?:surviv(?:ed|al)|reached|achieved)\b.*"
                    r"\b(?:without\s+failure|runout)\b|"
                    r"\b(?:observed|achieved|reached)\s+(?:a\s+)?runout\b|"
                    r"\bwas\s+a\s+runout\b", re.I)
RUNOUT_DEFINITION = re.compile(r"\b(?:defined|criterion|threshold|cutoff|limit)\b", re.I)
FIT = re.compile(r"\b(?:fitted|fit\s+to|regression|Coffin[ -]Manson|Basquin)\b", re.I)
QUALITATIVE = re.compile(r"\b(?:longer|shorter|higher|lower|improved|reduced|"
                         r"increased|decreased)\b.*\b(?:fatigue\s+life|endurance|"
                         r"fatigue\s+resistance)\b", re.I)


def _token(text):
    return re.compile(r"(?<![\w-])" + re.escape(text.strip()) + r"(?![\w-])", re.I)


def _binding(record, loader):
    if any(not isinstance(record.get(key), str) or not record[key].strip()
           for key in REQUIRED if key != "physical_page") or (
            type(record.get("physical_page")) is not int or record["physical_page"] < 1):
        return None, "INVALID_EVIDENCE_IDENTITY"
    page = loader(record["pdf_sha"], record["physical_page"])
    if not isinstance(page, str):
        return None, "PAGE_TEXT_UNAVAILABLE"
    quote = record["quote"]
    start, end = record.get("quote_start"), record.get("quote_end")
    if start is None and end is None:
        if page.count(quote) != 1:
            return None, "QUOTE_MISSING_OR_AMBIGUOUS"
        start = page.index(quote)
        end = start + len(quote)
    elif (type(start) is not int or type(end) is not int or start < 0 or
          end != start + len(quote) or page[start:end] != quote):
        return None, "QUOTE_OFFSET_MISMATCH"
    return {**{key: record[key] for key in REQUIRED}, "quote_start": start,
            "quote_end": end}, None


def _subject_clause(binding, alias, scope):
    quote = binding["quote"]
    matches = []
    position = 0
    for boundary in CLAUSE.finditer(quote):
        matches.append((position, quote[position:boundary.start()]))
        position = boundary.end()
    matches.append((position, quote[position:]))
    qualifying = []
    for offset, clause in matches:
        for subject in SUBJECT.finditer(clause):
            if _token(alias).search(subject.group()) and _token(scope).search(subject.group()):
                qualifying.append((offset, clause, subject.group()))
    if len(qualifying) != 1:
        return None, "MISSING_OR_AMBIGUOUS_NATURAL_SPECIMEN_SUBJECT"
    offset, clause, subject = qualifying[0]
    if (TABLE.search(clause) or COLLECTIVE.search(clause) or
            len(list(SUBJECT.finditer(clause))) != 1 or
            MULTIPLE.search(subject) or UNSUPPORTED.search(clause)):
        return None, "AMBIGUOUS_OR_UNASSERTED_SCOPE"
    return (binding["quote_start"] + offset, clause), None


def pair_method_result(method, outcome, registered_group, page_text_loader):
    """Return one unverified pair proposal or explicit insufficiency reasons."""
    if (not all(isinstance(item, Mapping) for item in
                (method, outcome, registered_group)) or not callable(page_text_loader)):
        raise ValueError("INVALID_PAIR_INPUT")
    result = {"status": "insufficient_evidence", "reasons": [],
              "method_evidence": None, "outcome_evidence": None,
              "outcome_statement": outcome.get("quote"),
              "outcome_kind": outcome.get("outcome_kind"),
              "measured_life_value": None,
              "missing_conditions": ["material", "manufacturing_process", "heat_treatment",
                                     "surface_state", "loading_conditions", "life_definition"],
              "automatic_candidate": True, "independently_verified": False,
              "numeric_pooling_allowed": False}

    def reject(reason):
        result["reasons"].append(reason)
        return result

    for key, record in (("method_evidence", method), ("outcome_evidence", outcome)):
        binding, error = _binding(record, page_text_loader)
        if error:
            return reject(key.upper() + ":" + error)
        result[key] = binding
    if any(method[key] != outcome[key] for key in
           ("paper_id", "pdf_sha", "experiment_group_id", "specimen_scope_id")):
        return reject("CROSS_PAPER_VERSION_GROUP_OR_SPECIMEN_SCOPE")
    if any(registered_group.get(key) != method[key] for key in
           ("paper_id", "pdf_sha", "experiment_group_id")):
        return reject("REGISTRY_IDENTITY_MISMATCH")
    if method["test_role"] != "FATIGUE_METHOD" or outcome["test_role"] != "FATIGUE_OUTCOME":
        return reject("NON_FATIGUE_ROLE")
    if outcome.get("outcome_kind") not in KINDS:
        return reject("UNKNOWN_OUTCOME_KIND")
    alias = registered_group.get("label")
    aliases = registered_group.get("aliases", ())
    scope = registered_group.get("specimen_scope_label", method["specimen_scope_id"])
    if (not isinstance(alias, str) or not alias.strip() or
            not isinstance(scope, str) or not scope.strip() or
            not isinstance(aliases, (list, tuple)) or
            any(not isinstance(item, str) or not item.strip() for item in aliases)):
        return reject("INVALID_NATURAL_REGISTRY_LABEL")
    candidates = []
    seen_names = set()
    for name in (alias, *aliases):
        if name.casefold() in seen_names:
            continue
        seen_names.add(name.casefold())
        method_clause, method_error = _subject_clause(result["method_evidence"], name, scope)
        outcome_clause, outcome_error = _subject_clause(result["outcome_evidence"], name, scope)
        if not method_error and not outcome_error:
            candidates.append((name, method_clause, outcome_clause))
    if len(candidates) != 1:
        return reject("NATURAL_GROUP_AND_SCOPE_NOT_UNIQUE_IN_BOTH_QUOTES")
    name, (_, method_text), (outcome_offset, outcome_text) = candidates[0]
    if (not METHOD.search(method_text) or PREPARATION.search(method_text) or
            not FATIGUE.search(method_text)):
        return reject("CONDUCTED_FATIGUE_METHOD_NOT_ESTABLISHED")
    if PREPARATION.search(outcome_text):
        return reject("PREPARATION_OR_TENSILE_OUTCOME")
    kind = outcome["outcome_kind"]
    if kind == "measured_failure_life":
        lives = list(LIFE.finditer(outcome_text))
        if len(lives) != 1 or not FAILURE.search(outcome_text) or NON_POINT.search(outcome_text) or (
                RUNOUT.search(outcome_text) or FIT.search(outcome_text) or
                RUNOUT_DEFINITION.search(outcome_text)):
            return reject("POINT_FAILURE_LIFE_NOT_ESTABLISHED")
        span = lives[0].span("value")
        result["measured_life_value"] = {
            "literal": lives[0].group("value"), "unit": lives[0].group("unit"),
            "start": outcome_offset + span[0], "end": outcome_offset + span[1]}
    elif kind == "runout_lower_bound":
        if not RUNOUT.search(outcome_text) or RUNOUT_DEFINITION.search(outcome_text):
            return reject("OBSERVED_RUNOUT_NOT_ESTABLISHED")
    elif kind == "fitted_relation":
        if (not FIT.search(outcome_text) or POINT_FAILURE.search(outcome_text) or
                "=" not in outcome_text or not re.search(r"\d", outcome_text)):
            return reject("FITTED_RELATION_NOT_ESTABLISHED")
    elif not QUALITATIVE.search(outcome_text):
        return reject("QUALITATIVE_FATIGUE_OUTCOME_NOT_ESTABLISHED")
    result["status"] = "paired_candidate"
    result["natural_group_label"] = name
    return result
