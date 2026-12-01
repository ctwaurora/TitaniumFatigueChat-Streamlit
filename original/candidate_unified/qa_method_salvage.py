"""Conservative paragraph-level salvage of a model answer with method errors."""
from __future__ import annotations
import re


ACCEPTED_METHOD_STATUS = {
    "PAGE_BOUND_DIRECT_METHOD",
    "PAGE_BOUND_METHOD_DIRECTNESS_UNASSESSED",
}


def remove_unverified_method_paragraphs(answer: str, audit: list[dict]) -> dict:
    """Remove failed prose paragraphs or failed rows of a well-formed table.

    A table row is an independent presentation unit with its own citations.
    Removing one row never reassigns a source or certifies adjacent rows.
    Malformed/mixed table blocks keep the conservative paragraph fallback.
    """
    blocked = [row for row in audit if row.get("status") not in ACCEPTED_METHOD_STATUS]
    if not blocked:
        return {"answer": answer, "removed_paragraphs": 0, "removed_table_rows": 0, "blocked": []}

    kept = []
    removed = 0;removed_rows=0
    for paragraph in answer.split("\n\n"):
        if any(row.get("claim") and row["claim"] in paragraph for row in blocked):
            lines=paragraph.splitlines()
            cells=lambda line:line.strip().strip('|').split('|')
            table=(len(lines)>=3 and all(line.strip().startswith('|') and line.strip().endswith('|') for line in lines)
                   and len(cells(lines[0]))>=2
                   and all(re.fullmatch(r'\s*:?-{3,}:?\s*',cell) for cell in cells(lines[1]))
                   and all(len(cells(line))==len(cells(lines[0])) for line in lines[1:]))
            header_blocked=table and any(item.get('claim') and item['claim'] in '\n'.join(lines[:2]) for item in blocked)
            if table and not header_blocked:
                body=[line for line in lines[2:] if not any(item.get('claim') and item['claim'] in line for item in blocked)]
                row_removals=len(lines)-2-len(body)
                if row_removals:
                    removed_rows+=row_removals
                    if body:kept.append('\n'.join(lines[:2]+body))
                    else:removed+=1
                    continue
            removed += 1
        else:
            kept.append(paragraph)
    # A deleted complete table/prose section must not leave a bare heading.
    heading=lambda text:bool(re.fullmatch(r'\s{0,3}#{1,6}\s+[^\n]+\s*',text))
    for index in range(len(kept)-1,-1,-1):
        if heading(kept[index]) and (index==len(kept)-1 or heading(kept[index+1])):
            kept.pop(index)
    if not (removed or removed_rows) or not "".join(kept).strip():
        return {"answer": "", "removed_paragraphs": removed, "removed_table_rows":removed_rows,"blocked": blocked}
    return {
        "answer": "\n\n".join(kept).strip(),
        "removed_paragraphs": removed,
        "removed_table_rows":removed_rows,
        "blocked": blocked,
    }


def salvage_and_validate(answer: str, rows: list[dict], *, guard=None) -> dict:
    """Recheck every retained citation after excluding unsupported methods."""
    from src.qa_citation_support import bind_claims
    from src.qa_generation import validate_citations
    from src.qa_method_guard import guard_model_answer
    from src.qa_source_scope import evidence_matrix

    guard = guard or guard_model_answer
    original = guard(answer, rows)
    pruned = remove_unverified_method_paragraphs(answer, original["audit"])
    if not pruned["answer"]:
        return {"status": "UNSAFE", "reason": "NO_SAFE_REMAINDER",
                "original_method_audit": original["audit"], **pruned}
    second = guard(pruned["answer"], rows)
    if second["failure"]:
        return {"status": "UNSAFE", "reason": second["failure"],
                "remaining_method_audit": second["audit"], **pruned}
    scopes = [item["scope"] for item in evidence_matrix(rows)["sources"]]
    binding = bind_claims(pruned["answer"], rows, scopes)
    checked = validate_citations(binding["answer"], rows, scopes)
    if binding["failure"] or checked["errors"]:
        return {"status": "UNSAFE", "reason": binding["failure"] or checked["errors"][0],
                "citation_warnings": binding["warnings"], **pruned}
    return {"status": "PARTIAL_SOURCE_GROUNDED", "answer": checked["answer"],
            "used": sorted(checked["used"]), "removed_paragraphs": pruned["removed_paragraphs"],
            "removed_table_rows":pruned['removed_table_rows'],
            "original_method_audit": original["audit"],
            "citation_warnings": binding["warnings"]}
