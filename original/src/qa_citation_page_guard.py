"""Check explicitly named PDF physical pages against this request's source IDs.

No source substitution, page inference, retrieval, or scientific certification.
Only bounded attached annotations and immediately attached PDF-page labels are
parsed. Printed pagination, table numbers and specimen labels are not PDF pages.
"""
from __future__ import annotations

import hashlib
import re

_SOURCE = re.compile(r'(?<![A-Za-z0-9_])(?P<bracket>\[)?(?P<sid>S[1-9]\d*)(?![A-Za-z0-9_])')
_PAGE = re.compile(
    r'(?:PDF\s*(?:(?:物理|physical)\s*)?|物理\s*)'
    r'(?:第\s*(?P<cn>\d+)\s*页|(?:页序|页码|页|page|p\.?)\s*[:：]?\s*(?P<number>\d+)(?![A-Za-z0-9_\-–—]))',re.I)
_SHORT_PAGE = r'(?:(?:p\.?|page)[ \t]*(?P<number>\d+)(?![A-Za-z0-9_\-–—])|第[ \t]*(?P<cn>\d+)[ \t]*页)'
_AFTER_SOURCE = r'^[ \t]*(?P<closing>\])?[ \t]*'
_ATTACHED = re.compile(_AFTER_SOURCE + r'(?:[（(](?P<note>[^\n|。!?（）()]{0,160})[）)]|'
    r'[，,；;:：]?[ \t]*(?:(?P<short>' + _SHORT_PAGE +
    r')|(?P<direct>(?:PDF|物理)[^\n|。!?（）()\]]{0,100})))',re.I)


def check_explicit_pdf_pages(answer, known):
    audit, errors = [], []
    for source in _SOURCE.finditer(answer):
        # Bare S1 may be a specimen code; do not turn it into a source token.
        prefix=answer[max(0,source.start()-24):source.start()]
        if not source['bracket'] and re.search(r'(?:试件|试样|样品|specimen|sample)(?:编号|号)?\s*$',prefix,re.I):
            continue
        attached=_ATTACHED.match(answer[source.end():source.end()+180])
        if not attached:
            continue
        if attached['short'] and source['bracket'] and not attached['closing']:
            # In-bracket shorthand is handled by citation normalization. This
            # check covers bare IDs and page labels outside an existing token.
            continue
        note=attached['note'] or attached['direct'] or ''
        short=attached if attached['short'] else re.fullmatch(
            r'(?:(?:table[ \t]*\d+|表[ \t]*\d+)[ \t]*[,，]?[ \t]*)?' + _SHORT_PAGE, note.strip(), re.I)
        pages=[short] if short else list(_PAGE.finditer(note))
        if not pages:
            continue
        original=answer[source.start():source.end()+attached.end()]
        sid=source['sid'];row=known.get(sid) or {}
        declared=[int(page['cn'] or page['number']) for page in pages]
        actual=row.get('page_number')
        reason=''
        if len(pages)!=1 or re.search(r'(?<![A-Za-z0-9_])S[1-9]\d*(?![A-Za-z0-9_])',note):
            reason='AMBIGUOUS_EXPLICIT_PDF_PAGE_BINDING'
        elif not row or not str(actual).isdigit() or int(actual)<1:
            reason='UNKNOWN_EXPLICIT_PDF_SOURCE'
        elif declared[0]!=int(actual):
            reason='EXPLICIT_PDF_PAGE_SOURCE_MISMATCH'
        record=dict(rule='REQUEST_SOURCE_EXPLICIT_PHYSICAL_PAGE',source=sid,
            original_citation=original,answer_offset=[source.start(),source.end()+attached.end()],
            original_sha256=hashlib.sha256(original.encode()).hexdigest(),
            declared_pdf_pages=declared,pdf_page=actual,paper_id=row.get('paper_id'),
            pdf_sha256=row.get('file_hash_sha256'),doc_id=row.get('doc_id'),
            status='EXPLICIT_PDF_PAGE_CONFLICT' if reason else 'EXPLICIT_PDF_PAGE_MATCHED',
            reason=reason,source_substitution_performed=False,scientific_correctness_certified=False)
        audit.append(record)
        if reason:errors.append(reason)
    return dict(audit=audit,errors=list(dict.fromkeys(errors)),
                failure=errors[0] if errors else '')
