"""Bounded display-format normalization; never infer scientific evidence.

Only request-bound source IDs with complete identity metadata can be rewritten.
Ranges are accepted only in a Markdown table header, for one paper/PDF version.
This deliberately leaves specimen ranges, wrong pages and unknown IDs untouched.
"""
from __future__ import annotations

import re


def _trusted(row):
    return bool(row and row.get('paper_id') and row.get('doc_id')
                and re.fullmatch(r'[0-9a-fA-F]{64}', str(row.get('file_hash_sha256') or ''))
                and str(row.get('page_number', '')).isdigit()
                and int(row['page_number']) > 0)


def normalize_explicit_source_format(answer, known):
    """Return text and auditable syntax-only changes, with no new IDs or pages."""
    audit = []

    def title_note(match):
        sid, label = match[1], match[2]
        if not _trusted(known.get(sid)):
            return match[0]
        result = f'[{sid}]〔来源说明（书目信息）：{sid} {label}；不构成实验结果支持〕'
        audit.append(dict(original=match[0], replacement=result, source_ids=[sid],
                          classification='EXPLICIT_BIBLIOGRAPHIC_LABEL',
                          scientific_support_certified=False))
        return result

    # Accept only these exact short labels, never an arbitrary attached string.
    answer = re.sub(r'\[(S[1-9]\d*)(标题|题名)\]', title_note, answer)
    lines = answer.splitlines(keepends=True)
    divider = re.compile(r'^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$')
    for index in range(len(lines) - 1):
        header = lines[index]
        if '|' not in header or not divider.fullmatch(lines[index + 1].strip()):
            continue

        def source_range(match):
            start, end = int(match[1]), int(match[2])
            if not (start < end and end - start < 16):
                return match[0]
            ids = [f'S{n}' for n in range(start, end + 1)]
            rows = [known.get(sid) for sid in ids]
            if not all(_trusted(row) for row in rows):
                return match[0]
            if len({(r['paper_id'], r['file_hash_sha256'].lower()) for r in rows}) != 1:
                return match[0]
            # A table header may itself name a specimen cohort. Do not reinterpret it.
            cell_start = header.rfind('|', 0, match.start()) + 1
            cell_end = header.find('|', match.end())
            cell = header[cell_start:cell_end if cell_end >= 0 else len(header)]
            if re.search(r'试件|试样|实验组|样品|specimen|sample|cohort|group', cell, re.I):
                return match[0]
            result = ''.join(f'[{sid}]' for sid in ids)
            audit.append(dict(original=match[0], replacement=result, source_ids=ids,
                              classification='SAME_PDF_TABLE_HEADER_SOURCE_RANGE',
                              paper_id=rows[0]['paper_id'], pdf_sha256=rows[0]['file_hash_sha256'],
                              scientific_support_certified=False))
            return result

        lines[index] = re.sub(r'\[S([1-9]\d*)\s*[-–—]\s*S([1-9]\d*)\]', source_range, header)
    return dict(answer=''.join(lines), audit=audit)
