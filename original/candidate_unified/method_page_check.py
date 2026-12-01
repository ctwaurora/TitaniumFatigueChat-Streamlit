"""Read-only, bounded physical-page completion for graph method mentions."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import time

from candidate_unified.method_mentions import loading_mentions
from candidate_unified.method_retrieval import HINTS, method_context
from src.pdf_storage import resolve_pdf_path


_INTRODUCTION = re.compile(
    r'(?mi)^\s*(?:1\s*[.]?\s*)?introduction\s*$|^\s*1\s*緒\s*言\s*$'
)


def page_section(text, offset, physical_page):
    """Identify only the unambiguous pre-introduction abstract region."""
    if physical_page == 1:
        introduction = _INTRODUCTION.search(text)
        if introduction and offset < introduction.start():
            return 'abstract'
    return 'unclassified'


def inspect_method_pages(adapter, source_rows, mode, *, max_pages=2,
                         max_mentions_per_page=6):
    """Return PDF-page context tied to graph anchors, not new graph relations."""
    if mode not in HINTS or not 1 <= max_pages <= 3 or not 1 <= max_mentions_per_page <= 8:
        raise ValueError('Invalid bounded method page check')
    if not source_rows or len(source_rows) > 3:
        raise ValueError('Expected one to three bounded graph source rows')
    paper_ids = {row['paper_id'] for row in source_rows}
    if len(paper_ids) != 1:
        raise ValueError('Method page check requires a single paper')
    start = time.perf_counter()
    pages = []
    seen = set()
    for row in source_rows:
        key = (row['pdf_sha256'], row['physical_page'])
        if key in seen or len(pages) >= max_pages:
            continue
        seen.add(key)
        source = adapter.sources[row['source_id']]
        if (source['paper_id'] != row['paper_id']
                or source['file_hash_sha256'] != row['pdf_sha256']
                or source['page_number'] != row['physical_page']):
            raise ValueError('Graph anchor provenance mismatch')
        record = {'paper_id': row['paper_id'], 'anchor_source_id': row['source_id'],
                  'pdf_sha256': row['pdf_sha256'],
                  'physical_page': row['physical_page']}
        path = resolve_pdf_path(source['source_pdf_path'], adapter.root)
        if not Path(path).is_file():
            pages.append({**record, 'status': 'LOCAL_PDF_MISSING', 'contexts': []})
            continue
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != row['pdf_sha256']:
            pages.append({**record, 'status': 'PDF_VERSION_MISMATCH', 'contexts': []})
            continue
        import fitz
        with fitz.open(path) as pdf:
            if not 1 <= row['physical_page'] <= len(pdf):
                pages.append({**record, 'status': 'PHYSICAL_PAGE_OUT_OF_RANGE',
                              'contexts': []})
                continue
            text = pdf[row['physical_page'] - 1].get_text()
        candidates = []
        for mention in loading_mentions(text):
            if mention['kind'] != mode:
                continue
            context_status, rank = method_context({
                'original_text': text,
                'section': page_section(text, mention['start'], row['physical_page']),
            }, mention)
            lo = max(0, mention['start'] - 190)
            hi = min(len(text), mention['end'] + 190)
            candidates.append((rank, mention['start'], {
                'phrase': mention['phrase'], 'context_status': context_status,
                'page_text_offset': mention['start'],
                'excerpt': text[lo:hi],
                'provenance_type': 'PDF_PAGE_CONTEXT_NOT_GRAPH_RELATION',
            }))
        contexts = [item for _, _, item in sorted(
            candidates, key=lambda part: (-part[0], part[1]))[:max_mentions_per_page]]
        pages.append({**record,
                      'status': 'PDF_PAGE_CONTEXT_FOUND' if contexts else 'NO_METHOD_PHRASE_ON_PAGE',
                      'contexts': contexts,
                      'mentions_on_page': len(candidates)})
    return {'mode': mode, 'paper_id': next(iter(paper_ids)), 'pages': pages,
            'elapsed_ms': round((time.perf_counter() - start) * 1000, 1),
            'scope': 'SHA_VERIFIED_PHYSICAL_PAGES; NO_GROUP_BINDING_OR_SCIENTIFIC_GOLD'}
