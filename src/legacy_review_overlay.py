"""Isolated full-review receipts over one immutable corpus snapshot."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _verified(filename, digest):
    payload = Path(filename).read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError('REVIEW_OVERLAY_SHA_MISMATCH')
    report = json.loads(payload)
    if report['schema'] != 'tfc-legacy-review-overlay-1':
        raise ValueError('REVIEW_OVERLAY_SCHEMA_MISMATCH')
    return report


def apply_to_papers(papers, snapshot):
    filename = os.environ.get('TFC_LEGACY_REVIEW_OVERLAY')
    if not filename:
        return
    report = _verified(filename, os.environ['TFC_LEGACY_REVIEW_OVERLAY_SHA256'])
    if report['snapshot'] != snapshot:
        raise ValueError('REVIEW_OVERLAY_SNAPSHOT_MISMATCH')
    for pid, result in report['modern_review'].items():
        paper = papers.get(pid)
        if not (paper and paper.get('legacy_read_complete')
                and any(v['sha256'] == result['pdf_sha256'] for v in paper.get('versions', []))):
            raise ValueError('REVIEW_OVERLAY_PDF_BINDING_MISMATCH')
        papers[pid] = {**paper, 'modern_review_complete': True, 'legacy_read_complete': False,
                       'reading_status': 'READ_COMPLETED'}
