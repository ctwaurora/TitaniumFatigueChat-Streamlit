"""Version-bound source permissions for the password-only mentor instance."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import re
from urllib.parse import urlsplit


def enabled():
    return os.environ.get('TFC_MENTOR_MODE') == '1'


@lru_cache(maxsize=1)
def _manifest():
    source = Path(os.environ['TFC_MENTOR_RIGHTS_FILE']).read_bytes()
    if hashlib.sha256(source).hexdigest() != os.environ['TFC_MENTOR_RIGHTS_SHA256']:
        raise ValueError('MENTOR_RIGHTS_MANIFEST_SHA_MISMATCH')
    manifest = json.loads(source)
    if manifest['schema'] != 'tfc-rights-scoped-metadata-2':
        raise ValueError('MENTOR_RIGHTS_MANIFEST_SCHEMA_MISMATCH')
    return manifest


@lru_cache(maxsize=1)
def policy():
    manifest = _manifest()
    rows = {row['paper_id']: row for row in manifest['documents']}
    if len(rows) != len(manifest['documents']) or len(rows) != manifest['paper_count']:
        raise ValueError('MENTOR_RIGHTS_MANIFEST_MEMBERSHIP_MISMATCH')
    for row in rows.values():
        full_text = row['rights_class'] in {'SHAREABLE_CC_BY', 'SHAREABLE_PUBLIC_USE'}
        pdf = full_text or row['rights_class'] == 'SHAREABLE_CONDITIONAL_PDF'
        location = urlsplit(row.get('source_url') or '')
        if (not re.fullmatch('[a-f0-9]{64}',row['pdf_sha256'])
                or any(type(row.get(k)) is not bool for k in ('cloud_pdf','cloud_full_text'))
                or row['cloud_pdf'] != pdf or row['cloud_full_text'] != full_text
                or pdf and not row['license_notices']
                or row.get('source_url') and (location.scheme!='https' or not location.hostname or location.username)):
            raise ValueError('MENTOR_RIGHTS_ROW_INVALID')
    return rows


def excluded_additions():
    return _manifest().get('excluded_additions', [])


def permits(paper_id, digest, *, pdf=False):
    if not enabled():
        return True
    row = policy().get(paper_id) or {}
    return bool(digest and row.get('pdf_sha256') == digest and row.get('license_notices')
                and row.get('cloud_pdf' if pdf else 'cloud_full_text') is True)


def permits_row(row):
    return permits(row.get('paper_id') or row.get('canonical_paper_id'),
                   row.get('file_hash_sha256') or row.get('source_hash') or row.get('pdf_sha256'))


def permitted_formulas(formulas, base_dir):
    from candidate_unified.library_view import published_pdf_path
    from src.read_completed_context import _qa_page_bound

    paths = {}
    allowed = []
    for row in formulas:
        pid = row['paper_id']
        digest = (policy().get(pid) or {}).get('pdf_sha256')
        if not permits(pid, digest):
            continue
        if pid not in paths:
            try:
                paths[pid] = published_pdf_path(base_dir, pid, digest)
            except (KeyError, ValueError, OSError):
                paths[pid] = None
        context = row.get('context_before_after')
        if paths[pid] and context and _qa_page_bound(str(paths[pid]), row['page_number'], context):
            allowed.append(row)
    return allowed
