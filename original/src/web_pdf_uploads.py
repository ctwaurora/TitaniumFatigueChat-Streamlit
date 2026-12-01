"""Persistent handoff from the library to the existing reader and publishers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from filelock import FileLock, Timeout

from src.local_state_io import atomic_write_json, publication_session
from src.pdf_storage import intake_dir, read_dir, store_acquired_pdf
from src.read_completed_rag import read, sha
from src.stage1_store import normalize_doi, normalize_title
from src.titanium_only_scope import POLICY

MAX_BYTES = 50 * 1024 * 1024
ALLOY = re.compile(
    r'titanium(?:[-\s]+based)?[-\s]+alloys?|titanium\s+aluminide|'
    r'\bti\s*[-−–]?\s*\d+(?:\.\d+)?\s*(?:al|nb|mo|zr|mn|v|sn|cr|fe|hf|ta)|'
    r'\b(?:Ti[-−– ]?(?:64|6242|6246|5553|21S)|TiAl|TiNb|NiTi|Nitinol)\b|'
    r'钛合金|\b(?:TC|TB|TA)\d{1,2}\b', re.I
)
RUNNABLE = {'WAITING', 'PARSING', 'READING', 'PUBLISHING'}


def directory(base):
    return Path(base) / 'data/tasks/web_pdf_uploads'


def tasks(base):
    return [read(path) for path in directory(base).glob('job-*.json')]


def _path(base, digest):
    return directory(base) / f'job-{digest}.json'


def _save(base, job, **fields):
    path = _path(base, job['sha256'])
    with FileLock(str(path) + '.lock', timeout=10):
        existing = read(path)
        job.update(duplicate_uploads=existing.get('duplicate_uploads', job.get('duplicate_uploads', 0)))
        job.update(fields, updated=time.time())
        atomic_write_json(path, job)


def _known(base):
    base = Path(base)
    registry = base / 'data/system/active_formal_registry.jsonl'
    with publication_session(base):
        formal = [json.loads(line) for line in registry.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        catalog = read(base / 'paper/library/CATALOG.json').get('documents', [])
        queue = read(base / 'data/read_completed_rag/incremental_queue.json')
    yield from formal
    yield from catalog
    yield from queue.values()


def submit(base, name, payload):
    """Commit the SHA-keyed task once; subsequent uploads return its existing receipt."""
    if not payload.startswith(b'%PDF-') or len(payload) > MAX_BYTES:
        raise ValueError('仅支持带有效 PDF 文件头且不超过 50 MiB 的文件。')
    digest = hashlib.sha256(payload).hexdigest()
    directory(base).mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory(base) / 'admit.lock'), timeout=15):
        prior = read(_path(base, digest))
        if prior:
            path = _path(base, digest)
            with FileLock(str(path) + '.lock', timeout=10):
                prior = read(path)
                prior['duplicate_uploads'] = prior.get('duplicate_uploads', 0) + 1
                atomic_write_json(path, prior)
                return prior
        existing = next((row for row in _known(base) if row.get('sha256') == digest), None)
        job = dict(sha256=digest, filename=Path(name).name, created=time.time(),
                   duplicate_uploads=int(existing is not None))
        if existing is not None:
            _save(base, job, status='DUPLICATE', paper_id=existing.get('document_id') or existing.get('paper_id'),
                  title=existing.get('title') or existing.get('canonical_title'), reason='相同 SHA 已登记')
            return job
        pid = 'PAPER_' + digest[:20].upper()
        path = store_acquired_pdf(Path(base), payload, {'candidate_id': pid})
        _save(base, job, status='WAITING', paper_id=pid, pdf_path=str(path))
        return job


def _scope_title(title):
    return ALLOY.search(title)


def verified_upload_scope(base, row):
    """Only a persisted upload identity with a source anchor can enter the reader."""
    job = read(_path(base, row['source_sha256']))
    proof = row.get('reading_scope_proof') or {}
    return bool(job.get('status') == 'READING' and job.get('paper_id') == row['paper_id']
                and job.get('title') == row['title'] and _scope_title(row['title'])
                and job.get('pdf_path') == row['local_pdf_path']
                and Path(row['local_pdf_path']).resolve().parent == intake_dir(base).resolve()
                and proof == job.get('scope_proof') and proof.get('policy') == POLICY
                and proof.get('pdf_sha256') == row['source_sha256'])


def _identify(base, job):
    from src.metadata_gate import fetch_crossref, pdf_front_matter

    pdf = Path(job['pdf_path'])
    if sha(pdf) != job['sha256']:
        raise ValueError('SOURCE_SHA_MISMATCH')
    front = pdf_front_matter(pdf, pages=1, include_layout=True)
    if not front['open_valid']:
        raise ValueError('PDF_OPEN_FAILED')
    embedded = front['embedded_title']
    lines = front['heading_lines']
    front_text = normalize_title(front['text'])

    def printed(candidate):
        value = normalize_title(candidate)
        return len(value) >= 20 and value in front_text

    # A publisher title must agree with the first page, not just an arbitrary DOI
    # printed in a bibliography or the uploader's filename.
    title, doi, metadata = '', '', {}
    for candidate in front['dois'][:2]:
        record = fetch_crossref(doi=candidate, timeout=8).get('metadata') or {}
        if normalize_doi(record.get('doi') or '') == candidate and printed(record.get('title') or ''):
            title, doi, metadata = record['title'], candidate, record
            break
    if not title and printed(embedded):
        title = embedded
        # A fallback DOI is only used when it is unique on the first page.
        doi = front['dois'][0] if len(front['dois']) == 1 else ''
    if not title and lines:
        # Some repositories preserve a generic PDF template title. Read the
        # prominent printed heading only when it is a single contiguous run.
        largest = max(size for _, size in lines)
        prominent = [index for index, (_, size) in enumerate(lines) if size >= largest * .95]
        if prominent == list(range(prominent[0], prominent[-1] + 1)):
            heading = ' '.join(lines[index][0] for index in prominent)
            if 24 <= len(heading) <= 300 and printed(heading):
                title = heading
                doi = front['dois'][0] if len(front['dois']) == 1 else ''
    if not title:
        raise ValueError('IDENTITY_NEEDS_TITLE_VERIFIABLE_ON_FIRST_PAGE')
    if not _scope_title(title):
        _save(base, job, status='HELD', title=title, doi=doi,
              reason='首页标题未能确认钛合金是研究对象，未交给 DeepSeek 或索引。')
        return False
    abstract = front['text'].split('References', 1)[0]
    anchor = _scope_title(abstract)
    if anchor is None:
        raise ValueError('ALLOY_ANCHOR_MISSING_FROM_FIRST_PAGE')

    identity_rows = list(_known(base))
    identity_rows.extend(other for other in tasks(base)
                         if other.get('sha256') != job['sha256'] and other.get('scope_proof'))
    for other in identity_rows:
        if other.get('sha256') == job['sha256']:
            continue
        other_doi = normalize_doi(other.get('doi') or '')
        other_title = normalize_title(other.get('canonical_title') or other.get('title') or '')
        if (doi and doi == other_doi) or (other_title and other_title == normalize_title(title)):
            _save(base, job, status='HELD', title=title, doi=doi,
                  reason='同一论文已有不同 SHA，需核验版本后才能使用。')
            return False

    quote = anchor.group()
    proof = dict(policy=POLICY, category='A', pdf_sha256=job['sha256'], title=title, pdf_page=1,
                 source_quote=quote, source_text_sha256=hashlib.sha256(quote.encode()).hexdigest())
    _save(base, job, status='READING', title=title, doi=doi, pages=front['page_count'],
          scope_proof=proof, publisher_metadata=metadata, identity_method='DOI_FRONT_PAGE' if doi else 'PDF_TITLE_FRONT_PAGE',
          reason='')
    return True


def _move_completed(base, job):
    """Reuse the normal read directory and leave a SHA-checked historical alias."""
    from scripts.sync_completed_reading_storage import copy_verified

    old = Path(job['pdf_path'])
    new = read_dir(base) / old.name
    if old == new:
        if sha(new) != job['sha256']:
            raise ValueError('READ_DESTINATION_SHA_CONFLICT')
        return new
    if old.parent.resolve() != intake_dir(base).resolve() or new.resolve().parent != read_dir(base).resolve():
        raise ValueError('UPLOAD_PATH_OUTSIDE_MANAGED_STORAGE')
    with publication_session(base):
        if old.exists() and sha(old) != job['sha256']:
            raise ValueError('SOURCE_SHA_MISMATCH')
        if new.exists() and sha(new) != job['sha256']:
            raise ValueError('READ_DESTINATION_SHA_CONFLICT')
        if not new.exists():
            new.parent.mkdir(parents=True, exist_ok=True)
            copy_verified(old, new, job['sha256'])
        alias_path = Path(base) / 'data/system/pdf_path_aliases.json'
        aliases = read(alias_path)
        paths = aliases.setdefault('paths', {})
        for source in (old, old.relative_to(base)) if old.is_relative_to(base) else (old,):
            paths[str(source).replace(chr(92), '/').casefold()] = str(new)
        atomic_write_json(alias_path, aliases)
        old.unlink(missing_ok=True)
    return new


def _process(base, job):
    from scripts import run_full_source_reader as reader
    from scripts.new_unread_reading_lane import source_review_complete
    from src.deepseek_client import DeepSeekClient, DeepSeekRequestError
    from src.outbound_evidence import validate_outbound_prompt
    from src.read_completed_rag import enqueue_completed

    class UploadModel(DeepSeekClient):
        def chat(self, messages, **kwargs):
            started = time.monotonic()
            self.last_response_metadata = {}
            try:
                for message in messages:
                    validate_outbound_prompt(message['content'])
                return super().chat(messages, **kwargs)
            except DeepSeekRequestError as exc:
                self.last_response_metadata = {'error': exc.category}
                raise
            finally:
                previous = job.get('usage_before_attempt', {})
                cumulative = {key: previous.get(key, 0) + value for key, value in self.usage_snapshot().items()}
                meta = {**self.last_response_metadata, 'elapsed_seconds': round(time.monotonic() - started, 3)}
                _save(base, job, calls=[*job.get('calls', []), meta], usage=cumulative)

    if not job.get('scope_proof'):
        _save(base, job, status='PARSING')
        if not _identify(base, job):
            return
    artifact = reader.lane.INCOMING / job['paper_id']
    row = dict(candidate_id=job['paper_id'], paper_id=job['paper_id'], source_sha256=job['sha256'],
               local_pdf_path=job['pdf_path'], pdf_page_count=job['pages'], title=job['title'],
               doi=job['doi'], reader_owner='AI', reading_scope_proof=job['scope_proof'])
    if not source_review_complete(artifact, job['sha256'], job['pages']):
        _save(base, job, status='READING', usage_before_attempt=job.get('usage', {}))
        # A no-DOI document can use a SHA-bound, printed title as reading identity.
        if not job['doi']:
            atomic_write_json(artifact / 'reading_identity_verification.json', {
                'status': 'READING_IDENTITY_CONFIRMED_METADATA_PENDING', 'pdf_sha256': job['sha256'],
                'pdf_front_title_word_coverage': 1.0, 'pdf_front_title_verified': True,
                'metadata_reconciliation_required': True, 'hard_conflicts': [],
            })
        status = reader.Reader(UploadModel()).process(row, defer_rag_enqueue=True)
        if status not in {'FULL_SOURCE_REVIEWED', 'ALREADY_FULL_SOURCE_REVIEWED'}:
            checkpoint = read(artifact / 'full_source_reader_state.json')
            _save(base, job, status='FAILED', reason=checkpoint.get('reason') or status)
            return
    _save(base, job, status='PUBLISHING', reading_complete=True, artifact_directory=str(artifact), reason='')
    pdf = _move_completed(base, job)
    enqueue_completed(base, job['paper_id'], job['sha256'], source_directory=str(artifact), pdf_path=str(pdf),
                      title=job['title'], doi=job['doi'])
    _save(base, job, status='INDEX_QUEUED', pdf_path=str(pdf))


def retry(base, digest):
    job = read(_path(base, digest))
    if job.get('status') == 'FAILED':
        _save(base, job, status='WAITING', reason='')
    elif job.get('status') == 'INDEX_QUEUED':
        from src.read_completed_rag import ensure_worker as ensure_publisher, root
        publisher = root(base)
        checkpoint_path = publisher / 'incremental_checkpoint.json'
        try:
            with FileLock(str(publisher / 'build.lock'), timeout=0):
                checkpoint = read(checkpoint_path)
                if checkpoint.get('status') == 'BLOCKED_NO_READING_RETRY':
                    checkpoint.pop('input_signature', None)
                    atomic_write_json(checkpoint_path, checkpoint)
        except Timeout:
            pass  # The current publisher still owns its checkpoint.
        ensure_publisher(base)
    ensure_worker(base)


def ensure_worker(base):
    base = Path(base)
    jobs = directory(base)
    current = tasks(base)
    _resume_publication(base, current)
    if not any(job.get('status') in RUNNABLE for job in current):
        return
    with FileLock(str(jobs / 'start.lock'), timeout=5):
        try:
            with FileLock(str(jobs / 'worker.lock'), timeout=0):
                pass
        except Timeout:
            return
        started = read(jobs / 'worker_start.json')
        if time.time() - started.get('at', 0) < 8:
            return
        with (jobs / 'worker.log').open('a', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-X', 'utf8', '-m', 'src.web_pdf_uploads'],
                                    cwd=base, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        atomic_write_json(jobs / 'worker_start.json', {'at': time.time(), 'pid': proc.pid})


def _resume_publication(base, jobs):
    pending = [job for job in jobs if job.get('status') == 'INDEX_QUEUED']
    if not pending:
        return
    from src.read_completed_rag import ensure_worker as ensure_publisher, root
    from src.scientific_graph.literature import active

    queue = read(root(base) / 'incremental_queue.json')
    graph = active(base)
    manifest = read(graph / 'graph_manifest.json') if graph else {}
    covered = set(manifest.get('source_snapshot', {}).get('paper_ids', ()))
    if any(queue.get(job['sha256'], {}).get('status') == 'PENDING_SOURCE_VALIDATION'
           or (queue.get(job['sha256'], {}).get('status') == 'INDEXED'
               and job['paper_id'] not in covered) for job in pending):
        ensure_publisher(base)


def run(base):
    from scripts.run_full_source_reader import LOCK

    jobs = directory(base)
    with FileLock(str(jobs / 'worker.lock'), timeout=0):
        idle_since = time.monotonic()
        while time.monotonic() - idle_since < 45:
            pending = sorted((job for job in tasks(base) if job['status'] in RUNNABLE), key=lambda j: j['created'])
            if not pending:
                time.sleep(2)
                continue
            for queued in pending:
                try:
                    with FileLock(str(LOCK), timeout=10):
                        # Admission, duplicate upload and retry may update the job
                        # while waiting. Re-read under the shared reader lock.
                        job = read(_path(base, queued['sha256']))
                        if job.get('status') not in RUNNABLE:
                            continue
                        try:
                            _process(base, job)
                        except Exception as exc:
                            _save(base, job, status='FAILED', reason=f'{type(exc).__name__}: {str(exc)[:200]}')
                except Timeout:
                    time.sleep(5)
                    break
            idle_since = time.monotonic()


if __name__ == '__main__':
    run(Path.cwd())
