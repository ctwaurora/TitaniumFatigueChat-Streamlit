"""Read-only, snapshot-bound supplemental pages for the isolated owner candidate."""
from contextlib import closing
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3

import numpy as np


@lru_cache(maxsize=1)
def verified_path(file, expected):
    path = Path(file).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('PAGE_OVERLAY_SHA_MISMATCH')
    return path


def open_delta(snapshot):
    from src.mentor_rights import enabled as mentor_enabled
    prefix = 'TFC_MENTOR_OVERLAY' if mentor_enabled() else 'TFC_PAGE_OVERLAY'
    file = os.environ.get(prefix)
    if not file:
        return None
    path = verified_path(file, os.environ[prefix+'_SHA256'])
    connection = sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
    meta = connection.execute('SELECT snapshot, vector_model_sha256 FROM meta').fetchone()
    if meta is None or meta[0] != snapshot:
        connection.close()
        raise ValueError('PAGE_OVERLAY_SNAPSHOT_MISMATCH')
    return connection


def page_links(paper_id, snapshot):
    connection = open_delta(snapshot)
    if connection is None:
        return []
    with closing(connection):
        from src.mentor_rights import permits
        return [{'page_source':key,'pdf_sha256':sha,'physical_page':page,'relation':relation}
                for key,sha,page,relation in connection.execute(
                    'SELECT page_source,pdf_sha,physical_page,relation FROM page_links WHERE paper_node=? ORDER BY physical_page',
                    ('PAPER:'+paper_id,)) if permits(paper_id,sha)]


def candidate_members(snapshot):
    connection = open_delta(snapshot)
    if connection is None:
        return []
    with closing(connection):
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE name='members'").fetchone():
            return []
        from src.mentor_rights import permits_row
        return [item for (payload,) in connection.execute('SELECT payload FROM members ORDER BY paper_id')
                if permits_row(item:=json.loads(payload))]


def candidate_page_facts(paper_id, snapshot, *, limit=120):
    connection = open_delta(snapshot)
    if connection is None:
        return {}
    with closing(connection):
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE name='fact_links'").fetchone():
            return {}
        output = {}
        from src.mentor_rights import permits
        for page, sha, payload in connection.execute('SELECT f.physical_page,p.pdf_sha,f.payload FROM fact_links f '
                'JOIN page_links p ON p.page_source=f.page_source AND p.paper_node=f.paper_node AND p.physical_page=f.physical_page '
                'WHERE f.paper_node=? ORDER BY f.physical_page,f.fact_id LIMIT ?', ('PAPER:'+paper_id,limit)):
            if permits(paper_id,sha):
                output.setdefault(page,[]).append(json.loads(payload))
        return output


def search(question, *, known, focused, requested_pages, snapshot, base, discovery=False):
    if not focused:
        return []
    connection = open_delta(snapshot)
    if connection is None:
        return []
    with closing(connection):
        rows = connection.execute('SELECT doc_id,paper_id,pdf_sha,physical_page,payload,vector FROM body '
                                  'WHERE paper_id IN (SELECT value FROM json_each(?))',
                                  (json.dumps(sorted(focused)),)).fetchall()
        if not rows:
            return []
        words = list(dict.fromkeys(re.findall(r'[a-zA-Z][a-zA-Z0-9]{2,}',question.casefold())))
        stop = {'what','which','does','how','the','and','with','from','using','about','were','for'}
        terms = [f'"{word}"' for word in words if word not in stop][:24]
        anchor = re.search(r'\b(?:fig(?:ure)?\.?|table)\s+\d+\b',question,re.I)
        found = dict(connection.execute('SELECT doc_id,-bm25(words) FROM words WHERE words MATCH ?',(' OR '.join(terms),))) if terms else {}
        from src import unified_rag as rag
        from candidate_unified.rag_vectors import shared_model, project_text, _file_sha
        model_path = rag.rag_paths(base)['vector_model'].resolve()
        file_info = model_path.stat()
        expected = connection.execute('SELECT vector_model_sha256 FROM meta').fetchone()[0]
        if _file_sha(model_path,file_info.st_mtime_ns,file_info.st_ctime_ns,file_info.st_size) != expected:
            raise ValueError('PAGE_OVERLAY_VECTOR_MODEL_MISMATCH')
        model = shared_model(model_path)
        dense = project_text(model, rag.expand_question(question))
        best_lexical=max((float(found.get(key,0)) for key,*_ in rows),default=0)
        result = []
        for docid,pid,digest,page,payload,embedding in rows:
            if (pid,digest) not in known or requested_pages and page not in requested_pages:
                continue
            row = json.loads(payload)
            vector = float(np.frombuffer(embedding,dtype=np.float32) @ dense)
            lexical = float(found.get(docid,0))
            anchor_match = bool(anchor and re.search(r'\b'+re.escape(anchor.group()).replace(r'\ ',r'\s+')+r'\b',row['original_text'],re.I))
            matches = 0
            if discovery:
                page_words = set(re.findall(r'[a-zA-Z][a-zA-Z0-9]{2,}',row['original_text'].casefold()))
                matches = len(page_words.intersection(term.strip('"') for term in terms))
                if not anchor_match and (matches < 3 or not lexical):
                    continue
            if lexical or vector>.12 or requested_pages or anchor_match:
                lexical_weight = (4*lexical/best_lexical if best_lexical else 0)
                ranked = 2*max(0,vector)+lexical_weight+3*anchor_match
                if discovery:
                    discovery_rank=2*max(0,vector)+min(4,lexical)+3*anchor_match
                    ranked = min(.8,discovery_rank*.14) + min(.65,.08*matches) + .4*anchor_match
                result.append((ranked,row,lexical,vector))
        ordered = sorted(result,key=lambda item:(-item[0],item[1]['doc_id']))
        return ordered[:24] if discovery else ordered
