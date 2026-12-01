"""A lossless on-disk projection of the already published BM25 term frequencies."""
from array import array
from contextlib import closing
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile

import joblib
import numpy as np
from scipy.sparse import csr_matrix

from candidate_unified.rag_vectors import _file_sha


def index_location(base_dir, cache):
    source = Path(base_dir).resolve() / "data/rag/bm25/index.joblib"
    stat = source.stat()
    sha = _file_sha(source, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
    return source, sha, Path(cache) / ("bm25-" + sha + ".sqlite")


def build(base_dir, cache):
    source, sha, dest = index_location(base_dir, cache)
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = joblib.load(source)
    ids = payload["document_ids"]
    lengths = payload["document_lengths"]
    frequencies = payload["document_frequency"]
    columns = {word: i for i, word in enumerate(frequencies)}
    col, values, offsets = array("i"), array("i"), array("i", [0])
    for terms in payload["term_frequencies"]:
        for term, tf in terms.items():
            col.append(columns[term])
            values.append(tf)
        offsets.append(len(values))
    matrix = csr_matrix((values, col, offsets), shape=(len(ids), len(columns)), dtype=np.int32).tocsc()
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        with closing(sqlite3.connect(stage)) as db:
            db.execute("CREATE TABLE meta(sha TEXT, ids TEXT, lengths BLOB, k1 REAL, b REAL, avg REAL)")
            db.execute("CREATE TABLE postings(term TEXT PRIMARY KEY, df INTEGER, docs BLOB, tf BLOB)")
            db.execute("INSERT INTO meta VALUES (?,?,?,?,?,?)", (sha, json.dumps(ids),
                       np.asarray(lengths, dtype="<f8").tobytes(), payload["k1"], payload["b"], payload["average_document_length"]))
            for word, i in columns.items():
                sl = slice(matrix.indptr[i], matrix.indptr[i+1])
                db.execute("INSERT INTO postings VALUES (?,?,?,?)", (word, frequencies[word],
                           matrix.indices[sl].astype("<i4", copy=False).tobytes(), matrix.data[sl].astype("<i4", copy=False).tobytes()))
            db.commit()
        os.replace(stage, dest)
    finally:
        stage.unlink(missing_ok=True)
    return dest


def score_if_available(queries, base_dir):
    from src import unified_rag as rag
    cache = Path(__file__).resolve().parent / "runtime"
    src = Path(base_dir) / "data/rag/bm25/index.joblib"
    if not cache.is_dir() or not src.is_file():
        return None
    _, sha, index = index_location(base_dir, cache)
    if not index.is_file():
        return None
    with closing(sqlite3.connect(index.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        signature, raw_ids, raw_lengths, k1, b, avg = db.execute("SELECT * FROM meta").fetchone()
        if signature != sha:
            raise ValueError("BM25 projection identity mismatch")
        ids = json.loads(raw_ids)
        lengths = np.frombuffer(raw_lengths, dtype="<f8")
        tokens = [rag._tokens(rag.expand_question(q)) for q in queries]
        contributions = {}
        for term in {t for query in tokens for t in query}:
            row = db.execute("SELECT df, docs, tf FROM postings WHERE term=?", (term,)).fetchone()
            if row:
                df, docs, counts = row
                docs = np.frombuffer(docs, dtype="<i4")
                tf = np.frombuffer(counts, dtype="<i4").astype(float)
                idf = math.log(1.0+(len(ids)-df+.5)/(df+.5))
                contributions[term] = docs, idf*(tf*(k1+1))/(tf+k1*(1-b+b*lengths[docs]/avg))
    results = []
    for query in tokens:
        scores = np.zeros(len(ids), dtype=float)
        for term in query:
            if term in contributions:
                docs, weights = contributions[term]
                scores[docs] += weights
        results.append({ids[i]: float(scores[i]) for i in np.flatnonzero(scores > 0)})
    return results
