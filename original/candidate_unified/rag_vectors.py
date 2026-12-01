"""Process-wide immutable vector resources for the paired RAG partitions."""
from functools import lru_cache
import hashlib
from pathlib import Path
from threading import RLock

import joblib


_lock = RLock()
_model = None
_model_sha = None


@lru_cache(maxsize=8)
def _file_sha(path, modified, changed, size):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            h.update(block)
    return h.hexdigest()


def shared_model(path):
    global _model, _model_sha
    path = Path(path).resolve()
    with _lock:
        stat = path.stat()
        identity = _file_sha(path, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
        if identity != _model_sha:
            model = joblib.load(path, mmap_mode="r")
            _model, _model_sha = model, identity
        return _model

def project_text(model, query):
    """Project a single sparse query without copying the full SVD matrix."""
    sparse = model["vectorizer"].transform([query]).tocsr()
    svd = model["svd"]
    if svd is None:
        dense = sparse.toarray()
    else:
        # Selecting the query's nonzero features is equivalent to X @ V.T.
        # On Windows SciPy otherwise flattens the transposed memory mapping.
        dense = (svd.components_[:, sparse.indices] @ sparse.data).reshape(1, -1)
    return model["normalizer"].transform(dense)[0]
