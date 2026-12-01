"""Opt-in, read-only acceleration for the full local RAG partitions."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np


def enable() -> None:
    from candidate_unified.rag_postings import score_if_available
    from candidate_unified.rag_vectors import shared_model
    from src import qa_lexical, unified_rag as rag

    if getattr(qa_lexical.score_queries, "_full_projection_enabled", False):
        return
    original_scores = qa_lexical.score_queries

    def score_queries(queries, base_dir):
        projected = score_if_available(queries, base_dir)
        return projected if projected is not None else original_scores(queries, base_dir)

    @lru_cache(maxsize=4)
    def load_vector(base_dir_text, version):
        paths = rag.rag_paths(Path(base_dir_text))
        return (shared_model(paths["vector_model"]),
                np.load(paths["vector_embeddings"], mmap_mode="r", allow_pickle=False),
                rag._read_json(paths["vector_ids"], []))

    qa_lexical.score_queries = score_queries
    score_queries._full_projection_enabled = True
    rag._load_vector_cached = load_vector
