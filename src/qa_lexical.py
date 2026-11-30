"""Score QA query variants together against the existing, versioned BM25 payload."""
import math
import time
from pathlib import Path


def score_queries(queries, base_dir):
    from src import unified_rag as rag
    from src.cloud_evidence_bundle import cloud_bundle_required

    if cloud_bundle_required(base_dir):
        return [rag._bm25_scores(query, base_dir) for query in queries]
    payload = rag._load_bm25_cached(str(Path(base_dir).resolve()), rag._rag_version(base_dir))
    tokens = [rag._tokens(rag.expand_question(query)) for query in queries]
    requested = set().union(*map(set, tokens))
    count = len(payload.get('document_ids') or [])
    frequencies = payload.get('document_frequency') or {}
    idf = {term: math.log(1.0 + (count - float(frequencies.get(term) or 0) + .5) /
                          (float(frequencies.get(term) or 0) + .5)) for term in requested}
    k1, b = float(payload.get('k1') or 1.5), float(payload.get('b') or .75)
    average = float(payload.get('average_document_length') or 1.0)
    output = [{} for _ in queries]
    for index, (doc_id, terms, length) in enumerate(zip(
            payload.get('document_ids') or [], payload.get('term_frequencies') or [],
            payload.get('document_lengths') or [])):
        if index and index % 500 == 0:
            time.sleep(0)
        # Keep the original formula and query-token order, including repeated
        # terms. Shared terms across variants need only one contribution.
        contributions = {}
        for term in requested.intersection(terms):
            tf = float(terms[term] or 0)
            if tf:
                contributions[term] = idf[term] * (tf * (k1 + 1)) / (
                    tf + k1 * (1 - b + b * float(length) / average))
        for result, query_tokens in zip(output, tokens):
            score = sum(contributions.get(term, 0.0) for term in query_tokens)
            if score > 0:
                result[doc_id] = score
    return output
