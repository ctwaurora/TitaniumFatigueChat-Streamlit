from __future__ import annotations

import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path: sys.path.insert(0, str(BASE_DIR))


def timed(call):
    started = time.perf_counter(); value = call(); return value, round(time.perf_counter() - started, 4)


def main() -> int:
    from src.data_cache import (
        get_system_stats_cached, literature_formula_version,
        load_literature_formulas_cached,
    )
    from src.library_page import _library_dataset_version, _normal_library_rows_cached
    from src.unified_rag import _bm25_scores, retrieve_research_evidence

    _, stats_cold = timed(get_system_stats_cached)
    _, stats_warm = timed(get_system_stats_cached)
    version = _library_dataset_version(BASE_DIR)
    library, library_cold = timed(lambda: _normal_library_rows_cached(str(BASE_DIR), version))
    _, library_warm = timed(lambda: _normal_library_rows_cached(str(BASE_DIR), version))
    formula_version = literature_formula_version(BASE_DIR)
    formulas, formulas_cold = timed(lambda: load_literature_formulas_cached(str(BASE_DIR), formula_version))
    _, formulas_warm = timed(lambda: load_literature_formulas_cached(str(BASE_DIR), formula_version))
    query = "L-PBF Ti-6Al-4V surface roughness near-surface pore fatigue crack initiation"
    bm25, bm25_cold = timed(lambda: _bm25_scores(query, BASE_DIR))
    search, search_cold = timed(lambda: retrieve_research_evidence(query, top_k=10, base_dir=BASE_DIR))
    _, search_warm = timed(lambda: retrieve_research_evidence(query, top_k=10, base_dir=BASE_DIR))
    report = {
        "targets_seconds": {"cached_module_switch": 1.5, "library_first_page": 2.0, "bm25_first_search": 3.0},
        "measurements_seconds": {
            "sidebar_stats_cold": stats_cold, "sidebar_stats_warm": stats_warm,
            "library_data_cold": library_cold, "library_data_warm": library_warm,
            "formula_data_cold": formulas_cold, "formula_data_warm": formulas_warm,
            "bm25_first_search": bm25_cold,
            "hybrid_search_cold": search_cold, "hybrid_search_warm": search_warm,
        },
        "counts": {"library_rows": len(library), "formula_rows": len(formulas), "search_results": len(search["results"])},
        "pass": {
            "cached_module_switch": max(stats_warm, library_warm, formulas_warm) < 1.5,
            "library_first_page": library_cold < 2.0,
            "bm25_first_search": bm25_cold < 3.0,
        },
        "notes": "Data-service timings on the same host; network/LLM is user-triggered and excluded from module-switch timing.",
    }
    outputs = BASE_DIR / "outputs"
    (outputs / "streamlit_performance_benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (outputs / "checkpoint_stage6_performance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2)); return 0 if all(report["pass"].values()) else 1


if __name__ == "__main__": raise SystemExit(main())
