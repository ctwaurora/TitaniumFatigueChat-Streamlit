"""Run the 2026-08-09 literature-v1 expansion with the formal OA pipeline.

This is deliberately a thin task orchestrator.  It changes neither the OA
quality gate nor the formal ingestion implementation; it gives the proven
2026-08-06 runner a fresh audit directory and a balanced query plan so one
large topic cannot consume the whole download-attempt budget.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.literature_expansion_20260806 import expand_literature as runner


runner.OUT_DIR = runner.ROOT / "outputs" / "literature_v1_expansion_20260809"

runner.QUERY_PLAN = [
    # A: defect size, location, population, surface interaction
    {"query_id": "A01", "theme": "P0_DEFECT_LOCATION", "query": "laser powder bed fusion Ti-6Al-4V fatigue defect size distance from free surface XCT"},
    {"query_id": "A02", "theme": "P0_DEFECT_LOCATION", "query": "L-PBF Ti-6Al-4V sqrt area near-surface internal defect fatigue life"},
    {"query_id": "A03", "theme": "P0_DEFECT_LOCATION", "query": "additive Ti-6Al-4V artificial defect depth fatigue crack initiation"},
    {"query_id": "A04", "theme": "P0_DEFECT_LOCATION", "query": "SLM Ti-6Al-4V defect population competing crack initiation micro CT fatigue"},
    # B: surface condition and finishing
    {"query_id": "B01", "theme": "P0_SURFACE", "query": "L-PBF Ti-6Al-4V as-built machined polished surface fatigue experiment"},
    {"query_id": "B02", "theme": "P0_SURFACE", "query": "SLM Ti-6Al-4V chemical polishing electropolishing fatigue surface roughness"},
    {"query_id": "B03", "theme": "P0_SURFACE", "query": "laser powder bed fusion Ti-6Al-4V shot peening laser shock peening fatigue"},
    {"query_id": "B04", "theme": "P0_SURFACE", "query": "L-PBF Ti-6Al-4V surface roughness XCT near surface pore fatigue"},
    # C: HIP x surface and residual defects
    {"query_id": "C01", "theme": "P0_HIP", "query": "L-PBF Ti-6Al-4V HIP as-built surface machined fatigue comparison"},
    {"query_id": "C02", "theme": "P0_HIP", "query": "SLM Ti-6Al-4V hot isostatic pressing residual pore lack of fusion fatigue"},
    {"query_id": "C03", "theme": "P0_HIP", "query": "additive Ti-6Al-4V HIP fatigue life scatter surface condition crack initiation"},
    # D: microstructure and short-crack path
    {"query_id": "D01", "theme": "P0_MICROSTRUCTURE", "query": "L-PBF Ti-6Al-4V alpha prime alpha lath EBSD fatigue crack path"},
    {"query_id": "D02", "theme": "P0_MICROSTRUCTURE", "query": "Ti-6Al-4V microstructurally short crack alpha colony crystallographic orientation EBSD"},
    {"query_id": "D03", "theme": "P0_MICROSTRUCTURE", "query": "additive Ti-6Al-4V texture prior beta grain slip fatigue crack initiation"},
    # E: residual stress, relaxation and effective driving force
    {"query_id": "E01", "theme": "P0_RESIDUAL_STRESS", "query": "L-PBF Ti-6Al-4V residual stress fatigue crack growth Delta K effective"},
    {"query_id": "E02", "theme": "P0_RESIDUAL_STRESS", "query": "Ti-6Al-4V cyclic residual stress relaxation fatigue XRD"},
    {"query_id": "E03", "theme": "P0_RESIDUAL_STRESS", "query": "additive Ti-6Al-4V neutron diffraction residual stress fatigue"},
    {"query_id": "E04", "theme": "P0_RESIDUAL_STRESS", "query": "Ti-6Al-4V compressive residual stress relaxation crack closure fatigue"},
    # F: short cracks and transition
    {"query_id": "F01", "theme": "P0_SHORT_CRACK", "query": "Ti-6Al-4V physically short crack growth da dN Delta K crack closure"},
    {"query_id": "F02", "theme": "P0_SHORT_CRACK", "query": "Ti-6Al-4V microstructurally short crack long crack transition fatigue"},
    {"query_id": "F03", "theme": "P0_SHORT_CRACK", "query": "additive Ti-6Al-4V Kitagawa El Haddad defect short crack fatigue"},
    # G: long-crack growth and stress ratio
    {"query_id": "G01", "theme": "P0_CRACK_GROWTH", "query": "L-PBF Ti-6Al-4V fatigue crack growth threshold Paris stress ratio"},
    {"query_id": "G02", "theme": "P0_CRACK_GROWTH", "query": "SLM Ti-6Al-4V fatigue crack growth build orientation heat treatment"},
    {"query_id": "G03", "theme": "P0_CRACK_GROWTH", "query": "additive Ti-6Al-4V load ratio crack closure fatigue crack propagation"},
    # H: HCF/VHCF and surface-to-internal transition
    {"query_id": "H01", "theme": "P0_VHCF", "query": "L-PBF Ti-6Al-4V very high cycle fatigue internal initiation fish eye"},
    {"query_id": "H02", "theme": "P0_VHCF", "query": "SLM Ti-6Al-4V HCF VHCF surface subsurface initiation transition"},
    {"query_id": "H03", "theme": "P0_VHCF", "query": "additive Ti-6Al-4V gigacycle fatigue runout fatigue limit defect"},
    # P1 condition evidence
    {"query_id": "I01", "theme": "P1_HEAT_TREATMENT", "query": "L-PBF Ti-6Al-4V stress relief annealing martensite decomposition fatigue"},
    {"query_id": "J01", "theme": "P1_BUILD_ORIENTATION", "query": "L-PBF Ti-6Al-4V vertical horizontal diagonal build orientation fatigue anisotropy"},
    {"query_id": "K01", "theme": "P1_STRESS_RATIO", "query": "L-PBF Ti-6Al-4V stress ratio R fatigue life crack growth threshold"},
    {"query_id": "L01", "theme": "P1_PROCESS", "query": "L-PBF Ti-6Al-4V laser power scanning speed hatch spacing fatigue defects"},
    # Deliberate counter/conditional searches
    {"query_id": "X01", "theme": "P0_COUNTER", "query": "L-PBF Ti-6Al-4V HIP surface dominated fatigue limited benefit"},
    {"query_id": "X02", "theme": "P0_COUNTER", "query": "additive Ti-6Al-4V build orientation insignificant fatigue"},
    {"query_id": "X03", "theme": "P0_COUNTER", "query": "Ti-6Al-4V residual stress rapidly relaxed fatigue no effect"},
    {"query_id": "X04", "theme": "P0_COUNTER", "query": "additive Ti-6Al-4V defect size insufficient fatigue microstructure dominated"},
    # Transfer evidence and authoritative formula sources
    {"query_id": "T01", "theme": "P2_TRANSFER", "query": "electron beam melted Ti-6Al-4V fatigue crack growth defects"},
    {"query_id": "T02", "theme": "P2_TRANSFER", "query": "directed energy deposition WAAM Ti-6Al-4V fatigue crack growth"},
    {"query_id": "M01", "theme": "FORMULA", "query": "Murakami square root area fatigue limit defect original equation"},
    {"query_id": "M02", "theme": "FORMULA", "query": "Kitagawa Takahashi El Haddad intrinsic crack length original equation"},
    {"query_id": "M03", "theme": "FORMULA", "query": "Paris Walker Forman fatigue crack growth original equation"},
]


if __name__ == "__main__":
    if "--recover-baseline" in sys.argv:
        sys.argv.remove("--recover-baseline")
        from scripts.recover_missing_formal_pdfs_20260809 import main as recover_main

        raise SystemExit(recover_main())
    if "--acquire-only" in sys.argv:
        sys.argv.remove("--acquire-only")

        def _defer_finalize(base_dir: Path, pending_formal: list[str]) -> dict:
            """Keep gate-passed records pending until the baseline PDF audit is fixed."""
            return {
                "finalized_paper_count": 0,
                "deferred_pending_paper_ids": list(dict.fromkeys(pending_formal)),
                "reason": "BASELINE_FORMAL_PDF_COUNT_INCONSISTENT",
            }

        runner.finalize = _defer_finalize
    raise SystemExit(runner.main())
