"""Conservative titanium-fatigue ontology and exact/lexical alias resolution.

An unrecognised or ambiguous mention stays unresolved.  No embedding-based
merges are made here, especially between distinct titanium alloys.
"""

from __future__ import annotations

import re
import unicodedata


ENTITY_TYPES = frozenset({
    "Material", "ManufacturingProcess", "PostTreatment", "Microstructure",
    "Defect", "SurfaceState", "FatigueRegime", "LoadingCondition",
    "Environment", "Mechanism", "Characterization", "FatigueOutcome",
    "ScientificClaim", "Paper", "Evidence", "ConditionBundle",
})
RELATION_TYPES = frozenset({
    "PROCESSED_BY", "PRODUCES", "INTRODUCES", "HAS_MICROSTRUCTURE", "MODIFIES",
    "REDUCES", "INCREASES", "DECREASES", "PROMOTES", "SUPPRESSES", "AFFECTS",
    "EXPLAINS", "TESTED_UNDER", "OBSERVES", "MEASURES", "REPORTS",
    "SUPPORTS", "COUNTERS", "LIMITS", "ALTERNATIVE_TO", "CONDITIONED_ON", "ABOUT",
})
EVIDENCE_ROLES = frozenset({
    "DIRECT_SUPPORT", "DIRECT_COUNTER", "CONDITION_DEPENDENT",
    "LIMITATION_EVIDENCE", "ALTERNATIVE_MECHANISM", "SUPPORTING_CONTEXT",
    "REVIEW_BACKGROUND",
})

ALIASES: dict[str, dict[str, tuple[str, ...]]] = {
    "Material": {
        "Ti-6Al-4V": ("ti-6al-4v", "ti6al4v", "ti-6-4", "ti64", "tc4"),
        "Ti17": ("ti17", "ti-17"),
        "Ti60": ("ti60", "ti-60"),
        "Ti-6242": ("ti6242", "ti-6242", "ti-6al-2sn-4zr-2mo"),
        "Ti-6246": ("ti6246", "ti-6246", "ti-6al-2sn-4zr-6mo"),
        "Ti-5553": ("ti5553", "ti-5553", "ti-5al-5v-5mo-3cr"),
        "Ti-55511": ("ti55511", "ti-55511", "ti-5al-5v-5mo-1cr-1fe"),
        "Ti-10-2-3": ("ti1023", "ti-1023", "ti-10v-2fe-3al"),
        "TC11": ("tc11",),
        "TiAl": ("gamma-tial", "γ-tial", "tial alloy", "titanium aluminide"),
    },
    "ManufacturingProcess": {
        "LPBF": ("lpbf", "l-pbf", "pbf-lb/m", "slm", "selective laser melting", "laser powder bed fusion"),
        "EBM": ("ebm", "e-pbf", "electron beam melting", "electron beam powder bed fusion"),
        "DED": ("ded", "directed energy deposition", "lens", "laser engineered net shaping"),
        "WAAM": ("waam", "wire arc additive manufacturing"),
        "Forging": ("forged", "forging"),
        "Rolling": ("rolled", "rolling"),
        "Casting": ("cast", "casting", "as-cast"),
        "Welding": ("weld", "welding", "laser welding"),
        "LinearFrictionWelding": ("lfw", "linear friction welding"),
        "Machining": ("machined", "machining"),
        "Wrought": ("wrought",),
    },
    "PostTreatment": {
        "HIP": ("hip", "hot isostatic pressing"),
        "HeatTreatment": ("heat treatment", "heat-treated"),
        "Annealing": ("annealing", "annealed"),
        "SolutionTreatment": ("solution treatment", "solution-treated"),
        "Aging": ("aging", "ageing", "aged"),
        "StressRelief": ("stress relief", "stress-relieved"),
        "Polishing": ("polishing", "mechanical polishing"),
        "Electropolishing": ("electropolishing", "electro-polishing"),
        "ShotPeening": ("shot peening",),
        "LaserShockPeening": ("laser shock peening",),
        "UltrasonicTreatment": ("ultrasonic surface treatment", "ultrasonic peening"),
    },
    "FatigueRegime": {
        "LCF": ("lcf", "low-cycle fatigue", "low cycle fatigue"),
        "HCF": ("hcf", "high-cycle fatigue", "high cycle fatigue"),
        "VHCF": ("vhcf", "very-high-cycle fatigue", "very high cycle fatigue", "ultrasonic fatigue"),
        "FCG": ("fcg", "fatigue crack growth", "crack propagation"),
        "Dwell": ("dwell fatigue", "dwell-fatigue", "hold-time fatigue"),
        "Fretting": ("fretting fatigue",),
        "TMF": ("tmf", "thermomechanical fatigue", "thermo-mechanical fatigue"),
        "ShortCrack": ("short crack", "small crack"),
        "Environmental": ("corrosion fatigue", "environmental fatigue"),
        "Notch": ("notch fatigue", "notched fatigue"),
        "Multiaxial": ("multiaxial fatigue", "multi-axial fatigue"),
        "HighTemperature": ("high-temperature fatigue", "high temperature fatigue"),
        "VacuumFatigue": ("vacuum fatigue",),
        "HydrogenFatigue": ("hydrogen fatigue", "hydrogen-assisted fatigue"),
    },
    "Defect": {
        "LackOfFusion": ("lack of fusion", "lof defect", "lack-of-fusion"),
        "Pore": ("pore", "porosity", "gas pore"),
        "Inclusion": ("inclusion",),
    },
    "SurfaceState": {
        "RoughSurface": ("surface roughness", "as-built surface", "rough surface"),
        "MachinedSurface": ("machined surface", "machining"),
        "PolishedSurface": ("polished surface", "polished surfaces", "surface polishing"),
    },
    "Microstructure": {
        "Lamellar": ("lamellar microstructure", "lamellar colony", "lamellae"),
        "Equiaxed": ("equiaxed microstructure", "equiaxed grain"),
        "Martensite": ("martensite", "α' martensite", "alpha prime martensite"),
        "PriorBetaGrain": ("prior beta grain", "prior-β grain"),
        "Bimodal": ("bimodal microstructure",),
        "Basketweave": ("basketweave microstructure", "basket-weave microstructure"),
        "Texture": ("crystallographic texture", "microstructural texture"),
    },
    "Mechanism": {
        "CrackClosure": ("crack closure", "delta keff", "δkeff", "effective stress intensity"),
        "ResidualStress": ("residual stress", "residual stresses"),
        "CrackInitiation": ("crack initiation",),
        "CrackPropagation": ("crack propagation", "crack growth", "fatigue crack growth"),
        "SlipIrreversibility": ("slip irreversibility", "persistent slip band", "slip band"),
        "Faceting": ("facet", "faceting"),
        "ShortCrackEffect": ("short crack effect", "small crack effect"),
        "OxidationAssisted": ("oxidation-assisted fatigue", "oxidation assisted fatigue"),
        "CreepFatigueInteraction": ("creep-fatigue interaction", "creep fatigue interaction"),
        "SurfaceRoughnessEffect": ("surface-roughness effect", "surface roughness effect"),
    },
    "Characterization": {
        "SEM": ("sem", "scanning electron microscopy"),
        "EBSD": ("ebsd", "electron backscatter diffraction"),
        "XCT": ("xct", "x-ray computed tomography", "micro-ct", "micro ct"),
        "XRD": ("xrd", "x-ray diffraction"),
        "DIC": ("dic", "digital image correlation"),
        "TEM": ("tem", "transmission electron microscopy"),
    },
    "FatigueOutcome": {
        "FatigueLife": ("fatigue life", "cycles to failure", "number of cycles to failure"),
        "FatigueStrength": ("fatigue strength", "fatigue limit", "endurance limit"),
        "CrackGrowthRate": ("crack growth rate", "da/dn"),
        "FatigueThreshold": ("fatigue threshold", "threshold delta k", "δkth"),
        "CrackInitiationLife": ("crack initiation life", "cycles to crack initiation"),
        "InitiationSite": ("crack initiation site", "fatigue initiation site"),
        "FailureMode": ("failure mode", "fatigue failure mode"),
    },
    "Environment": {
        "Air": ("air", "laboratory air"),
        "Vacuum": ("vacuum",),
        "Saline": ("saline", "salt solution", "sodium chloride solution"),
        "Hydrogen": ("hydrogen", "hydrogen environment"),
        "Corrosive": ("corrosive", "corrosive environment", "corrosion environment"),
        "Oxidizing": ("oxidizing", "oxidising", "oxidizing environment", "oxidising environment"),
    },
}


def lexical(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "").casefold()
    value = value.replace("–", "-").replace("—", "-").replace("‐", "-")
    return re.sub(r"[^a-z0-9α-ωγδ]+", "", value)


def canonicalize(entity_type: str, mention: str) -> str | None:
    """Return a canonical entity only for an exact alias or unambiguous lexical match."""
    if entity_type not in ALIASES or not mention or mention == "NOT_REPORTED":
        return None
    key = lexical(mention)
    hits = [canonical for canonical, aliases in ALIASES[entity_type].items()
            if key in {lexical(canonical), *(lexical(alias) for alias in aliases)}]
    return hits[0] if len(hits) == 1 else None


def mentions(entity_type: str, text: str) -> list[tuple[str, str]]:
    """Conservative bounded mention extraction from an evidence snippet or query."""
    if entity_type not in ALIASES:
        return []
    candidates: list[tuple[str, str, int, int]] = []
    for canonical, aliases in ALIASES[entity_type].items():
        best: tuple[str, str, int, int] | None = None
        for alias in (canonical, *aliases):
            expression = r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])"
            hit = re.search(expression, text or "", re.I)
            if hit and (best is None or hit.end() - hit.start() > best[3] - best[2]):
                best = (canonical, hit.group(0), hit.start(), hit.end())
        if best is not None:
            candidates.append(best)
    candidates.sort(key=lambda row: (-(row[3] - row[2]), row[2]))
    found: dict[str, str] = {}
    occupied: list[tuple[int, int]] = []
    for canonical, original, start, end in candidates:
        if canonical in found or (entity_type == "ManufacturingProcess" and
                                 any(start < other_end and end > other_start
                                     for other_start, other_end in occupied)):
            continue
        found[canonical] = original
        occupied.append((start, end))
    return [(canonical, original) for canonical, original in found.items()]
