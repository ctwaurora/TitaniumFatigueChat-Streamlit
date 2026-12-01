"""Normalize only conditions explicitly attributable to one evidence record."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .ontology import canonicalize, mentions


FIELDS = (
    "material", "manufacturing_process", "post_treatment", "microstructure",
    "surface_state", "fatigue_regime", "loading_mode", "stress_amplitude",
    "strain_amplitude", "R_ratio", "frequency", "temperature", "environment",
    "dwell_time", "orientation", "specimen_geometry", "notch_state",
)
EMPTY = {"", "NOT_REPORTED", "UNKNOWN", "NONE", "N/A", "NULL"}


def reported(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple)):
        return any(reported(item) for item in value)
    return str(value).strip().upper() not in EMPTY


def one_canonical(entity_type: str, values: Any) -> str | None:
    if not isinstance(values, (list, tuple)):
        values = [values]
    resolved = {canonicalize(entity_type, str(value)) for value in values if reported(value)}
    resolved.discard(None)
    return next(iter(resolved)) if len(resolved) == 1 else None


def ambiguous_values(values: Any, entity_type: str | None = None) -> bool:
    if not isinstance(values, (list, tuple, set)):
        return False
    normalized = set()
    for value in values:
        if not reported(value):
            continue
        canonical = canonicalize(entity_type, str(value)) if entity_type else None
        normalized.add(canonical or str(value).strip().casefold())
    return len(normalized) > 1


def one_reported_value(values: Any) -> Any:
    if isinstance(values, (list, tuple, set)):
        values = {str(value).strip().casefold(): value for value in values if reported(value)}
        return next(iter(values.values())) if len(values) == 1 else None
    return values if reported(values) else None


def _one_explicit_mention(entity_type: str, text: str) -> str | None:
    values = {name for name, _ in mentions(entity_type, text)}
    return next(iter(values)) if len(values) == 1 else None


def normalize_condition(paper_id: str, evidence_id: str, record: dict,
                        exact_source_text: str,
                        page_context_text: str = "",
                        formal_title: str = "") -> dict | None:
    """Return a per-evidence bundle, or None when attribution is insufficient.

    A title is used only as a last-resort identity check for an explicitly
    single-material non-review Formal paper, never for a mixed-material paper.
    """
    for field, kind in (("alloy_grade", "Material"),
                        ("manufacturing_process", "ManufacturingProcess"),
                        ("fatigue_regime", "FatigueRegime"),
                        ("heat_treatment", "PostTreatment"),
                        ("surface_roughness", "SurfaceState")):
        if ambiguous_values(record.get(field), kind):
            return None
    for field in ("loading_mode", "stress_amplitude", "strain_amplitude",
                  "stress_ratio_R", "frequency", "temperature", "environment",
                  "dwell_time", "build_orientation", "specimen_geometry", "notch_state"):
        if ambiguous_values(record.get(field)):
            return None
    assigned_material = one_canonical("Material", record.get("alloy_grade"))
    quote_materials = {name for name, _ in mentions("Material", exact_source_text)}
    if len(quote_materials) > 1:
        return None
    if quote_materials:
        material = next(iter(quote_materials))
        if assigned_material and assigned_material != material:
            return None
        attribution_basis = "EXACT_EVIDENCE_QUOTE"
    else:
        page_materials = {name for name, _ in mentions("Material", page_context_text)}
        if page_materials and (len(page_materials) != 1 or (assigned_material
                               and assigned_material not in page_materials)):
            return None
        if re.search(r"\b(?:magnesium|aluminium|aluminum|IN718|AlSi10Mg|steel)\b",
                     page_context_text + " " + formal_title, re.I):
            return None
        title_materials = {name for name, _ in mentions("Material", formal_title)}
        if (re.search(r"\breview\b", formal_title, re.I)
                or len(title_materials) > 1):
            return None
        if page_materials:
            material = next(iter(page_materials))
            if title_materials and title_materials != {material}:
                return None
            attribution_basis = "SAME_PDF_PAGE_UNAMBIGUOUS_MATERIAL"
        else:
            if len(title_materials) != 1:
                return None
            title_material = next(iter(title_materials))
            if assigned_material and assigned_material != title_material:
                return None
            material = title_material
            attribution_basis = ("SINGLE_MATERIAL_FORMAL_TITLE_AND_LOCAL_CONDITION_RECORD"
                                 if assigned_material else "SINGLE_MATERIAL_FORMAL_TITLE_ONLY")
    process = one_canonical("ManufacturingProcess", record.get("manufacturing_process"))
    fatigue = one_canonical("FatigueRegime", record.get("fatigue_regime"))
    if fatigue is None:
        fatigue = _one_explicit_mention("FatigueRegime", exact_source_text)
    treatment = one_canonical("PostTreatment", record.get("heat_treatment"))
    surface = one_canonical("SurfaceState", record.get("surface_roughness"))
    conditions: dict[str, Any] = {key: None for key in FIELDS}
    conditions.update({"material": material, "manufacturing_process": process,
                       "post_treatment": treatment, "surface_state": surface,
                       "fatigue_regime": fatigue})
    copies = {
        "microstructure": "microstructure", "loading_mode": "loading_mode",
        "stress_amplitude": "stress_amplitude", "strain_amplitude": "strain_amplitude",
        "R_ratio": "stress_ratio_R", "frequency": "frequency",
        "temperature": "temperature", "environment": "environment",
        "dwell_time": "dwell_time", "orientation": "build_orientation",
        "specimen_geometry": "specimen_geometry", "notch_state": "notch_state",
    }
    for target, source in copies.items():
        value = one_reported_value(record.get(source))
        if reported(value):
            conditions[target] = (canonicalize("Environment", str(value)) or str(value)
                                  if target == "environment" else value)
    if not material:
        return None
    # A material name alone is not an experimental condition bundle.
    if not any(reported(value) for key, value in conditions.items() if key != "material"):
        return None
    payload = json.dumps({"paper_id": paper_id, "evidence_id": evidence_id,
                          "conditions": conditions}, ensure_ascii=False, sort_keys=True)
    return {
        "condition_bundle_id": "CB_" + hashlib.sha256(payload.encode()).hexdigest()[:20].upper(),
        "paper_id": paper_id, "evidence_id": evidence_id,
        **conditions,
        "other_reported_conditions": {},
        "normalization_status": "EXPLICIT_EVIDENCE_LOCAL_CONDITION",
        "material_attribution_basis": attribution_basis,
    }


def query_conditions(text: str) -> dict:
    """Extract only unambiguous explicit query conditions for retrieval."""
    result = {}
    for entity_type, field in (("Material", "material"),
                               ("ManufacturingProcess", "manufacturing_process"),
                               ("FatigueRegime", "fatigue_regime"),
                               ("PostTreatment", "post_treatment"),
                               ("SurfaceState", "surface_state"),
                               ("Environment", "environment"),
                               ("Microstructure", "microstructure")):
        hits = sorted({name for name, _ in mentions(entity_type, text)})
        if hits:
            result[field] = hits[0] if len(hits) == 1 else hits
    ratio = re.search(r"(?:\bR\s*(?:=|ratio\s*)\s*)([-+]?\d+(?:\.\d+)?)", text, re.I)
    if ratio:
        result["R_ratio"] = float(ratio.group(1))
    temperature = re.search(r"([-+]?\d+(?:\.\d+)?)\s*°?\s*C\b", text, re.I)
    if temperature:
        result["temperature"] = float(temperature.group(1))
    return result
