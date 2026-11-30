"""Version-bound experiment records and PDF layout checks used by source QA."""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from src.pdf_storage import verified_pdf_path

_CATALOG = Path(__file__).resolve().parents[1] / "config" / "spatial_qa_evidence.json"
CONDITION_FIELDS = ("manufacturing", "heat_treatment", "surface", "frequency_hz",
                    "stress_ratio", "loading_control", "endpoint_type", "geometry")
_HAN_X = (70.7, 98.8, 133.7, 164.5, 223.9, 273.3, 332.4, 395.0, 462.6, 524.6)
_HAN_COLUMNS = (
    ("specimen_id", "No.", None, "121"),
    ("nominal_maximum_stress", "σmax nominal", "MPa", "700"),
    ("nominal_stress_ratio", "R", None, "0.1"),
    ("cycles_to_failure", "Nf", "cycles", "24,692"),
    ("micro_ct", "Micro-CT", None, "√1"),
    ("distance_to_surface", "lₙ", "μm", "0"),
    ("sqrt_area", "√area", "μm", "96"),
    ("fem_local_maximum_stress", "σmax FEM", "MPa", "732"),
    ("fem_local_minimum_stress", "σmin FEM", "MPa", "118"),
)


def _norm(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    value = re.sub(r"(?<=\w)[-\u00ad]\s*\n\s*(?=\w)", "", value)
    return re.sub(r"\s+", "", value)


@lru_cache(maxsize=1)
def _catalog():
    with _CATALOG.open(encoding="utf-8") as stream:
        return json.load(stream)["documents"]


def stress_values(maximum, *, unit, minimum=None, ratio=None):
    """Compute typed extrema/amplitude/mean using one kind of stress."""
    if unit not in {"MPa", "GPa"} or (minimum is None) == (ratio is None):
        raise ValueError("Provide one minimum or ratio and a supported stress unit")
    factor = Decimal(1000 if unit == "GPa" else 1)
    high = Decimal(str(maximum)) * factor
    low = Decimal(str(minimum)) * factor if minimum is not None else high * Decimal(str(ratio))
    if not (high.is_finite() and low.is_finite() and high > 0 and high >= low):
        raise ValueError("Invalid stress extrema")
    values = {"maximum": high, "minimum": low, "range": high-low,
              "amplitude": (high-low)/2, "mean": (high+low)/2, "ratio": low/high}
    return {key: round(float(value), 6) for key, value in values.items()}


def _clip(page, box):
    return page.get_text(clip=box).strip()


def _zang_table1(page):
    labels = ("Test", "Group", "Material", "Annealing", "HIP", "Surface Shot Peening",
              "Diameter of Defect (mm)", "Orientation")
    columns = ("test", "group", "manufacturing", "annealed", "hip", "shot_peened",
               "prefabricated_defect", "orientation")
    xs = (37, 104, 164, 232, 300, 358, 431, 493, 559)
    header_boxes = [[left, 237, right, 259] for left, right in zip(xs, xs[1:])]
    if any(_norm(_clip(page, b)) != _norm(label) for b, label in zip(header_boxes, labels)):
        raise ValueError("ZANG_TABLE1_HEADER_UNRESOLVED")
    result = {}
    merges = []
    for experiment, top, expected in (("HCF", 265, "High-cycle fatigue"),
                                       ("FCG", 324.5, "Fatigue crack growth rate")):
        box = [xs[0], top, xs[1], top+54]
        if _norm(_clip(page, box)) != _norm(expected):
            raise ValueError("ZANG_TABLE1_EXPERIMENT_CELL_UNRESOLVED")
        merges.append({"column_id": "test", "row_ids": [f"{experiment}-{i}" for i in "ABCDE"], "bbox": box})
        for index, letter in enumerate("ABCDE"):
            y = top + index*10.95
            boxes = [[left, y, right, y+10.7] for left, right in zip(xs[1:], xs[2:])]
            values = [_clip(page, b) for b in boxes]
            group = f"{experiment}-{letter}"
            if (values[0] != group or values[1] not in {"SLM", "Wrought"}
                    or any(value not in {"Yes", "No"} for value in values[2:5])
                    or not re.fullmatch(r"None|\d+(?:\.\d+)?", values[5])
                    or values[6] not in {"X", "Z", "--"}):
                raise ValueError(f"ZANG_TABLE1_ROW_UNRESOLVED:{group}")
            cells = [{"row_id": group, "column_id": col, "header": label, "bbox": b,
                      "header_bbox": hdr, "raw": raw, "unit": "mm" if col == "prefabricated_defect" else None}
                     for col, label, b, hdr, raw in zip(columns[1:], labels[1:], boxes, header_boxes[1:], values)]
            result[group] = {"kind": "table", "label": "Table 1", "row_id": group, "cells": cells,
                             "merged_cells": [merges[-1]], "bbox": [xs[0], 237, xs[-1], 379],
                             "coordinate_system": "PDF points, origin at top-left"}
    return result


def _li_figure3(page, group):
    caption = [97, 729, 499, 765]
    panels = {"HC": [165, 505, 439, 577], "HU": [165, 577, 439, 657], "DU": [165, 657, 439, 729]}
    layout, text = _figure(page, "Figure 3", caption, [155, 503, 439, 729])
    if group not in panels or _norm(f"({dict(HC='a', HU='b', DU='c')[group]})") not in _norm(text):
        raise ValueError("LI_FIGURE3_PANEL_UNRESOLVED")
    return dict(layout, panel_bbox=panels[group], panel_id=group,
                binding_basis="Dimensions transcribed from matching image panel of the verified PDF version")


def _han_table(page):
    table_box = [70.7, 722.5, 525, 763.3]
    if "micro-ct" not in _norm(_clip(page, (224, 723, 273.3, 749.5))):
        raise ValueError("UNCONFIRMED_MICRO_CT_HEADER")
    headers = ("No.", "MPa", "R", "N", "Micro-CT", "μm", "μm", "MPa", "MPa")
    footnotes = []
    cells = []
    quotes = []
    for index, (field, label, unit, expected) in enumerate(_HAN_COLUMNS):
        left, right = _HAN_X[index:index+2]
        header_box = [left, 724 if index < 5 else 734, right, 750]
        box = [left, 749.5, right, 763.3]
        raw = _clip(page, box)
        header = _clip(page, header_box)
        if _norm(expected) != _norm(raw) or _norm(headers[index]) not in _norm(header):
            raise ValueError(f"TABLE_CELL_UNRESOLVED:{field}:{raw!r}:{header!r}")
        entry = {"field": field, "header": label, "unit": unit, "raw": raw,
                 "row": 0, "column": index, "bbox": box, "header_bbox": header_box}
        if field == "micro_ct":
            spans = [span for block in page.get_text("dict", clip=box)["blocks"]
                     for line in block.get("lines", []) for span in line["spans"]]
            if not any(span["text"].strip() == "1" and span["flags"] & 1 for span in spans):
                raise ValueError("TABLE_CHECK_MARK_SUPERSCRIPT_UNRESOLVED")
            entry.update(value={"scanned": True, "scan_setting_group": 1}, superscript="1")
            footnotes.append({"applies_to": field, "physical_page": 7,
                              "meaning": "check mark = CT scanned; superscript = Table 1 scan setting group"})
        else:
            entry["value"] = float(expected) if field == "nominal_stress_ratio" else int(expected.replace(",", ""))
        quotes.append(raw)
        cells.append(entry)
    merged_bbox = [273.4, 723, 524.6, 734.6]
    merged = _clip(page, merged_bbox)
    if "dominantdefectatfatiguecrackinitiationsite" not in _norm(merged):
        raise ValueError("TABLE_MERGED_HEADER_UNRESOLVED")
    facts = {cell["field"]: cell["value"] for cell in cells}
    stresses = {
        "nominal_MPa_computed": stress_values(facts["nominal_maximum_stress"], unit="MPa",
                                             ratio=facts["nominal_stress_ratio"]),
        "FEM_local_MPa_computed": stress_values(facts["fem_local_maximum_stress"], unit="MPa",
                                               minimum=facts["fem_local_minimum_stress"]),
    }
    return {"kind": "table", "label": "Table 2", "bbox": table_box, "cells": cells,
            "merged_headers": [{"raw": merged, "columns": [5, 6, 7, 8], "bbox": merged_bbox}],
            "footnotes": footnotes, "stress_calculations": stresses}, _clip(page, table_box)


def _figure(page, label, caption, graph, legend=None, terms=()):
    title = _clip(page, caption)
    if _norm(label) not in _norm(title):
        raise ValueError("FIGURE_CAPTION_UNRESOLVED")
    structure = {"kind": "figure", "label": label, "caption_bbox": caption,
                 "plot_bbox": graph, "caption_text": title}
    if legend:
        legend_text = _clip(page, legend)
        # These regions were located from the rendered page, then rechecked
        # against their physical coordinates. No linear text ordering is used.
        if not (max(legend[1], graph[1]) < min(legend[3], graph[3])
                and legend[3] < caption[1]
                and graph[3] < caption[1]
                and all(_norm(term) in _norm(legend_text) for term in terms)):
            raise ValueError("FIGURE_LEGEND_ASSOCIATION_UNRESOLVED")
        structure.update(legend_bbox=legend, legend_text=legend_text,
                         binding_basis="same plot band above matched caption, rendered-page reviewed")
        title += "\n" + legend_text
    return structure, title


def _layout(page, feature):
    if feature == "han_table2":
        return _han_table(page)
    if feature == "yi_figure139":
        return _figure(page, "Fig. 139", [195, 435, 398, 450], [88, 150, 383, 420],
                       [421, 148, 496, 420], ("P2-HIP", "P3-HIP", "P3-SR", "YZ-overload", "ZY-constant"))
    if feature == "acquesta_table4":
        box = [48, 310, 287, 453]
        text = _clip(page, box)
        if "table4" not in _norm(text) or "301,967" not in text:
            raise ValueError("TABLE_4_UNRESOLVED")
        return {"kind": "table", "label": "Table 4", "bbox": box}, text
    if feature == "acquesta_figure11b":
        return _figure(page, "Fig. 11", [48, 696, 550, 725], [306, 473, 543, 679])
    return None, ""


def _excerpt(text, anchors):
    compact = _norm(text)
    if not all(_norm(anchor) in compact for anchor in anchors):
        raise ValueError("STRUCTURED_SOURCE_ANCHOR_MISSING")
    if len(text) <= 2000:
        return text.strip()
    # Select compact windows around the actual anchor words. If extraction
    # changed its line breaks, use normalization to locate the line span.
    lines = text.splitlines(keepends=True)
    indices = set()
    for anchor in anchors:
        for index in range(len(lines)):
            if _norm(anchor) in _norm("".join(lines[index:index+5])):
                indices.update(range(max(0, index-2), min(len(lines), index+10)))
                break
    if not indices:
        raise ValueError("STRUCTURED_SOURCE_ANCHOR_WINDOW_UNRESOLVED")
    return "".join(lines[min(indices):max(indices)+1]).strip()


@lru_cache(maxsize=64)
def _read_document(path, digest, stat_key, pid):
    import fitz
    records = defaultdict(list)
    errors = []
    with fitz.open(path) as pdf:
        zang = None
        for entry in _catalog()[pid]["records"]:
            n = entry["physical_page"]
            try:
                page = pdf[n - 1]
                excerpt = _excerpt(page.get_text(), entry["anchors"])
                layout, spatial_quote = _layout(page, entry.get("feature"))
                if pid == "PAPER_3576570D39051039" and n == 4:
                    if zang is None:
                        zang = _zang_table1(page)
                    group = entry.get("group_id")
                    if group:
                        layout = zang[group]
                        if "maximum stress of 700 MPa and 750 MPa" not in " ".join(page.get_text().split()):
                            raise ValueError("ZANG_HCF_STRESS_LEVELS_UNRESOLVED")
                        entry = dict(entry, fields=dict(entry["fields"], nominal_maximum_stresses_MPa=[700, 750]))
                    else:
                        for fcg_group, fcg_layout in zang.items():
                            if not fcg_group.startswith("FCG-"):
                                continue
                            fields = dict(entry["fields"])
                            fields.update({cell["column_id"]: cell["raw"] for cell in fcg_layout["cells"]})
                            layout_receipt = dict(fcg_layout, pdf_sha256=digest, physical_page=n)
                            records[n].append((dict(entry, group_id=fcg_group, paper_id=pid, specimen_id=None,
                                pdf_sha256=digest, layout=layout_receipt, fields=fields, conditions=entry["fields"],
                                summary=f'{fcg_group}：{fields["manufacturing"]}，HIP {fields["hip"]}，取向 {fields["orientation"]}。'), excerpt))
                if pid == "PAPER_447C966034120E72" and n == 3:
                    layout = _li_figure3(page, entry["group_id"])
                if layout is not None:
                    layout["physical_page"] = n
                    layout["pdf_sha256"] = digest
                    layout["coordinate_system"] = "PDF points, origin at top-left"
                text = spatial_quote or excerpt
                if entry.get("feature") == "acquesta_figure11b":
                    text = excerpt + "\n" + spatial_quote
                scope = {name: entry.get("fields", {}).get(name, "UNKNOWN") for name in CONDITION_FIELDS}
                if entry.get("shared_method"):
                    scope["shared_method"] = {**entry["shared_method"], "physical_page": n,
                                              "pdf_sha256": digest}
                records[n].append((dict(entry, paper_id=pid, specimen_id=entry.get("specimen_id"),
                                          pdf_sha256=digest, conditions=scope, layout=layout), text))
            except (IndexError, ValueError) as exc:
                errors.append({"paper_id": pid, "physical_page": n, "reason": str(exc)})
    return dict(records), errors


def augment_retrieval(question, found, base_dir, top_k):
    """Add bounded exact-version pages for explicitly identified records."""
    catalog = _catalog()
    target_ids = [pid for pid in catalog if re.search(r"(?<![A-Z0-9_-])" + re.escape(pid)
                                                        + r"(?![A-Z0-9_-])", question, re.I)]
    if not target_ids or not found.get("snapshot") or not found.get("results"):
        return found
    from src.scientific_graph.literature import membership_snapshot
    from src import read_completed_rag as ext
    from src.outbound_evidence import validate_outbound_prompt
    snapshot = membership_snapshot(base_dir)
    if snapshot["signature"] != found["snapshot"]:
        raise ValueError("SOURCE_SNAPSHOT_CHANGED_RETRY")
    inventory = ext.read(Path(snapshot["extension_release"]) / "inventory.json")
    members = {(row["paper_id"], row["file_hash_sha256"]): row for row in inventory["members"]}
    members.update({(row["document_id"], row["sha256"]): dict(row, paper_id=row["document_id"],
                       source_pdf_path=row["local_file_path"]) for row in snapshot["formal_rows"]})
    constraints = found.get("source_address_contract") or {}
    wanted_pages = set(constraints.get("physical_pages") or ())
    curated = []
    errors = []
    for pid in target_ids:
        digest = catalog[pid]["pdf_sha256"]
        if constraints.get("pdf_sha256") and digest not in constraints["pdf_sha256"]:
            continue
        member = members.get((pid, digest))
        if not member:
            errors.append({"paper_id": pid, "reason": "EXACT_STRUCTURED_VERSION_NOT_CURRENT"})
            continue
        try:
            path = verified_pdf_path(member["source_pdf_path"], digest, base_dir)
            info = path.stat()
            pages, failed = _read_document(str(path), digest, (info.st_size, info.st_mtime_ns), pid)
            errors.extend(failed)
        except (OSError, ValueError) as exc:
            errors.append({"paper_id": pid, "reason": type(exc).__name__})
            continue
        def priority(n):
            tags = " ".join(str(record.get("feature") or "") for record, _ in pages[n])
            wants_local = bool(re.search(r"121|Table\s*2|试件121|应力幅", question, re.I))
            want_result = bool(re.search(r"Table\s*4|Fig(?:ure)?\s*11|右删失|Table\s*1|sample\s*14|试件\s*14", question, re.I))
            has_result = n in {5, 6, 11} and (pid.startswith(("PAPER_FC8312","PAPER_883C","PAPER_447C")))
            return (not ((wants_local and "han_table2" in tags) or (want_result and has_result)), n)
        own = []
        for n in sorted(pages, key=priority):
            if wanted_pages and n not in wanted_pages:
                continue
            records, excerpts = zip(*pages[n])
            distinct_excerpts = list(dict.fromkeys(excerpts))
            excerpt = "\n\n".join(distinct_excerpts)
            try:
                validate_outbound_prompt(excerpt)
            except RuntimeError:
                errors.append({"paper_id": pid, "physical_page": n, "reason": "SOURCE_POLICY"})
                continue
            ref = next((row for row in found["results"] if row["paper_id"] == pid
                        and row["page_number"] == n and row["file_hash_sha256"] == digest), {})
            own.append(dict(ref, paper_id=pid, file_hash_sha256=digest, page_number=n,
                            doc_id=ref.get("doc_id") or f"PDF_LAYOUT:{pid}:{digest[:12]}:{n}",
                            source_pdf_path=str(path), title=member["title"], doi=member.get("doi"),
                            source_status="LITERATURE_SOURCE", source_lane="VERIFIED_PDF_STRUCTURE",
                            source_analysis_only=True, scientific_fact_usable=False, l3_eligible=False,
                            context_excerpt=excerpt, original_text=excerpt, context_truncated=True,
                            method_quote_segments=distinct_excerpts,
                            comparability=ref.get("comparability") or {}, structured_evidence=list(records),
                            structured_binding_verified=True, graph_source=False))
        curated.append(own)
    rows = []
    # Round-robin by paper: a comparison always retains both sides.
    for index in range(max((len(own) for own in curated), default=0)):
        rows.extend(own[index] for own in curated if index < len(own))
    keys = {(r["paper_id"], r["file_hash_sha256"], r["page_number"]) for r in rows}
    rows.extend(row for row in found["results"]
                if (row["paper_id"], row["file_hash_sha256"], row["page_number"]) not in keys)
    rows = [dict(row, citation_id=f"S{i}") for i, row in enumerate(rows[:min(12, top_k)], 1)]
    return dict(found, results=rows, structured_source_audit={"errors": errors,
        "verified_count": sum(len(row.get("structured_evidence", [])) for row in rows)})
