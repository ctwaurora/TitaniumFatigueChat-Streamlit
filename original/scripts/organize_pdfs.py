"""
organize_pdfs.py — Classify and move existing PDFs into type-specific folders,
update candidate_papers.csv and literature_database.csv with correct paths.

Usage:
    python scripts/organize_pdfs.py
"""

import csv
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
PAPERS_DIR = BASE_DIR / "papers"
DATA_DIR = BASE_DIR / "data"

# ── Classification rules for filename matching ──

TYPE_RULES = [
    {
        "folder": "reviews",
        "keywords": [
            "review", "overview", "state of the art", "perspective", "survey",
            "holistic review",
        ],
    },
    {
        "folder": "pore_fatigue_life",
        "keywords": [
            "pore", "porosity", "defect", "fatigue life", "nf", "cycles to failure",
            "crack initiation", "fatigue performance", "high cycle fatigue",
            "very high cycle", "vhcf", "life prediction",
        ],
    },
    {
        "folder": "micro_ct_defects",
        "keywords": [
            "micro-ct", "computed tomography", "x-ray", "microtomography",
            "porosity defect", "keyhole", "lack-of-fusion",
        ],
    },
    {
        "folder": "surface_roughness",
        "keywords": [
            "surface roughness", "surface condition", "as-built surface",
            "surface post", "surface finishing", "surface treatment",
            "shot peening", "hirtisation",
        ],
    },
    {
        "folder": "hip_heat_treatment",
        "keywords": [
            "hip", "hot isostatic pressing", "heat treatment", "annealing",
            "stress relief", "solution treatment", "aging",
        ],
    },
    {
        "folder": "fcgr_paris_law",
        "keywords": [
            "crack growth", "fcgr", "da/dn", "paris law", "crack propagation",
            "crack growth rate", "threshold", "delta k",
        ],
    },
    {
        "folder": "defect_tolerance_models",
        "keywords": [
            "murakami", "kitagawa", "el haddad", "defect tolerance",
            "fatigue limit", "threshold model",
        ],
    },
    {
        "folder": "ai_materials_fatigue",
        "keywords": [
            "machine learning", "neural network", "data-driven",
            "artificial intelligence", "机器学习",
        ],
    },
]


def classify_filename(filename: str) -> str:
    """Classify a PDF filename into a target folder."""
    text = filename.lower().replace(".pdf", "").replace("_", " ").replace("-", " ")

    # Check each rule
    for rule in TYPE_RULES:
        for kw in rule["keywords"]:
            if kw in text:
                return rule["folder"]

    # Fallback: check for common fatigue keywords
    fatigue_keywords = ["fatigue", "ti-6al-4v", "ti64", "titanium", "l-pbf", "slm"]
    if any(kw in text for kw in fatigue_keywords):
        return "pore_fatigue_life"  # best guess for generic fatigue papers

    return "other"


def build_title_variants(title: str) -> List[str]:
    """Build possible filename variants from a title."""
    # Remove special chars, truncate
    clean = re.sub(r"[^\w\s]", " ", title)
    clean = re.sub(r"\s+", " ", clean).strip()

    variants = [title, clean]

    # Add shortened versions
    words = clean.split()
    if len(words) > 6:
        variants.append(" ".join(words[:8]))
        variants.append(" ".join(words[:6]))
        variants.append(" ".join(words[:4]))

    return list(set(variants))


def match_pdf_to_entry(pdf_path: Path, csv_title: str) -> bool:
    """Check if a PDF filename matches a CSV entry title."""
    pdf_stem = pdf_path.stem.lower()
    pdf_stem = re.sub(r"[^\w\s]", " ", pdf_stem)
    pdf_stem = re.sub(r"\s+", " ", pdf_stem).strip()

    csv_lower = csv_title.lower()
    csv_clean = re.sub(r"[^\w\s]", " ", csv_lower)
    csv_clean = re.sub(r"\s+", " ", csv_clean).strip()

    # Direct substring match
    if len(csv_clean) > 20 and (csv_clean[:30] in pdf_stem or pdf_stem[:30] in csv_clean):
        return True

    # Word overlap
    pdf_words = set(pdf_stem.split())
    csv_words = set(csv_clean.split())
    common = pdf_words & csv_words
    if len(common) >= max(len(pdf_words), len(csv_words)) * 0.4:
        return True

    return False


def organize_pdfs():
    """Main: classify and move PDFs, update CSVs."""
    # Step 1: Find all PDFs in papers/ and subdirs
    all_pdfs = list(PAPERS_DIR.glob("*.pdf"))
    for subdir in PAPERS_DIR.iterdir():
        if subdir.is_dir():
            all_pdfs.extend(subdir.glob("*.pdf"))

    print(f"Total PDFs found: {len(all_pdfs)}")

    # Separate: those in root vs already in subdirs
    root_pdfs = [p for p in all_pdfs if p.parent == PAPERS_DIR]
    subdir_pdfs = [p for p in all_pdfs if p.parent != PAPERS_DIR]
    print(f"  Root PDFs (need classification): {len(root_pdfs)}")
    print(f"  Already in subdirs: {len(subdir_pdfs)}")

    # Step 2: Classify and move root PDFs
    moved = []
    for pdf in root_pdfs:
        target_folder = classify_filename(pdf.name)
        target_dir = PAPERS_DIR / target_folder
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / pdf.name

        if not target_path.exists():
            shutil.move(str(pdf), str(target_path))
            print(f"  Moved: {pdf.name} -> {target_folder}/")
        else:
            print(f"  EXISTS: {target_path.name} already in {target_folder}/")

        moved.append(target_path)

    # Step 3: Scan all PDFs now in subdirs
    all_organized = list(PAPERS_DIR.glob("*/*.pdf"))
    print(f"\nOrganized PDFs in subdirs: {len(all_organized)}")

    # Per-folder counts
    folder_counts = {}
    for pdf in all_organized:
        folder = pdf.parent.name
        folder_counts[folder] = folder_counts.get(folder, 0) + 1

    print("\nPDFs per folder:")
    for folder, count in sorted(folder_counts.items(), key=lambda x: -x[1]):
        print(f"  papers/{folder}/ : {count} PDFs")

    # Step 4: Update candidate_papers.csv with local_path
    cand_path = DATA_DIR / "candidate_papers.csv"
    if cand_path.exists():
        rows = []
        with open(cand_path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            for row in reader:
                title = row.get("title_original", "") or row.get("title_verified", "")
                doi = row.get("doi", "")

                # Try to match a PDF
                found_pdf = None
                for pdf in all_organized:
                    if match_pdf_to_entry(pdf, title):
                        found_pdf = pdf
                        break

                if found_pdf:
                    row["local_path"] = str(found_pdf)
                    row["download_status"] = "downloaded"
                    row["storage_folder"] = found_pdf.parent.name
                else:
                    if row.get("pdf_url") and not row.get("local_path"):
                        row["download_status"] = "metadata_only"
                    elif not row.get("local_path"):
                        row["download_status"] = "manual_download_needed"

                    # Also check for files that disappeared
                    if row.get("download_status") == "downloaded" and row.get("local_path"):
                        lp = Path(row["local_path"])
                        if not lp.exists():
                            row["download_status"] = "missing_file"
                            row["local_path"] = ""

                rows.append(row)

        with open(cand_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nUpdated candidate_papers.csv: {len(rows)} rows")

    # Step 5: Update literature_database.csv
    lit_path = DATA_DIR / "literature_database.csv"
    if lit_path.exists():
        rows = []
        with open(lit_path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            for row in reader:
                title = row.get("title", "")
                # Try to match a PDF
                found_pdf = None
                for pdf in all_organized:
                    if match_pdf_to_entry(pdf, title):
                        found_pdf = pdf
                        break
                if found_pdf:
                    row["local_path"] = str(found_pdf)
                    row["download_status"] = "downloaded"
                    # Also update storage_folder if empty
                    if not row.get("storage_folder"):
                        row["storage_folder"] = found_pdf.parent.name
                else:
                    if row.get("pdf_url") and not row.get("local_path"):
                        row["download_status"] = "metadata_only"
                    elif row.get("download_status") == "downloaded":
                        # Check if file still exists
                        lp = row.get("local_path", "")
                        if lp and not Path(lp).exists():
                            row["download_status"] = "missing_file"
                            row["local_path"] = ""

                rows.append(row)

        # Add storage_folder to fields if missing
        if "storage_folder" not in fields:
            fields = list(fields) + ["storage_folder"]

        with open(lit_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Updated literature_database.csv: {len(rows)} rows")

    # Summary
    print(f"\n{'='*50}")
    print(f"ORGANIZATION SUMMARY")
    print(f"{'='*50}")
    print(f"Total PDFs: {len(all_organized)}")
    print(f"Root PDFs moved: {len(moved)}")
    for folder, count in sorted(folder_counts.items(), key=lambda x: -x[1]):
        pct = count / max(len(all_organized), 1) * 100
        print(f"  papers/{folder}/ : {count} ({pct:.0f}%)")

    # Stats for report
    n_downloaded = 0
    n_metadata = 0
    n_missing = 0
    n_manual = 0

    if cand_path.exists():
        with open(cand_path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                ds = row.get("download_status", "")
                if ds == "downloaded":
                    n_downloaded += 1
                elif ds == "metadata_only":
                    n_metadata += 1
                elif ds == "missing_file":
                    n_missing += 1
                elif ds == "manual_download_needed":
                    n_manual += 1

    print(f"\nCSV download_status summary:")
    print(f"  Downloaded: {n_downloaded}")
    print(f"  Metadata only: {n_metadata}")
    print(f"  Missing file: {n_missing}")
    print(f"  Manual download needed: {n_manual}")

    return {
        "total_pdfs": len(all_organized),
        "folder_counts": folder_counts,
        "n_downloaded": n_downloaded,
        "n_metadata": n_metadata,
        "n_missing": n_missing,
        "n_manual": n_manual,
    }


if __name__ == "__main__":
    organize_pdfs()
