"""Cross-check a promoted checkpoint's bibliography without mutating Active data.

Crossref is tried first for Crossref DOIs; DataCite handles arXiv/DataCite DOIs.
The output is an audit, not an automatic ``metadata_verified=True`` update.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import quote

import requests


ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "TitaniumFatigueChat/1.2 (scholarly metadata audit; local corpus)"
CYRILLIC_TO_LATIN = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ы": "y", "э": "e", "ю": "yu", "я": "ya", "ь": "", "ъ": "",
})


def jsonl(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def normalized(value: str) -> str:
    plain = re.sub(r"<[^>]+>", " ", html.unescape(str(value or "")))
    plain = unicodedata.normalize("NFKD", plain.casefold().translate(CYRILLIC_TO_LATIN))
    plain = "".join(char for char in plain if not unicodedata.combining(char))
    return " ".join(re.findall(r"[\w]+", plain, flags=re.UNICODE))


def first_surname(value: str) -> str:
    author = re.split(r"\s*;\s*|\s+and\s+", value.strip(), maxsplit=1)[0]
    if "," in author:
        return normalized(author.split(",", 1)[0])
    return normalized(author.split()[-1] if author.split() else "")


def fetch_json(session: requests.Session, url: str) -> tuple[int, dict]:
    try:
        response = session.get(url, timeout=20)
        if response.status_code == 404:
            return 404, {}
        response.raise_for_status()
        return response.status_code, response.json()
    except (requests.RequestException, ValueError):
        return 0, {}


def provider_record(session: requests.Session, doi: str) -> tuple[str, int, dict, str]:
    safe_doi = quote(doi, safe="")
    crossref_url = f"https://api.crossref.org/works/{safe_doi}"
    status, payload = fetch_json(session, crossref_url)
    if status == 200 and isinstance(payload.get("message"), dict):
        work = payload["message"]
        years = set()
        for field in ("published-print", "published-online", "published", "issued"):
            for parts in work.get(field, {}).get("date-parts", []):
                if parts:
                    years.add(str(parts[0]))
        authors = work.get("author") or []
        return "Crossref", status, {
            "doi": work.get("DOI") or "", "title": (work.get("title") or [""])[0],
            "first_author_surname": (authors[0].get("family") or "") if authors else "",
            "author_count": len(authors), "years": sorted(years),
            "journal": (work.get("container-title") or [""])[0], "volume": work.get("volume") or "",
            "issue": work.get("issue") or "", "pages": work.get("page") or work.get("article-number") or "",
            "publication_type": work.get("type") or "",
        }, crossref_url
    datacite_url = f"https://api.datacite.org/dois/{safe_doi}"
    dc_status, dc_payload = fetch_json(session, datacite_url)
    if dc_status == 200 and isinstance(dc_payload.get("data", {}).get("attributes"), dict):
        attributes = dc_payload["data"]["attributes"]
        creators = attributes.get("creators") or []
        first_name = (creators[0].get("familyName") or creators[0].get("name") or "") if creators else ""
        dates = attributes.get("dates") or []
        years = {str(attributes.get("publicationYear") or "")}
        years.update(str(date.get("date") or "")[:4] for date in dates)
        titles = attributes.get("titles") or []
        return "DataCite", dc_status, {
            "doi": attributes.get("doi") or "", "title": (titles[0].get("title") or "") if titles else "",
            "first_author_surname": first_name, "author_count": len(creators),
            "years": sorted(year for year in years if year.isdigit()),
            "journal": attributes.get("publisher") or "", "volume": "", "issue": "", "pages": "",
            "publication_type": str(attributes.get("types") or ""),
        }, datacite_url
    return "NONE", max(status, dc_status), {}, f"{crossref_url} | {datacite_url}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--checkpoint", type=Path, help="JSONL promotion mapping")
    selection.add_argument("--active-missing-metadata", action="store_true", help="Audit Active rows lacking an explicit metadata-verified manifest flag")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    registry = {str(row["document_id"]): row for row in jsonl(ROOT / "data/system/active_formal_registry.jsonl")}
    manifest = {str(row.get("paper_id") or ""): row for row in jsonl(ROOT / "data/paper_manifest.jsonl")}
    if args.checkpoint:
        selected = list(jsonl(args.checkpoint))
    else:
        selected = [
            {"document_id": paper_id} for paper_id in registry
            if manifest.get(paper_id, {}).get("metadata_verified") is not True
            or not manifest.get(paper_id, {}).get("metadata_source")
        ]
    session = requests.Session()
    session.trust_env = False
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    rows = []
    for index, selected_row in enumerate(selected):
        paper_id = str(selected_row["document_id"])
        local = registry[paper_id]
        meta = manifest.get(paper_id, {})
        doi = str(local.get("doi") or "").strip().lower()
        provider, http_status, reference, source_url = provider_record(session, doi) if doi else ("NONE", 0, {}, "")
        similarity = round(SequenceMatcher(None, normalized(local.get("title") or ""), normalized(reference.get("title") or "")).ratio(), 4) if reference else 0.0
        local_author = first_surname(str(local.get("authors") or ""))
        provider_author = normalized(str(reference.get("first_author_surname") or ""))
        local_first_author_full = re.split(r"\s*;\s*|\s+and\s+", str(local.get("authors") or "").strip(), maxsplit=1)[0]
        local_first_normalized = normalized(local_first_author_full)
        local_author_tokens = set(local_first_normalized.split())
        author_match = bool(local_author and provider_author and (
            local_author == provider_author
            or provider_author in local_author_tokens
            or local_first_normalized.endswith(" " + provider_author)
            or local_first_normalized == provider_author
        ))
        author_order_ambiguous = bool(author_match and local_author != provider_author)
        local_year = str(local.get("year") or meta.get("year") or meta.get("publication_date") or "")[:4]
        years = reference.get("years") or []
        year_match = local_year in years if local_year.isdigit() and years else None
        doi_match = doi == str(reference.get("doi") or "").lower()
        conflicts = []
        if reference:
            if not doi_match:
                conflicts.append("DOI_MISMATCH")
            if similarity < 0.85:
                conflicts.append("TITLE_MISMATCH")
            if not author_match:
                conflicts.append("FIRST_AUTHOR_MISMATCH")
            if year_match is False:
                conflicts.append("YEAR_REVIEW")
        if not reference:
            verdict = "UNVERIFIABLE_ON_CROSSREF_DATACITE"
        elif any(item in conflicts for item in ("DOI_MISMATCH", "TITLE_MISMATCH", "FIRST_AUTHOR_MISMATCH")):
            verdict = "METADATA_REVIEW_REQUIRED"
        elif year_match is False or year_match is None or author_order_ambiguous:
            verdict = "CHECK_SUGGESTED"
        else:
            verdict = "VERIFIED_BY_REGISTRATION_AGENCY"
        row = {
            "document_id": paper_id, "doi": doi, "local_title": local.get("title") or "",
            "local_first_author": local_author, "local_year": local_year,
            "provider": provider, "provider_http_status": http_status, "provider_url": source_url,
            "provider_title": reference.get("title") or "", "provider_first_author": provider_author,
            "provider_years": ";".join(years), "provider_journal": reference.get("journal") or "",
            "provider_volume": reference.get("volume") or "", "provider_issue": reference.get("issue") or "",
            "provider_pages": reference.get("pages") or "", "provider_publication_type": reference.get("publication_type") or "",
            "title_similarity": similarity, "first_author_match": author_match,
            "author_name_order_ambiguous": author_order_ambiguous,
            "year_match": year_match, "doi_match": doi_match,
            "local_publication_stage": meta.get("publication_stage") or "",
            "verdict": verdict, "conflicts": ";".join(conflicts),
        }
        rows.append(row)
        print(f"{index + 1}/{len(selected)} {paper_id}: {verdict}", flush=True)
        time.sleep(0.3)
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "metadata_verification.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint_rows": len(rows), "verdict_counts": {status: sum(row["verdict"] == status for row in rows) for status in sorted({row["verdict"] for row in rows})},
        "mutated_active_registry": False, "metadata_source": "Crossref/DataCite registration-agency APIs",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
