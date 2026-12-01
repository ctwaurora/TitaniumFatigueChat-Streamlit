"""Literal PDF-version addressing, independent of semantic retrieval."""
import re


def requested_pdf_identity(question, members):
    hashes={s.lower() for s in re.findall(r'(?<![a-fA-F0-9])[a-fA-F0-9]{64}(?![a-fA-F0-9])',question)}
    matched={m['paper_id'] for m in members if str(m.get('file_hash_sha256','')).lower() in hashes}
    pages={int(p) for p in re.findall(r'(?:物理页|PDF\s*(?:页序|页|p\.?))\s*[:：]?\s*(\d+)',question,re.I)}
    # UI labels explicitly contain page and section. This is not a record ID.
    pages.update(int(p) for p in re.findall(r'(\d+)\s*[·•]\s*unclassified',question,re.I))
    if re.search(r'首页|封面|DOI核验|版本信息',question,re.I):pages.add(1)
    return hashes,matched,pages
