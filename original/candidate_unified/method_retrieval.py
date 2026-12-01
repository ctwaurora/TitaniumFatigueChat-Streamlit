"""Bounded source-local loading-method lookup in already identified papers."""
from __future__ import annotations

import re
import unicodedata

from candidate_unified.method_mentions import loading_mentions


HINTS = {
    'FOUR_POINT_BENDING': ('%bend%', '%弯曲%', '%曲げ%'),
    'THREE_POINT_BENDING': ('%bend%', '%弯曲%', '%曲げ%'),
    'AXIAL_LOADING': ('%axial%', '%轴向%', '%軸%'),
    'STRESS_CONTROL': ('%control%', '%应力控制%', '%応力制御%'),
    'STRAIN_CONTROL': ('%control%', '%应变控制%', '%ひずみ制御%'),
}

_ACTION = re.compile(
    r"\b(?:tests?|testing)\b.{0,90}\b(?:conducted|performed|carried out|evaluated|applied|used)\b"
    r"|\b(?:conducted|performed|carried out|evaluated|applied|used)\b"
    r".{0,90}\b(?:tests?|testing)\b"
    r"|\b(?:fatigue (?:tests?|testing) (?:was|were)|control mode was|fatigue was evaluated)\b"
    r"|\b(?:specimens?|samples?) were subjected to\b.{0,100}\bfatigue\b",
    re.I | re.S,
)
_SECONDARY = re.compile(
    r"\b(?:et al\.|previous(?:ly)?|prior|other studies|others under|"
    r"reported by|according to|literature|reviewed)\b|"
    r"\b(?:references?|refs?)\s*\[?\d|等人|先行研究", re.I
)
_COMPARISON = re.compile(r"\b(?:compared? (?:with|to)|comparison (?:with|to)|versus)\b|との比較|と比較", re.I)
_SIMULATION = re.compile(r"\b(?:simulat(?:ion|ions|ed|ing)|finite.element|numerical model|FEA)\b|模拟|シミュレーション", re.I)
_GEOMETRY = re.compile(r"\b(?:axial loading axis|loading axis|axial direction)\b", re.I)
_STATIC_BENDING = re.compile(r"\bstatic\s+(?:three|four|3|4)[-\s]*point[-\s]*bend", re.I)
_METHOD_SECTION = {"methods", "materials_and_methods", "experimental", "experiment"}


def method_context(source, mention):
    """Rank local source context; no class verifies a group or PDF method claim."""
    raw = source.get('original_text') or ''
    start, end = mention['start'], mention['end']
    before = raw[max(0, start - 450):start]
    after = raw[end:min(len(raw), end + 200)]
    local = unicodedata.normalize('NFKC', before + raw[start:end] + after)
    local = re.sub(r'(?<=\w)-\s*\n\s*(?=\w)', '', local)
    local = re.sub(r'\s+', ' ', local)
    sentence_before = before.rsplit('.', 1)[-1]
    sentence_after = after.split('.', 1)[0]
    sentence = unicodedata.normalize('NFKC', sentence_before + raw[start:end] + sentence_after)
    sentence = re.sub(r'(?<=\w)-\s*\n\s*(?=\w)', '', sentence)
    sentence = re.sub(r'\s+', ' ', sentence)
    section = str(source.get('section') or '').casefold()
    role = str(source.get('extraction_role') or '').casefold()
    if _SIMULATION.search(sentence):
        return 'NON_EXPERIMENTAL_SIMULATION', 0
    if (mention['kind'] in {'THREE_POINT_BENDING', 'FOUR_POINT_BENDING'}
            and _STATIC_BENDING.search(raw[max(0, start - 20):end])):
        return 'STATIC_BENDING_NOT_FATIGUE_METHOD', 0
    if mention['kind'] == 'AXIAL_LOADING' and _GEOMETRY.search(sentence):
        return 'GEOMETRY_NOT_TEST_METHOD', 0
    if _COMPARISON.search(sentence):
        return 'COMPARISON_NOT_METHOD_EVIDENCE', 0
    if _SECONDARY.search(sentence) or role in {'background', 'context'}:
        return 'SECONDARY_OR_BACKGROUND', 0
    if section == 'abstract' or re.match(r'\s*abstract\b', raw, re.I):
        return 'ABSTRACT_SELF_REPORT', 1
    if role in {'authorship', 'figure_caption', 'objective', 'processing'}:
        return 'UNRESOLVED_CONTEXT', 1
    if (mention['kind'] in {'THREE_POINT_BENDING', 'FOUR_POINT_BENDING'}
            and re.search(r'\bfatigue samples\b', local, re.I)
            and re.search(r'\bmounted in (?:three|four|3|4)[- ]point bend', sentence, re.I)
            and re.search(r'\bfatigue loading was completed\b', local, re.I)):
        return 'POTENTIAL_PRIMARY_FATIGUE_METHOD', 3 if section in _METHOD_SECTION else 2
    if 'fatigue' in local.casefold() and _ACTION.search(local):
        return 'POTENTIAL_PRIMARY_FATIGUE_METHOD', 3 if section in _METHOD_SECTION else 2
    return 'UNRESOLVED_CONTEXT', 1


def retrieve_method_sources(adapter, paper_ids, modes, *, max_papers=4,
                            max_per_paper=2, max_candidates_per_paper=256):
    """Return literal graph-source mentions, never inferred group assignments."""
    selected = list(dict.fromkeys(paper_ids))
    requested = list(dict.fromkeys(modes))
    if (not 1 <= max_papers <= 8 or not 1 <= max_per_paper <= 3
            or not 1 <= max_candidates_per_paper <= 256
            or not selected or len(selected) > max_papers or not requested or any(
                mode not in HINTS for mode in requested)):
        raise ValueError('Invalid bounded paper or method request')
    hints = list(dict.fromkeys(hint for mode in requested for hint in HINTS[mode]))
    predicate = ' OR '.join('words LIKE ?' for _ in hints)
    per_paper = {}
    for pid in selected:
        if pid not in adapter.papers:
            per_paper[pid] = {'status': 'PAPER_NOT_IN_PUBLISHED_GRAPH', 'sources': []}
            continue
        ids = adapter.db.execute(
            'SELECT id FROM source WHERE paper=? AND ok=1 AND (' + predicate +
            ') ORDER BY page,id LIMIT ?', (pid, *hints, max_candidates_per_paper + 1)).fetchall()
        truncated = len(ids) > max_candidates_per_paper
        found = {mode: [] for mode in requested}
        for (eid,) in ids[:max_candidates_per_paper]:
            source = adapter.sources[eid]
            for mention in loading_mentions(source['original_text']):
                mode = mention['kind']
                if mode not in found:
                    continue
                context_status, rank = method_context(source, mention)
                item = {'source_id': eid, 'paper_id': pid,
                        'pdf_sha256': source['file_hash_sha256'],
                        'physical_page': source['page_number'],
                        'phrase': mention['phrase'],
                        'group_binding_status': source.get('experiment_binding_status')
                                                or 'UNRESOLVED_GROUP_ATTRIBUTION',
                        'evidence_status': mention['status'],
                        'context_status': context_status,
                        'source_section': source.get('section') or 'unclassified'}
                if not any(row[1]['source_id'] == eid for row in found[mode]):
                    found[mode].append((rank, item))
        for mode in requested:
            found[mode] = [item for _, item in sorted(
                found[mode], key=lambda row: (-row[0], row[1]['physical_page'],
                                               row[1]['source_id']))[:max_per_paper]]
        per_paper[pid] = {
            'status': 'SOURCE_MENTIONS_FOUND' if any(found.values()) else (
                'MISSING_WITH_TRUNCATED_SOURCE_SCAN' if truncated
                else 'NO_MATCH_IN_GRAPH_SOURCE_EXCERPTS'),
            'sources': found, 'candidate_sources_scanned': min(len(ids), max_candidates_per_paper),
            'source_scan_truncated': truncated,
            'missing_modes': [mode for mode, rows in found.items() if not rows],
        }
    return {'graph_version': adapter.version, 'requested_modes': requested,
            'papers': per_paper,
            'scope': 'SOURCE_LOCAL_MENTION_NOT_EXPERIMENT_GROUP_VERIFICATION'}
