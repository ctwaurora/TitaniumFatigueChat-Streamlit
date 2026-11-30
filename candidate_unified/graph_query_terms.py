"""Exact bilingual search aliases; these are retrieval terms, not assertions."""

SOURCE_TERMS = {
    '孔隙': ('孔隙', 'pore', 'pores', 'porosity', 'porosities'),
    '孔隙缺陷': ('孔隙缺陷', 'pore', 'pores', 'porosity', 'porosities'),
    '未熔合': ('lack of fusion', 'lack-of-fusion','未熔合'),
    '缺陷': ('defect','缺陷'),
    '裂纹萌生': ('裂纹萌生', 'crack initiation', 'crack nucleation'),
    '疲劳寿命': ('疲劳寿命', 'fatigue life', 'cycles to failure'),
    '应力比': ('应力比', 'stress ratio'),
}


def source_query_terms(query):
    normalized = query.strip().casefold()
    return SOURCE_TERMS.get(normalized, (normalized,))
