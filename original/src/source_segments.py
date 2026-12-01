"""Lossless, ordered extraction spans; previews never act as provenance."""
from hashlib import sha256


def segment_provenance(segment_map, ids):
    keys=list(segment_map)
    if not ids or len(set(ids))!=len(ids) or any(i not in segment_map for i in ids):
        raise ValueError('INVALID_SEGMENT_IDS')
    indices=[keys.index(i) for i in ids]
    if indices!=sorted(indices):raise ValueError('OUT_OF_ORDER_SEGMENTS')
    offsets={};cursor=0
    for key,text in segment_map.items():
        offsets[key]=(cursor,cursor+len(text));cursor+=len(text)
    spans=[dict(segment_id=i,text=segment_map[i],start=offsets[i][0],end=offsets[i][1],
        sha256=sha256(segment_map[i].encode()).hexdigest()) for i in ids]
    contiguous=indices==list(range(indices[0],indices[-1]+1))
    quote=('' if contiguous else '\n[… non-contiguous source span …]\n').join(s['text'] for s in spans)
    return dict(source_quote=quote,source_quote_preview=quote[:80],source_segments=spans,
                source_segments_contiguous=contiguous,source_span_sha256=[s['sha256'] for s in spans])
