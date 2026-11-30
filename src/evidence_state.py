"""Versioned read-only evidence receipts, independent of scientific certification.

The six state axes are deliberately independent. A byte-identical PDF and a
located quote never confirm a specimen, experiment group, or scientific claim.
Receipts retain original offsets and hashes, including layout normalization.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re

SCHEMA = 'evidence-state-1'


def digest(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def normalized_with_map(text):
    chars, offsets = [], []
    for index, char in enumerate(text):
        if char.isspace() or char == '\u00ad':
            continue
        chars.append(char); offsets.append(index)
    return ''.join(chars), offsets


def locate_quote(text, quote):
    """Only whitespace/soft-hyphen equivalence; no fuzzy or semantic matching."""
    if not quote or not quote.strip():
        return {'status':'UNRESOLVED', 'reason':'EMPTY_QUOTE'}
    exact = [m.start() for m in re.finditer(re.escape(quote), text)]
    if len(exact) == 1:
        begin=exact[0]; end=begin+len(quote); mode='EXACT'
    elif len(exact)>1:
        return {'status':'UNRESOLVED','reason':'AMBIGUOUS_QUOTE'}
    else:
        body, offsets=normalized_with_map(text); needle,_=normalized_with_map(quote)
        hits=[m.start() for m in re.finditer(re.escape(needle),body)] if needle else []
        if len(hits)!=1:
            return {'status':'UNRESOLVED','reason':'QUOTE_NOT_FOUND' if not hits else 'AMBIGUOUS_QUOTE'}
        begin=offsets[hits[0]]; end=offsets[hits[0]+len(needle)-1]+1; mode='WHITESPACE_AND_SOFT_HYPHEN_ONLY'
    return {'status':'VERIFIED','match_mode':mode,'start':begin,'end':end,
            'verbatim_page_slice':text[begin:end], 'slice_sha256':digest(text[begin:end]),
            'quote_sha256':digest(quote),'page_text_sha256':digest(text)}


def unknown_state(source, reason='NOT_CHECKED'):
    return {'schema':SCHEMA, 'evidence_id':source.get('doc_id') or source.get('evidence_id'),
        'paper_id':source.get('paper_id'),
        'pdf_sha256':source.get('file_hash_sha256') or source.get('pdf_sha256'),
        'physical_page':source.get('page_number') or source.get('physical_page'),
        'original_quote_sha256':digest(source.get('original_text') or source.get('quote') or ''),
        'pdf_identity':{'status':'UNKNOWN','reason':reason},
        'source_span':{'status':'UNRESOLVED','reason':reason},
        'experiment_role':{'status':'UNKNOWN','value':'UNKNOWN'},
        'experiment_group':{'status':'UNRESOLVED','reason':'NO_SAME_SPECIMEN_BINDING'},
        'condition_fields':{'status':'UNRESOLVED','confirmed':[],'mentions':[]},
        'scientific_certification':{'status':'NOT_INDEPENDENTLY_CERTIFIED'},
        'material_scope':{'status':'UNKNOWN'},'content_kind':'UNKNOWN',
        'numeric_pooling_allowed':False,'scientific_fact_usable':False,'issues':[]}


@lru_cache(maxsize=8)
def _pdf_hash(path, size, mtime_ns):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def _page_lines(page, text):
    result=[]
    cursor=0
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            value=''.join(span['text'] for span in line['spans'])
            # PyMuPDF text and dict retain the same extraction order. Match a
            # complete line, not a substring (0-P3 also occurs inside 90-P3).
            match=re.search(r'(?m)^'+re.escape(value)+r'(?=\r?$)',text[cursor:])
            if match:
                start=cursor+match.start();end=cursor+match.end();cursor=end
                result.append({'text':value,'bbox':list(line['bbox']),
                               'start':start,'end':end})
    return result


def classify_context(source, text, span, lines):
    """Conservative figure-legend recognition via quote geometry and caption.

    Keeps a legend mention distinct from the cited primary experiment. No
    nearest-sentence material inheritance and no numerical curve digitization.
    """
    selected=[line for line in lines if line['end']>span['start'] and line['start']<span['end']]
    quote=source.get('original_text') or source.get('quote') or ''
    info={'content_kind':'BODY_OR_LAYOUT_UNRESOLVED','selected_lines':selected,
          'experiment_role':{'status':'UNKNOWN','value':'UNKNOWN'},
          'material_scope':{'status':'UNKNOWN'},'issues':[]}
    # Multiple independent plot labels are required, rather than one R value.
    legend= len(re.findall(r'R\s*=\s*[-−+]?\d+(?:\.\d+)?\s*\[\d+\]',quote))>=2
    if legend and selected:
        bottom=max(row['bbox'][3] for row in selected)
        captions=[]
        for line in lines:
            if re.match(r'\s*Fig(?:ure)?\.?\s*\d+\.',line['text'],re.I) and 0<=line['bbox'][1]-bottom<=90:
                captions.append(line)
        if len(captions)==1:
            caption=captions[0]
            info.update(content_kind='FIGURE_LEGEND',caption=caption,
                experiment_role={'status':'IDENTIFIED_AUTOMATIC','value':'SECONDARY_FATIGUE_CRACK_GROWTH'
                    if re.search('crack propagation|crack growth',caption['text'],re.I)
                    else 'SECONDARY_FIGURE_DATA','basis':caption})
            if re.search(r'\b(?:IN\s*625|IN\s*718|Inconel\s*(?:625|718))\b',caption['text'],re.I):
                info['material_scope']={'status':'OUTSIDE_TITANIUM_SCOPE','material':re.search(
                    r'\b(?:IN\s*625|IN\s*718|Inconel\s*(?:625|718))\b',caption['text'],re.I)[0],
                    'basis':caption,'scope':'FIGURE_ONLY_NOT_WHOLE_PAPER'}
            elif re.search(r'Ti[-–]?6Al[-–]?4V|titanium',caption['text'],re.I):
                info['material_scope']={'status':'TITANIUM_MENTION','basis':caption}
            info['issues'].append('LEGEND_LABELS_ARE_NOT_PRIMARY_EXPERIMENT_GROUPS')
    elif re.search(r'\b(?:tensile|tension)\b',quote,re.I) and re.search(r'cycl|precondition',quote,re.I):
        info['issues'].append('TENSILE_VS_FATIGUE_ROLE_REQUIRES_SECTION_SCOPE')
    refs=set(re.findall(r'\[(\d+)\]',quote))
    claim=source.get('model_interpretation_unverified') or ''
    claimrefs=set(re.findall(r'\[(\d+)\]',claim))
    if claimrefs-refs:
        info['issues'].append('MODEL_CLAIM_CITATION_NOT_IN_BOUND_QUOTE')
    if selected and span['start']>min(row['start'] for row in selected):
        info['issues'].append('QUOTE_STARTS_INSIDE_LAYOUT_LINE')
    return info


def inspect_source(source, pdf_path):
    state=unknown_state(source)
    path=Path(pdf_path)
    if not path.is_file():state['pdf_identity']['reason']='FILE_MISSING';return state
    stat=path.stat();actual=_pdf_hash(str(path.resolve()),stat.st_size,stat.st_mtime_ns)
    if actual!=state['pdf_sha256']:
        state['pdf_identity']={'status':'MISMATCH','actual_sha256':actual};return state
    state['pdf_identity']={'status':'VERIFIED','actual_sha256':actual,'file_size':stat.st_size}
    state['source_pdf_path']=str(path.resolve())
    import fitz
    with fitz.open(path) as pdf:
        page_no=state['physical_page'];state['pdf_page_count']=len(pdf)
        if type(page_no) is not int or not 1<=page_no<=len(pdf):
            state['source_span']={'status':'UNRESOLVED','reason':'PHYSICAL_PAGE_OUT_OF_RANGE'};return state
        page=pdf[page_no-1];text=page.get_text()
        span=locate_quote(text,source.get('original_text') or source.get('quote') or '')
        state['source_span']=span
        if span['status']!='VERIFIED':return state
        lines=_page_lines(page,text)
        info=classify_context(source,text,span,lines)
        state.update(info)
        state['source_span']['rectangles']=[row['bbox'] for row in info['selected_lines']]
        if info['content_kind']=='FIGURE_LEGEND':
            state['experiment_group']['reason']='SECONDARY_LEGEND_WITHOUT_PRIMARY_SPECIMEN_IDENTITY'
        state['condition_fields']['mentions']=[{'literal':m[0],'field':'R_UNTYPED',
            'status':'MENTION_ONLY','start':span['start']+m.start(),'end':span['start']+m.end()}
            for m in re.finditer(r'R\s*=\s*[-−+]?\d+(?:\.\d+)?',span['verbatim_page_slice'])]
        state['parser']='PyMuPDF '+fitz.VersionBind
        state['printed_page_label']={'status':'UNCONFIRMED','value':None}
    return state


def validate_table_cell(page_text, binding, expected_group):
    """Validate every supplied header/unit/value span and explicit cell grid.

    A real layout extractor must supply row/column indices; plain co-occurrence
    cannot generate them. Returns only a structural binding, never a fact.
    """
    if binding.get('group_id')!=expected_group:return {'status':'UNRESOLVED','reason':'GROUP_MISMATCH'}
    parts={}
    for key in ('row_header','column_header','unit','value'):
        item=binding.get(key) or {};start=item.get('start');end=item.get('end')
        if (type(start) is not int or type(end) is not int or start<0 or end<=start
            or page_text[start:end]!=item.get('text')):
            return {'status':'UNRESOLVED','reason':'CELL_SPAN_MISMATCH:'+key}
        parts[key]=item
    value=parts['value'];row=parts['row_header'];col=parts['column_header'];unit=parts['unit']
    if (type(value.get('row')) is not int or type(value.get('column')) is not int or
        value['row']!=row.get('row') or value['column']!=col.get('column') or
        value['column']!=unit.get('column') or not row.get('text')==binding.get('group_label')):
        return {'status':'UNRESOLVED','reason':'ROW_COLUMN_OR_GROUP_LABEL_MISMATCH'}
    return {'status':'STRUCTURALLY_BOUND_AUTOMATIC','parts':parts,'scientific_fact_usable':False}


def authoritative_state(source, receipt_directory=None):
    """One shared read path for graph, QA, and group inspectors; fail closed."""
    state=unknown_state(source)
    receipt_directory=receipt_directory or os.environ.get('TFC_EVIDENCE_RECEIPTS')
    if not receipt_directory:return state
    eid=state['evidence_id'] or ''
    if not re.fullmatch(r'[A-Za-z0-9_-]+',eid):return state
    path=Path(receipt_directory)/(eid+'.json')
    if not path.is_file():return state
    try:candidate=json.loads(path.read_text(encoding='utf8'))
    except (OSError,ValueError):
        state['issues'].append('INVALID_RECEIPT');return state
    keys=('schema','evidence_id','paper_id','pdf_sha256','physical_page','original_quote_sha256')
    if any(candidate.get(key)!=state[key] for key in keys):
        state['issues'].append('STALE_OR_MISMATCHED_RECEIPT');return state
    pdf=Path(candidate.get('source_pdf_path') or '')
    try:
        stat=pdf.stat()
        if not pdf.is_file() or _pdf_hash(str(pdf.resolve()),stat.st_size,stat.st_mtime_ns)!=state['pdf_sha256']:
            state['issues'].append('CURRENT_PDF_MISMATCH');return state
    except OSError:
        state['issues'].append('CURRENT_PDF_UNAVAILABLE');return state
    # Recompute page location and automatic role from the actual current file.
    # Receipt flags never grant group confirmation or arbitrary field values.
    stored=candidate
    candidate=inspect_source(source,pdf)
    recovery=stored.get('recovery') or {}
    segments=recovery.get('segments') or []
    if segments and all(digest(s.get('text',''))==s.get('sha256') for s in segments):
        import fitz
        with fitz.open(pdf) as document:
            text=document[state['physical_page']-1].get_text()
        located=[locate_quote(text,s['text']) for s in segments]
        if all(s['status']=='VERIFIED' for s in located):
            combined=''.join(s['text'] for s in segments)
            bound=locate_quote(text,combined)
            if bound['status']=='VERIFIED':
                candidate['recovery']={'status':'PDF_SPAN_VERIFIED','segments':segments,
                    'full_quote':combined,'source_span':bound,'scientific_fact_usable':False}
    # Independent certification is never conferred by this automatic receipt.
    candidate['scientific_certification']={'status':'NOT_INDEPENDENTLY_CERTIFIED'}
    candidate['scientific_fact_usable']=False;candidate['numeric_pooling_allowed']=False
    return candidate


def presentation(state):
    return [
        ('PDF版本身份','已核对' if state['pdf_identity']['status']=='VERIFIED' else '未核对或不匹配'),
        ('原文定位','已验证' if state['source_span']['status']=='VERIFIED' else '证据不足，待进一步确认'),
        ('实验角色',state['experiment_role']['value'] if state['experiment_role']['status']=='IDENTIFIED_AUTOMATIC' else 'UNKNOWN'),
        ('实验组归属','已确认' if state['experiment_group']['status']=='CONFIRMED' else 'UNRESOLVED'),
        ('条件字段','已确认' if state['condition_fields']['status']=='CONFIRMED' else '仅原文提及／待确认'),
        ('科学认证','机器抽取、未独立认证')]


def render_state(st, state):
    st.caption(' · '.join(name+'：'+value for name,value in presentation(state)))
    if state['material_scope']['status']=='OUTSIDE_TITANIUM_SCOPE':
        st.warning('该图证据材料为 '+state['material_scope']['material']+'，不能用于钛合金实验结论。')
    if state['experiment_group']['status']!='CONFIRMED':
        st.info('原文定位与实验组归属分别核验；当前不允许据此配对试件条件或疲劳数值。')
    if state.get('recovery',{}).get('status')=='PDF_SPAN_VERIFIED':
        st.caption('完整抽取片段已按历史段落哈希恢复并核对PDF；以下不是独立科学认证。')
        st.text(state['recovery']['full_quote'])
