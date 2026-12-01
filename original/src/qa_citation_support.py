"""Conservative citation repairs over the actual supplied evidence, without a model call.

Identity, quoted numeric anchors and obvious scope conflicts can be checked here.
They are not a semantic entailment score or independent scientific certification.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

CITATION = re.compile(r'\[(S[1-9]\d*)(?:\s*[；;，,]\s*页码\s*[：:]\s*(\d+))?\]')
NUMBER = r'[-+]?\d+(?:\.\d+)?'
QUANTITY = re.compile(r'('+NUMBER+r')\s*(MPa|GPa|mm|μm|µm|℃|°\s*C|K|%|percent|cycles?|周次|Hz)(?![A-Za-z])', re.I)


def normalize_citations(answer):
    notes=[]
    def protect(m):
        notes.append(m[0])
        return f'@@SOURCE_NOTE_{len(notes)-1}@@'
    answer=re.sub(r'〔来源说明[^〕]*〕',protect,answer)
    answer = re.sub(r'\[(S[1-9]\d*(?:\s*[/、,，]\s*S[1-9]\d*)+)\]',
                    lambda m: ''.join(f'[{sid}]' for sid in re.findall(r'S[1-9]\d*',m[1])),answer)
    answer = re.sub(r'\[(S[1-9]\d*)\][ \t]*[,，;；]?[ \t]*'
                    r'(?:第[ \t]*(\d+)[ \t]*页|(?:p\.?|page)[ \t]*(\d+)(?![A-Za-z0-9_\-–—]))',
                    lambda m: f'[{m[1]}；页码：{m[2] or m[3]}]', answer, flags=re.I)
    answer=re.sub(r'(?<![A-Za-z0-9_])\[?(S[1-9]\d*)\s*[,，;；]?\s*'
                  r'(?:第\s*(\d+)\s*页|p\.?\s*(\d+))\]?',
                  lambda m: f'[{m[1].upper()}；页码：{m[2] or m[3]}]', answer, flags=re.I)
    for i,note in enumerate(notes):answer=answer.replace(f'@@SOURCE_NOTE_{i}@@',note)
    return answer


def annotated_citations(answer, known):
    """Only explicit S IDs in this request can acquire an annotated citation.

    A note is retained as a note; numbers inside it are never inferred as IDs.
    Section lists (S2 introduction; S3 conclusion) differ from prose mentioning S4.
    """
    from src.qa_citation_format import normalize_explicit_source_format
    formatted=normalize_explicit_source_format(answer,known)
    answer=formatted['answer']
    audit,errors=list(formatted['audit']),[]
    def trusted(sid):
        row=known.get(sid) or {}
        return bool(row.get('paper_id') and row.get('doc_id')
                    and re.fullmatch(r'[0-9a-fA-F]{64}',str(row.get('file_hash_sha256') or ''))
                    and str(row.get('page_number','')).isdigit() and int(row['page_number'])>0)
    def replace(m):
        if CITATION.fullmatch(m[0]):return m[0]
        sid,tail=m[1],m[2]
        mentioned=set(re.findall(r'(?<![A-Za-z0-9_])S[1-9]\d*',m[0]))
        if not all(trusted(x) for x in mentioned):
            errors.append('UNTRUSTED_CITATION_ANNOTATION');return m[0]
        if re.search(r'[A-Za-z]:[\\/]|(?:https?|file)://|[<>`\[\\]',tail,re.I):
            errors.append('UNSAFE_CITATION_ANNOTATION');return m[0]
        if not re.search(r'引言|转述|前报|间接|结论|摘要|讨论|方法|结果|解释|推断|原文|页码|第\s*\d+\s*页',tail):
            errors.append('UNSUPPORTED_CITATION_ANNOTATION');return m[0]
        parts=re.split(r'[;；]',sid+tail)
        sections=[re.fullmatch(r'\s*(S[1-9]\d*)\s+(引言|结论|摘要|讨论|方法|结果)\s*',part) for part in parts]
        ids=[part[1] for part in sections] if all(sections) else [sid]
        pages=re.findall(r'(?:第\s*(\d+)\s*页|页码\s*[:：]\s*(\d+)|p\.?\s*(\d+))',tail,re.I)
        if len(pages)>1 or (pages and len(ids)>1):
            errors.append('AMBIGUOUS_ANNOTATED_PAGE');return m[0]
        page=next((v for v in pages[0] if v),'') if pages else ''
        label='间接转述' if re.search(r'转述|前报|间接|二手',tail) else '位置或归属说明'
        token=''.join(f'[{x}；页码：{page}]' if page else f'[{x}]' for x in ids)
        note=f'〔来源说明（{label}）：{(sid+tail).strip()}〕'
        audit.append(dict(original=m[0],source_ids=ids,note=note,classification=label))
        return token+note
    result=re.sub(r'\[(S[1-9]\d*)((?:\s|[,，;；])[^\]\n]{0,239})\]',replace,answer)
    # Oversized, multiline or unclosed source-shaped notes must not silently
    # escape the bounded grammar merely because another valid citation exists.
    for prefix in re.finditer(r'\[S\d+',result):
        end=result.find(']',prefix.end())
        if end<0 or not CITATION.fullmatch(result[prefix.start():end+1]):
            errors.append('UNSUPPORTED_CITATION_ANNOTATION')
    return dict(answer=result,audit=audit,errors=sorted(set(errors)))


def source_attribution(claim, excerpt, note=''):
    """Local provenance cues; no paper-wide or section-wide certification."""
    if re.search(r'通用理论|理论解释|机理推断|科学假设',claim):
        return dict(kind='MODEL_THEORETICAL_INFERENCE',support_quote='')
    if re.search(r'作者.{0,8}(?:认为|解释|推测|归因)',claim):
        return dict(kind='AUTHOR_INTERPRETATION_UNVERIFIED',support_quote='')
    indirect_note=bool(re.search(r'转述|前报|间接|二手',note))
    if not re.search(r'波形|正弦|三角波|梯形波|台形波|sinusoidal|sine\s*wave|triangular|trapezoid',claim,re.I):
        return dict(kind='INDIRECT_REPORTED_WORK' if indirect_note else 'SOURCE_REPORT_DIRECTNESS_UNASSESSED',
                    support_quote='',basis='ANNOTATION_ONLY' if indirect_note else 'UNASSESSED')
    compact=re.sub(r'\s+','',excerpt)
    pattern=r'三角波|triangular' if re.search(r'三角波|triangular',claim,re.I) else r'台形波|trapezoid' if re.search(r'梯形波|台形波|trapezoid',claim,re.I) else r'三角波|台形波|triangular|trapezoid'
    if re.search(r'正弦|sinusoidal|sine\\s*wave',claim,re.I):
        pattern=r'正弦|sinusoidal|sinewave'
    quotes=[]
    stops=list(re.finditer(r'。|(?<!\d)\.|\.(?!\d)|[!?]',compact))
    for hit in re.finditer(pattern,compact,re.I):
        start=max([m.end() for m in stops if m.end()<=hit.start()]+[0])
        end=min([m.end() for m in stops if m.start()>=hit.end()]+[len(compact)])
        quotes.append(compact[start:end])
    def control_modes(text):
        result=set()
        if re.search(r'应变.{0,4}控制|strain[-‐‑–—]?control|ひずみ(?:範囲)?制御',text,re.I):result.add('STRAIN')
        if re.search(r'应力.{0,4}控制|stress[-‐‑–—]?control|応力制御',text,re.I):result.add('STRESS')
        return result
    desired=control_modes(claim)
    if desired:
        quotes=[q for q in quotes if control_modes(q)==desired]
    prior=r'これまで|前報|previous|priorstudy|earlierwork|previously|et\s*al|转述|前人'
    prior_wave=r'これまで|行ってきた|前報\d*[)）]?で|previous|priorstudy|earlierwork|转述|前人'
    own=r'(?:試験|実験)を行|tests?were(?:performed|conducted)|testingwas(?:performed|conducted)|inthisstudy.{0,60}tested'
    if any(re.search(own,q,re.I) and not re.search(prior_wave,q,re.I) for q in quotes):
        return dict(kind='DIRECT_REPORT_LOCAL_SOURCE_CUE',support_quote=next(q for q in quotes if re.search(own,q,re.I) and not re.search(prior_wave,q,re.I)))
    if any(re.search(prior,q,re.I) for q in quotes):
        return dict(kind='INDIRECT_REPORTED_WORK',support_quote=next(q for q in quotes if re.search(prior,q,re.I)),reason='PRIOR_WORK_WAVEFORM_SENTENCE')
    if any(re.search(r'考えられる|判断される|suggest|propos|hypothes|解释|推测',q,re.I) for q in quotes):
        return dict(kind='AUTHOR_INTERPRETATION_UNVERIFIED',support_quote=quotes[0])
    if indirect_note:
        return dict(kind='INDIRECT_REPORTED_WORK',support_quote='',basis='ANNOTATION_ONLY')
    return dict(kind='WAVEFORM_ATTRIBUTION_UNCONFIRMED',support_quote=quotes[0] if quotes else '',reason='NO_DIRECT_METHOD_BINDING')


def _text(value):
    return unicodedata.normalize('NFKC', value).replace('−','-').replace('–','-').replace('◦','°')


def _quantities(text):
    text = _text(CITATION.sub('',text))
    pairs = set()
    for value, unit in QUANTITY.findall(text):
        unit = re.sub(r'\s+', '',unit).casefold()
        unit = {'percent':'%', '℃':'°c', 'cycle':'cycles', '周次':'cycles'}.get(unit,unit)
        pairs.add((float(value),unit))
    for value in re.findall(r'(?<![A-Za-z0-9_])R\s*[=＝]\s*('+NUMBER+')', text, re.I):
        pairs.add((float(value),'R'))
    return pairs


def _claim(answer, match):
    # The local clause keeps earlier paragraphs and specimen groups out of scope.
    before = answer[:match.start()]
    start = max(before.rfind(c) for c in ['。','！','？','\n','；',';']) + 1
    while start < match.start() and answer[start] in '* \t':
        start += 1
    end = match.end()
    cluster = re.match(r'(?:\s*\[S\d+(?:\s*[；;，,]\s*页码\s*[：:]\s*\d+)?\])*',answer[end:])
    end += len(cluster[0])
    text = CITATION.sub('',answer[start:match.start()]).strip('* \t，,')
    return text, (start,match.start()), answer[start:end]


def _metadata_only(row):
    text = row.get('context_excerpt') or ''
    markers = ['Published PDF deposited','Original citation:','ESSN','Licensee MDPI']
    return sum(marker.casefold() in text.casefold() for marker in markers) >= 2 and not re.search(r'\babstract\b|fatigue tests?|results',text,re.I)


def _scope_conflict(claim, excerpt):
    if (re.search(r'疲劳(?:试验|测试)温度\s*(?:为|是|[:：=])',claim)
            and re.search(r'anneal|heat treat|aging|ageing|退火|热处理|时效',excerpt,re.I)
            and not re.search(r'(?:fatigue|cyclic)\s+test.{0,60}(?:temperature|at\s+\d)|试验温度',excerpt,re.I)):
        return 'TEMPERATURE_ROLE_NOT_SUPPORTED'
    for label, pattern in [('最大应力',r'maximum stress|σmax'),('应力幅',r'stress amplitude|σa'),('应力范围',r'stress range|Δσ')]:
        if re.search(label+r'\s*(?:为|是|[:：=])',claim) and not re.search(pattern+'|'+label,excerpt,re.I):
            return 'STRESS_ROLE_NOT_SUPPORTED'
    groups=lambda t:{(a or b).upper() for a,b in re.findall(r'\bgroup\s+([A-Z])\b|([A-Z])组',t,re.I)}
    a,b=groups(claim),groups(excerpt)
    if a and b and a.isdisjoint(b):
        return 'GROUP_SCOPE_CONFLICT'
    if re.search(r'惰性(?:气氛|环境)',claim) and re.search(r'in air|空气中',excerpt,re.I) and not re.search(r'inert|argon|惰性',excerpt,re.I):
        return 'ENVIRONMENT_CONFLICT'
    return ''


_REQUEST_TOKEN = re.compile(r"(?<![A-Za-z0-9_])S[1-9][0-9]*(?![A-Za-z0-9_])")
_SPECIMEN_PREFIX = re.compile(r"(?:试件|试样|样品|实验组|specimen|sample|group)(?:编号|号|\s+ID)?\s*$", re.I)


def _validate_request_tokens(raw_answer, known):
    """Canonicalize bare source labels and verify their per-request identity."""
    from src.qa_citation_page_guard import check_explicit_pdf_pages

    normalized = raw_answer.replace("［", "[").replace("］", "]")
    normalized = re.sub(r"\[(S[1-9]\d*)\s*[:：]\s*(\d+)\]", r"[\1；页码：\2]", normalized)
    known_pages = check_explicit_pdf_pages(normalized, known)
    errors = list(known_pages["errors"])
    tokens = []
    bracketed = list(re.finditer(r"\[[^\]\n]+\]|〔[^〕\n]+〕", normalized))
    for match in _REQUEST_TOKEN.finditer(normalized):
        start, end = match.span()
        bracket = next((item for item in bracketed if item.start() <= start < item.end()), None)
        before = normalized[max(0, start-32):start]
        after = normalized[end:end+20]
        if bracket is None and (_SPECIMEN_PREFIX.search(before)
                                or re.match(r"\s*[-–—]\s*S[1-9]\d*", after)
                                or re.search(r"S[1-9]\d*\s*[-–—]\s*$", before)):
            continue
        sid = match[0]
        row = known.get(sid) or {}
        page = row.get("page_number")
        if not (row.get("paper_id") and row.get("doc_id")
                and re.fullmatch(r"[a-fA-F0-9]{64}", row.get("file_hash_sha256") or "")
                and str(page).isdigit() and int(page) > 0):
            errors.append("UNKNOWN_OR_UNBOUND_REQUEST_SOURCE")
            continue
        if bracket is None and not re.match(r"\s*(?:[,，;；]\s*)?(?:第\s*\d+\s*页|p\.?\s*\d+)", after, re.I):
            tokens.append((start, end, f"[{sid}]"))
    for start, end, replacement in reversed(tokens):
        normalized = normalized[:start] + replacement + normalized[end:]
    return normalized, list(dict.fromkeys(errors)), known_pages["audit"]



def bind_claims(raw_answer, rows, scopes):
    """Preserve theory; remove only identifiable unsupported citations.

    An explicit wrong page is repairable only when that same paper/PDF version
    and page were already in the prompt, with all local quantitative anchors.
    Other semantic support remains explicitly unassessed, never certified.
    """
    known = {r['citation_id']:r for r in rows}
    strict = any(row.get('verify_request_citation') for row in rows)
    if strict:
        normalized, errors, raw_audit = _validate_request_tokens(raw_answer, known)
        if errors:
            return dict(answer=raw_answer, audit=raw_audit, warnings=[], failure=errors[0])
    else:
        normalized = raw_answer
    answer = normalize_citations(normalized)
    if len(known) != len(rows):
        return dict(answer=answer,audit=[],warnings=[],failure='SOURCE_IDS_NOT_UNIQUE')
    # A source explicitly paired with a PDF physical page must agree with the
    # actual request map. Do this before syntax normalization/legacy page repair,
    # retaining the original token instead of guessing another supplied source.
    from src.qa_citation_page_guard import check_explicit_pdf_pages
    physical_pages=check_explicit_pdf_pages(raw_answer,known)
    if physical_pages['failure']:
        return dict(answer=raw_answer,audit=physical_pages['audit'],
            warnings=[r for r in physical_pages['audit'] if r['reason']],
            failure=physical_pages['failure'])
    annotations=annotated_citations(answer,known)
    if annotations['errors']:
        return dict(answer=annotations['answer'],audit=annotations['audit'],warnings=[],failure=annotations['errors'][0])
    answer=annotations['answer']
    if strict:
        for match in CITATION.finditer(answer):
            row = known.get(match[1])
            if row and match[2] and int(match[2]) != int(row['page_number']):
                return dict(answer=raw_answer, audit=physical_pages['audit'],
                            warnings=[], failure='EXPLICIT_PDF_PAGE_SOURCE_MISMATCH')
    scope_by_id = {r['citation_id']:s for r,s in zip(rows,scopes)}
    audit,warnings=list(physical_pages['audit']),[]
    def replace(match):
        row=known.get(match[1])
        if row is None:
            return match[0]  # The existing strict identity validator rejects it.
        claim,span,cluster=_claim(answer,match)
        excerpt=row.get('context_excerpt') or ''
        record=dict(claim=claim,answer_offset=span,original_citation=match[0],
                    source=match[1],paper_id=row['paper_id'],pdf_sha256=row.get('file_hash_sha256'),
                    pdf_page=row['page_number'],doc_id=row['doc_id'],scope=scope_by_id[match[1]],
                    excerpt=excerpt,excerpt_sha256=hashlib.sha256(excerpt.encode()).hexdigest(),
                    citation_format_normalizations=[item for item in annotations['audit']
                        if match[1] in item.get('source_ids',[])],
                    status='IDENTITY_PAGE_BOUND_SEMANTIC_SUPPORT_UNASSESSED',
                    scientific_correctness_certified=False)
        note=re.match(r'〔来源说明[^〕]*〕',answer[match.end():])
        attribution=source_attribution(claim,excerpt,note[0] if note else '')
        record['attribution']=attribution
        denied_direct=(attribution['kind']=='DIRECT_REPORT_LOCAL_SOURCE_CUE'
                       and re.search(r'归于前报|属于前报|是.{0,12}(?:转述|间接)|不能.{0,16}(?:本研究|自身).{0,8}试验条件',claim)
                       and not re.search(r'(?:并非|不是|不属于).{0,10}(?:前报|转述|间接)',claim))
        if denied_direct:
            record['withdraw_paragraph']=True
            warnings.append(dict(citation=match[0],claim=claim,reason='DIRECT_METHOD_MISLABELLED_AS_PRIOR_WORK'))
        reason=''
        if match[2] and int(match[2])!=int(row['page_number']):
            candidates=[r for r in rows if r['paper_id']==row['paper_id']
                        and r.get('file_hash_sha256')==row.get('file_hash_sha256')
                        and int(r['page_number'])==int(match[2])]
            anchors=_quantities(claim)
            eligible=[r for r in candidates if re.fullmatch(r'[0-9a-fA-F]{64}',str(row.get('file_hash_sha256') or ''))
                      and anchors and anchors <= _quantities(r.get('context_excerpt') or '')
                      and not _scope_conflict(claim,r.get('context_excerpt') or '')]
            if eligible and not strict:
                target=eligible[0]
                record.update(source=target['citation_id'],pdf_page=target['page_number'],doc_id=target['doc_id'],
                              scope=scope_by_id[target['citation_id']],excerpt=target['context_excerpt'],
                              excerpt_sha256=hashlib.sha256(target['context_excerpt'].encode()).hexdigest(),
                              status='PAGE_REPAIRED_WITH_SAME_PDF_QUANTITATIVE_ANCHORS',
                              anchors=sorted(anchors))
                audit.append(record)
                return f'[{target["citation_id"]}]'
            reason='EXPLICIT_PAGE_NOT_SUPPORTED_BY_SUPPLIED_EVIDENCE'
        elif _metadata_only(row):
            if re.search(r'提高|改善|恶化|竞争|残余应力|疲劳寿命|机制|数值|测得',claim) and not re.search(r'题名|标题|DOI|出版|发表于',claim,re.I):
                reason='METADATA_PAGE_NOT_EXPERIMENTAL_SUPPORT'
            else:
                record['status']='BIBLIOGRAPHIC_IDENTITY_ONLY_NOT_EXPERIMENTAL_SUPPORT'
        elif re.search(r'报告|测得|试验结果|观察到|采用|应力比\s*R\s*=|疲劳寿命为|疲劳极限为|试样.*(?:应力|温度)|组.*(?:应力|温度)',claim) and not re.search(r'推断|假设|通用|理论|换算|计算',claim):
            cited=[known[m[1]] for m in CITATION.finditer(cluster) if m[1] in known]
            evidence='\n'.join(r.get('context_excerpt') or '' for r in cited)
            anchors=_quantities(claim)
            if anchors and not anchors <= _quantities(evidence):
                reason='REPORTED_QUANTITY_OR_UNIT_NOT_IN_CITED_EXCERPTS'
            elif len(cited)==1:
                reason=_scope_conflict(claim,excerpt)
            if anchors and not reason:
                record.update(status='QUANTITATIVE_ANCHORS_BOUND_SEMANTIC_SUPPORT_UNASSESSED',anchors=sorted(anchors))
        if reason:
            if strict:
                record['withdraw_claim'] = True
            record.update(status='CITATION_REMOVED_DIRECT_SUPPORT_UNVERIFIED',reason=reason)
            warnings.append(dict(citation=match[0],claim=claim,reason=reason))
            audit.append(record)
            return '〔此处引文缺少对应原文支持，待核对〕'
        audit.append(record)
        suffix=''
        if attribution['kind']=='INDIRECT_REPORTED_WORK':
            record['status']='INDIRECT_REPORT_NOT_DIRECT_EXPERIMENT'
            if not note:suffix='〔间接转述，不能作为当前论文直接试验条件〕'
        elif attribution['kind']=='WAVEFORM_ATTRIBUTION_UNCONFIRMED':
            suffix='〔该波形尚缺直接方法依据，保留未确认〕'
            warnings.append(dict(citation=match[0],claim=claim,reason='WAVEFORM_ATTRIBUTION_UNCONFIRMED'))
        return f'[{match[1]}]'+suffix
    # Withdraw the complete conflicting paragraph, including an uncited final
    # inference that may inherit the mistaken attribution. Keep the raw draft
    # and exact source sentence in the audit; do not invent a replacement fact.
    operations=[(m.start(),m.end(),replace(m)) for m in CITATION.finditer(answer)]
    withdrawn=[]
    for record in audit:
        if record.get('withdraw_paragraph'):
            pos=record['answer_offset'][0]
            left=answer.rfind('\n\n',0,pos)+2 if '\n\n' in answer[:pos] else 0
            right=answer.find('\n\n',pos);right=len(answer) if right<0 else right
            if (left,right) not in [(a,b) for a,b,_ in withdrawn]:
                withdrawn.append((left,right,record))
    if strict:
        for record in audit:
            if not record.get('withdraw_claim'):
                continue
            start, end = record['answer_offset']
            if not any(start < right and left < end for left, right, _ in withdrawn):
                withdrawn.append((start, end, record))
    cleaned=answer
    if withdrawn:
        operations=[op for op in operations if not any(a<=op[0]<b for a,b,_ in withdrawn)]
        for a,b,record in withdrawn:
            if record.get('withdraw_claim'):
                operations.append((a,b,'〔此处原断言缺少对应来源支持，已撤下〕'))
                record['status']='UNSUPPORTED_CLAIM_WITHDRAWN'
                continue
            quote=record['attribution']['support_quote']
            operations.append((a,b,'〔原回答本段将本研究试验误归为前报，已撤下；不作为实验事实。〕\n\n原文归属核对：'+quote+f' [{record["source"]}]'))
            record['status']='CONFLICTING_ATTRIBUTION_PARAGRAPH_WITHDRAWN'
    for a,b,text in sorted(operations,reverse=True):cleaned=cleaned[:a]+text+cleaned[b:]
    for record in audit:
        if record.get('attribution',{}).get('kind')=='INDIRECT_REPORTED_WORK':
            revised=re.sub(r'^(\s*[-*]?\s*)(加载波形|试验波形|波形|温度|保持时间)\s*[:：]',
                           r'\1\2（仅转述，未确认为本研究条件）：',record['claim'])
            if revised!=record['claim']:
                cleaned=cleaned.replace(record['claim'],revised,1)
                record['revised_claim']=revised
        if record['status']=='PAGE_REPAIRED_WITH_SAME_PDF_QUANTITATIVE_ANCHORS':
            original=CITATION.fullmatch(record['original_citation'])[1]
            corrected=re.sub(r'(?<![A-Za-z0-9_])'+re.escape(original)+r'(?=报告|指出|显示|研究)',
                             record['source'],record['claim'])
            if corrected!=record['claim']:
                cleaned=cleaned.replace(record['claim'],corrected,1)
                record['corrected_claim']=corrected
    if any(r.get('attribution',{}).get('kind') in {'INDIRECT_REPORTED_WORK','WAVEFORM_ATTRIBUTION_UNCONFIRMED'} for r in audit):
        cleaned=('> 来源核对提示：下文部分条件仅为转述或尚缺直接依据；相关标题、总结中的波形及“无保持”等归属也须视为待核，不能当作已确认试验参数。\n\n'+cleaned)
    return dict(answer=cleaned,audit=audit,warnings=warnings,failure='')
