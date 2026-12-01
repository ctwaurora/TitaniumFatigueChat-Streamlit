"""Typed, quote-local QA observations. No graph or certification writes."""
from __future__ import annotations
from contextlib import closing
from decimal import Decimal
import hashlib
import re
from itertools import combinations

GROUP=re.compile(r'\b(?:group|specimen|sample|condition)\s+([A-Za-z][A-Za-z0-9_-]{0,23})\b|(?:实验组|试样组|组别)\s*([A-Za-z0-9_-]{1,24})',re.I)
UNITS={'was','were','is','are','with','at','in','had','has','tested','under','mpa','gpa','hz','mm','um','µm','μm','w','kw','s','h','cycles'}
ROLES={
    'maximum_stress':r'(?:maximum|max(?:imum)?|peak)\s+stress|σ\s*max|σ_max|最大应力',
    'stress_amplitude':r'stress amplitude|σ_a|σa|应力幅',
    'stress_range':r'stress range|Δσ|应力范围|应力变程',
    'strain_ratio_R':r'strain ratio|应变比',
    'stress_ratio_R':r'(?:stress|load) ratio|应力比',
    'fatigue_result':r'fatigue life|fractur(?:ed|e) at|cycles to failure|da\s*/\s*dN|疲劳寿命|断裂周次',
    'loading_mode':r'displacement control|strain control|stress control|axial|bending|torsion|位移控制|应变控制|应力控制',
}
def valid_group(value, paper_id):
    value=str(value or '').strip()
    material_code = bool(re.match(r'(?:Ti[- ]?\d|T[ABC]\d|VT\d)', value, re.I))
    return bool(value and not material_code and value!=paper_id and not re.match(r'(?:PAPER_|RC_|LG_|EV_|[0-9a-f]{32,})',value,re.I)
        and value.casefold() not in UNITS
        # A noun/verb following "specimen" is not an experimental identifier.
        # Accept conventional short codes or numbered codes only. Descriptive
        # treatment names remain source text, never automatically bound groups.
        and re.fullmatch(r'(?:[A-Z]{1,3}|[A-Za-z]{1,8}[-_]?\d+(?:[-_][A-Za-z0-9]{1,8})*|\d+)',value))

def compare_conditions(left,right):
    keys=('experiment_id','alloy_grade','stress_ratio_R','test_temperature','temperature_role','manufacturing_process')
    unknown=lambda value:value is None or str(value).strip().upper() in {'','UNKNOWN','NOT_REPORTED','UNVERIFIED'}
    missing=[f'{side}.{k}' for side,row in [('left',left),('right',right)] for k in keys if unknown(row.get(k))]
    if (missing or not left.get('experiment_binding_verified') or not right.get('experiment_binding_verified')
            or left.get('temperature_role')!='TEST' or right.get('temperature_role')!='TEST'):
        return {'status':'INSUFFICIENT_CONDITIONS','missing':missing,'numeric_pooling_allowed':False}
    mismatches=[k for k in keys[1:] if str(left[k]).casefold()!=str(right[k]).casefold()]
    return {'status':'NOT_COMPARABLE' if mismatches else 'COMPARABLE','mismatches':mismatches,
            'numeric_pooling_allowed':not mismatches}

def source_scope(row):
    text=str(row.get('context_excerpt') or row.get('original_text') or row.get('text') or '')
    pid=row['paper_id'];observations=[];groups=set()
    # Local clauses prevent inheriting a neighboring specimen's result. Numeric
    # decimal points and line wraps are retained with offsets into this excerpt.
    for match in re.finditer(r'[^;；。!?]+(?:[;；。!?]|$)',text):
        clause=match.group()
        # Split English sentence boundaries, preserving decimal points.
        for local in re.finditer(r'.+?(?:\.(?=\s+[A-Z])|$)',clause,re.S):
            quote=local.group().strip()
            if not quote:continue
            labels={a or b for a,b in GROUP.findall(quote) if valid_group(a or b,pid)}
            groups.update(labels)
            roles=[role for role,pattern in ROLES.items() if re.search(pattern,quote,re.I)]
            failure_match=re.search(
                r'\bFailure\s+was\s+defined\s+as\s+the\s+number\s+of\s+cycles\s+when\s+'
                r'the\s+stress\s+response\s*\(\s*calculated\s+from\s+measured\s+load\s*\)\s+'
                r'drops\s+by\s+(\d+(?:\.\d+)?)\s*%\s+from\s+the\s+tensile\s+stress\s+'
                r'magnitude\s+of\s+the\s+half-life\s+stress-strain\s+hysteresis\s+loop\b',
                quote,re.I)
            if failure_match:roles.append('fatigue_failure_criterion')
            frequencies=re.findall(r'\d+(?:\.\d+)?\s*(?:Hz|kHz)\b',quote,re.I)
            # A unit alone is ambiguous in manufacturing papers (for example,
            # laser or scan settings).  Attribute frequency only where the
            # quote itself names a fatigue-test frequency.
            fatigue_frequency=bool(frequencies and re.search(
                r'(?:\b(?:fatigue|cyclic)\s+(?:tests?|testing)\b[^.!?]*\bfrequenc(?:y|ies)\b|'
                r'\btest\s+frequenc(?:y|ies)\b[^.!?]*\b(?:fatigue|cyclic)\b|'
                r'\bfrequenc(?:y|ies)\b[^.!?]*\b(?:fatigue|cyclic)\s+(?:tests?|testing)\b)',
                quote,re.I))
            if fatigue_frequency:roles.append('fatigue_test_frequency')
            temperatures=re.findall(r'[-−+]?\d+(?:\.\d+)?\s*(?:[°◦]\s*C|℃|\bK\b)',quote)
            if temperatures:
                process=bool(re.search(r'anneal|solution treat|aging|ageing|heat treat|退火|固溶|时效|热处理',quote,re.I))
                manufacture=bool(re.search(r'substrate|preheat|melt pool|manufactur|基板|预热|熔池',quote,re.I))
                test=bool(re.search(r'(?:fatigue|cyclic|tensile)\s+(?:tests?|testing).*?(?:at|temperature)|test temperature|疲劳试验温度|试验在',quote,re.I))
                temperature_role='HEAT_TREATMENT' if process and not test and not manufacture else 'MANUFACTURING' if manufacture and not process and not test else 'TEST' if test and not process and not manufacture else 'UNRESOLVED'
                roles.append('temperature_'+temperature_role)
            environmental=bool(re.search(r'\b(?:air|argon|helium|vacuum|inert|NaCl)\b|空气|惰性|氩|真空',quote,re.I))
            if environmental:roles.append('environment_mention')
            if not roles:continue
            start=text.find(quote,match.start()+local.start())
            observation=dict(roles=roles,reported_temperatures=temperatures,
                            reported_frequencies=frequencies if fatigue_frequency else [],group_label=next(iter(labels)) if len(labels)==1 else None,
                            group_status='EXPLICIT_LOCAL_LABEL_UNVERIFIED' if len(labels)==1 else 'UNASSIGNED_OR_MULTIPLE',
                            source_offset=start,source_text=quote)
            if failure_match:
                percent=Decimal(failure_match.group(1))
                observation['failure_criterion']={
                    'metric':'stress_response_from_measured_load',
                    'reference':'tensile_stress_magnitude_at_half_life',
                    'drop_percent':int(percent) if percent == percent.to_integral() else float(percent),
                    'endpoint':'cycles_to_defined_stress_response_drop',
                }
            observations.append(observation)
    metadata=row.get('experimental_conditions') or {}
    group=metadata.get('experiment_id')
    verified=bool(metadata.get('experiment_binding_verified') and valid_group(group,pid) and groups == {group}
                  and any(item['group_label']==group for item in observations)
                  and metadata.get('paper_id',pid)==pid)
    return dict(paper={'type':'Paper','id':pid},source_id=row['doc_id'],pdf_sha256=row.get('file_hash_sha256'),
                pdf_page=row['page_number'],scope_id='SRC_'+hashlib.sha256((pid+str(row['page_number'])+text).encode()).hexdigest()[:20],
                experiment_group={'type':'ExperimentGroup','id':group if verified else None,
                                'binding_status':'SOURCE_METADATA_VERIFIED' if verified else 'UNKNOWN','explicit_local_labels':sorted(groups)},
                observations=observations,certification='MACHINE_EXTRACTED_NOT_INDEPENDENTLY_VERIFIED')

def evidence_matrix(rows):
    from src.scientific_graph.ontology import mentions
    from src.evidence_state import authoritative_state
    output=[]
    for row in rows:
        scope=source_scope(row)
        # Legacy extraction flags are proposals, not an alternative authority.
        # The same checked state is used by graph, QA, and group inspectors.
        state=authoritative_state(row)
        scope['legacy_group_proposal']=scope['experiment_group']
        group=state['experiment_group']
        scope['experiment_group']={
            'type':'ExperimentGroup',
            'id':group.get('id') if group['status']=='CONFIRMED' else None,
            'binding_status':group['status'],
            'explicit_local_labels':scope['legacy_group_proposal']['explicit_local_labels'],
        }
        raw=row.get('experimental_conditions') or {}
        # Passing only a genuinely bound group preserves the existing three-state
        # comparator while refusing paper IDs and unanchored legacy metadata.
        conditions=dict(raw,experiment_id=scope['experiment_group']['id'],
                        experiment_binding_verified=scope['experiment_group']['binding_status']=='CONFIRMED')
        test_values={value for item in scope['observations'] if 'temperature_TEST' in item['roles']
                     for value in item['reported_temperatures']}
        expected_temperature=str(raw.get('test_temperature') or '')
        number = r'[-−+]?\d+(?:\.\d+)?'
        supplied_number = re.fullmatch('('+number+r')\s*(?:[°◦]\s*C|℃|K)?', expected_temperature)
        reported = next(iter(test_values)) if len(test_values)==1 else ''
        reported_number = re.match(number, reported)
        supported_temperature = bool(supplied_number and reported_number and
            Decimal(supplied_number[1].replace('−','-')) == Decimal(reported_number[0].replace('−','-')) and
            (not expected_temperature.endswith('K') or reported.endswith('K')) and
            (not re.search(r'[C℃]', expected_temperature) or re.search(r'[C℃]', reported)))
        if supported_temperature:
            conditions['test_temperature'] = reported
        if not supported_temperature:
            conditions.update(test_temperature=None,temperature_role='UNVERIFIED')
        text=str(row.get('context_excerpt') or row.get('original_text') or '')
        entities={kind:sorted({name for name,_ in mentions(kind,text)}) for kind in
                                                ('Material','ManufacturingProcess','PostTreatment','SurfaceState')}
        output.append(dict(citation_id=row['citation_id'],title=row['title'],scope=scope,conditions=conditions,entities=entities))
    comparisons=[]
    for a,b in combinations(output,2):
        if a['scope']['paper']['id']==b['scope']['paper']['id']:continue
        comparisons.append(dict(left=a['citation_id'],right=b['citation_id'],**compare_conditions(a['conditions'],b['conditions'])))
    return {'sources':output,'pairwise_comparability':comparisons[:24]}

def entity_violations(answer, scopes):
    errors=[]
    ids={scope['paper']['id'] for scope in scopes}
    for pid in ids:
        if re.search(r'(?:实验组(?:编号|ID)?\s*[：:=]?\s*|同一实验组\s*[（(])'+re.escape(pid),answer,re.I):
            errors.append('PAPER_ID_USED_AS_EXPERIMENT_GROUP')
    if re.search(r'(?:实验组|group)\s*(?:编号\s*)?[：:=]?\s*(?:°C|℃|MPa|Hz)(?![A-Za-z])',answer,re.I):
        errors.append('UNIT_USED_AS_EXPERIMENT_GROUP')
    return sorted(set(errors))

def supplement_comparison(question, found, base_dir, top_k):
    """One bounded, read-only lookup for condition pages of already recalled papers."""
    import sqlite3,json
    from pathlib import Path
    from collections import Counter
    from src import unified_rag as rag,read_completed_rag as io
    from src.scientific_graph.literature import membership_snapshot
    from src.read_completed_context import _qa_page_bound,_qa_excerpt,_qa_facets
    from src.pdf_storage import verified_pdf_path
    rows=list(found['results'])
    originals={r['paper_id']:r for r in rows}
    targets=list(originals)[:4]
    if len(targets)<2:return found
    snapshot=membership_snapshot(base_dir)
    if snapshot['signature']!=found.get('snapshot'):
        raise ValueError('SOURCE_SNAPSHOT_CHANGED_RETRY')
    candidates=[]
    for root in (Path(base_dir),Path(snapshot['extension_release'])):
        with closing(sqlite3.connect(rag.rag_paths(root)['document_lookup'].as_uri()+'?mode=ro',uri=True)) as db:
            for pid in targets:
                for payload, in db.execute("SELECT payload FROM documents WHERE json_extract(payload,'$.paper_id')=? ORDER BY (json_extract(payload,'$.index_type')='page') DESC,doc_id LIMIT 80",(pid,)):
                    d=json.loads(payload);ref=originals[pid]
                    if d.get('file_hash_sha256')!=ref['file_hash_sha256']:continue
                    text=d.get('original_text') or d.get('text') or ''
                    if any(d['page_number']==r['page_number'] and d['paper_id']==r['paper_id'] for r in rows):continue
                    score=sum(bool(re.search(pattern,text,re.I)) for pattern in [
                            r'\bR\s*=',r'fatigue test|fatigue loading',r'(?:stress|strain) amplitude',
                            r'test.*temperature',r'in air|in vacuum|NaCl',r'heat treat|anneal',r'surface|roughness'])
                    if score>=2:candidates.append((score,d,ref))
    selected=[]
    for _,d,ref in sorted(candidates,key=lambda x:(-x[0],x[1]['doc_id'])):
        if d['paper_id'] in selected:continue
        try:pdf=verified_pdf_path(ref['source_pdf_path'],ref['file_hash_sha256'],Path(base_dir))
        except (ValueError,OSError):continue
        original=d.get('original_text') or d.get('text') or ''
        if not _qa_page_bound(str(pdf),d['page_number'],original):continue
        excerpt,offset=_qa_excerpt(original,_qa_facets(question))
        from src.outbound_evidence import validate_outbound_prompt
        try:validate_outbound_prompt(excerpt)
        except RuntimeError:continue
        counts=Counter(r['paper_id'] for r in rows)
        if len(rows)>=min(12,top_k):
            replace=next((i for i in range(len(rows)-1,0,-1) if counts[rows[i]['paper_id']]>1),None)
            if replace is None:continue
            rows.pop(replace)
        d.update(context_excerpt=excerpt,context_excerpt_start=offset,context_excerpt_end=offset+len(excerpt),
                context_truncated=len(excerpt)<len(original),source_pdf_path=str(pdf),source_status='LITERATURE_SOURCE',
                experimental_conditions=d.get('experimental_conditions')or{},comparability=compare_conditions({},{}),
                source_analysis_only=True,scientific_fact_usable=False,l3_eligible=False,supplementary_condition_page=True)
        rows.append(d);selected.append(d['paper_id'])
        if len(selected)==2:break
    for i,r in enumerate(rows,1):r['citation_id']='S'+str(i)
    return dict(found,results=rows,supplementary_lookup_count=1,supplemented_paper_ids=selected)
