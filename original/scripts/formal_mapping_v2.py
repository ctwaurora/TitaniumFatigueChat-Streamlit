"""Local structured mapping repair. Never invokes a model or PDF parser.

Historical model decisions are immutable inputs, not booleans to flip. Repairs
produce independently hash-bound proofs. Unresolved/global attribution issues
remain blocked; record-specific issues can only be removed by excluding those
records. Cached scientific facts are reconstructed from exact reviewed spans.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import reading_promotion_lane as lane
from filelock import FileLock

OUT = ROOT / 'outputs/FORMAL_GATE_REMEDIATION_V2'
OLD = ROOT / 'outputs/BATCH_FORMAL_GATE_REMEDIATION_273'
CONDITION_KEYS = ('stress_ratio_R', 'temperature', 'environment', 'loading_mode',
                  'surface_treatment', 'heat_treatment', 'frequency',
                  'manufacturing_process', 'stress_amplitude', 'fatigue_regime')

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}

def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()

def norm(value):
    return re.sub(r'\s+', '', str(value or '')).casefold().replace('–', '-').replace('−', '-')

def meaningful(value):
    return value is not None and str(value).strip().upper() not in {'', 'NOT_REPORTED', 'UNKNOWN', 'NONE', 'NULL'}

def write(path, data, cid=None, raw=False):
    content = data if raw else json.dumps(data, ensure_ascii=False, indent=2)+'\n'
    if path.is_file() and path.read_text(encoding='utf-8-sig') == content:
        return
    if cid and path.is_file():
        relative = path.relative_to(lane.INCOMING/cid)
        backup = OUT/'backups'/cid/relative
        if not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix='.tmp')
    with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
        stream.write(content); stream.flush(); os.fsync(stream.fileno())
    for attempt in range(7):
        try:
            os.replace(temporary, path); return
        except PermissionError:
            if attempt == 6: raise
            time.sleep(.05 * 2**attempt)

def table(path):
    if not path.is_file(): return [], []
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)

def csv_text(columns, rows):
    s=io.StringIO(); w=csv.DictWriter(s, fieldnames=columns, extrasaction='ignore', lineterminator='\n')
    w.writeheader(); w.writerows(rows); return s.getvalue()

def chunks(text, limit, split_short=False):
    if not text.strip(): return []
    if split_short and len(text) <= limit:
        middle=max(1,len(text)//2); return [text[:middle], text[middle:]]
    parts=[]; start=0
    while start < len(text):
        end=min(start+limit,len(text))
        if end<len(text):
            split=max(text.rfind('\n',start+limit//2,end),text.rfind(' ',start+limit//2,end))
            if split>start: end=split+1
        parts.append(text[start:end]); start=end
    return parts

def verified_facts(directory, row):
    """Recover prior model facts without accepting truncated quote text as proof."""
    scientific=read(directory/'full_source_scientific_record.json')
    if scientific.get('document_id') != row['candidate_id'] or scientific.get('source_sha256') != row['sha256']:
        return [], {'reason':'NO_SHA_BOUND_SCIENTIFIC_RECORD'}
    bundles=[]
    for name in ('reader_source_bundle.json','source_bundle.json'):
        bundle=read(directory/name)
        if bundle.get('source_sha256')==row['sha256']:
            bundles.append(bundle)
    window_text={}
    for bundle in bundles:
        for page in bundle.get('pages',[]):
            for window in chunks(str(page.get('text') or ''),750,True):
                window_text[(int(page['pdf_page']),sha(window))]=window
    windows={}
    for path in sorted((directory/'reader_windows').glob('*.json')):
        record=read(path)
        if record.get('document_id')==row['candidate_id'] and record.get('reviewed_entire_window') is True:
            windows[(int(record['pdf_page']),record['source_text_sha256'])]=(record,path)
    verified=[]; rejected=Counter()
    for fact in scientific.get('page_grounded_facts',[]):
        key=(int(fact['pdf_page']),fact.get('source_text_sha256'))
        source=window_text.get(key); item=windows.get(key)
        if not source or not item:
            rejected['WINDOW_SOURCE_UNAVAILABLE']+=1; continue
        record,path=item
        matches=[f for f in record.get('facts',[]) if f.get('claim')==fact.get('claim')
                 and f.get('role')==fact.get('role') and f.get('source_span_sha256')==fact.get('source_span_sha256')
                 and f.get('source_segment_ids')==fact.get('source_segment_ids')]
        segments=chunks(source,120)
        try:
            indices=[int(s[1:])-1 for s in fact['source_segment_ids']]
            if not indices or min(indices)<0 or max(indices)>=len(segments): raise ValueError()
            selected=[segments[i] for i in indices]
        except (KeyError,ValueError,IndexError):
            rejected['INVALID_SEGMENT_IDS']+=1; continue
        if not matches or [sha(s) for s in selected] != fact.get('source_span_sha256'):
            rejected['FACT_OR_SPAN_HASH_MISMATCH']+=1; continue
        contiguous=indices==list(range(min(indices),max(indices)+1))
        # Non-contiguous facts remain accessible but are not silently made into
        # contiguous Evidence or used to join distinct experiments.
        verified.append({**fact, 'full_source_quote':''.join(selected),
            'contiguous':contiguous, 'review_window_path':str(path),
            'review_window_sha256':sha(path.read_bytes()),'pdf_sha256':row['sha256'],
            'canonical_paper_id':read(directory/'deep_read_report.json').get('paper_id'),
            'source_local_bundle_id':f"{row['candidate_id']}:p{fact['pdf_page']}:{key[1][:16]}:f{fact['fact_id']}",
            'experiment_id':'NOT_REPORTED', 'cross_experiment_join_performed':False})
    return verified,dict(rejected)

def local_conditions(text):
    """Only literal, source-local fields. Multiple values are not collapsed."""
    value=re.sub(r'\s+',' ',text)
    rules={
        'stress_ratio_R':r'(?:(?:stress|load)(?:ing)? ratio(?: of| was| is)?\s*|\bR\s*=\s*)([-+−]?\d+(?:\.\d+)?)',
        'frequency':r'\b\d+(?:\.\d+)?\s*(?:kHz|Hz)\b',
        'temperature':r'\b(?:room temperature|ambient temperature|\d+(?:\.\d+)?\s*°\s*C)\b',
        'fatigue_regime':r'\b(?:low[- ]cycle fatigue|high[- ]cycle fatigue|very[- ]high[- ]cycle fatigue|dwell fatigue|fretting fatigue)\b',
        'loading_mode':r'\b(?:rotating bending|fully reversed|tension[-– ]tension|tension[-– ]compression)\b',
    }
    result={}; provenance={}
    for field,pattern in rules.items():
        found=list(re.finditer(pattern,value,re.I if field!='stress_ratio_R' else 0))
        vals={m.group(0) for m in found}
        if len(vals)==1:
            literal=next(iter(vals)); result[field]=literal
            provenance[field]={'source_quote':literal,'scope':'EXACT_EVIDENCE_SPAN_ONLY'}
    # Multiple test groups in one quote must remain an explicit unresolved bundle.
    if re.search(r'\b(?:respectively|whereas|versus)\b',value,re.I):
        return {},{}
    return result,provenance

def bibliography_proof(directory,row):
    bib=read(directory/'bibliographic_verification.json')
    checks={
        'verified_bibliography':bib.get('status')=='VERIFIED_BIBLIOGRAPHY_ONLY',
        'pdf_sha_match':bib.get('pdf_sha256')==row['sha256'],
        'no_conflicts':not bib.get('critical_conflicts'),
        'doi_match':bool(row.get('doi')) and lane.normalized_doi(bib.get('doi'))==lane.normalized_doi(row.get('doi')),
        'title_match':float(bib.get('title_similarity') or 0)>=.9,
        'front_title_match':float(bib.get('pdf_front_title_word_coverage') or 0)>=.85,
        'author_match':bib.get('first_author_match') is True,
        'year_match':bib.get('year_match') is True,
    }
    fields={target:bib.get(source) for target,source in {'title':'title','authors':'authors','year':'year','DOI':'doi',
        'journal':'registrar_journal','volume':'registrar_volume','issue':'registrar_issue','pages':'registrar_pages_or_article_number'}.items()}
    return {'schema_version':'bibliography-equivalence-v2','status':'BIBLIOGRAPHIC_IDENTITY_VERIFIED' if all(checks.values()) else 'INCOMPLETE',
            'document_id':read(directory/'deep_read_report.json').get('paper_id'),'candidate_id':row['candidate_id'],
            'pdf_sha256':row['sha256'],'checks':checks,'fields':fields,
            'verified_fields':[k for k,v in fields.items() if v is not None and v!=''],
            'input_sha256':sha((directory/'bibliographic_verification.json').read_bytes()) if bib else None,
            'scientific_metadata_approval_inferred':False}

def curated_decision(decision,evidence,conditions):
    """Record-level pruning is not a new model decision; never erase global issues."""
    ids={e['evidence_id'] for e in evidence}; accepted=set(decision.get('accepted_evidence_ids') or [])
    reviewed=set(decision.get('reviewed_evidence_ids') or [])
    removed=set(); global_issues=[]
    for issue in decision.get('unresolved_issues') or []:
        named=set(re.findall(r'EV_[A-Fa-f0-9]+',str(issue)))
        if not named or not named<=reviewed: global_issues.append(issue)
        else: removed.update(named)
    accepted-=removed
    supporting=set(decision.get('supporting_evidence_ids') or []) & accepted
    # A condition-method record may be valid without being a result. It never
    # counts toward the condition-matched-result minimum.
    condition_ids=set(decision.get('condition_supported_evidence_ids') or [])
    by_id={c['evidence_id']:c for c in conditions}
    matched={eid for eid in condition_ids & supporting if any(meaningful(by_id.get(eid,{}).get(k)) for k in CONDITION_KEYS)}
    checks={'cached_model_resolved':decision.get('resolved') is True,
            'no_global_unresolved_issues':not global_issues,
            'accepted_reviewed_and_present':bool(accepted) and accepted<=reviewed and accepted<=ids,
            'five_accepted':len(accepted)>=5,'three_current_study_results':len(supporting)>=3,
            'two_condition_matched_results':len(matched)>=2}
    return {'pass':all(checks.values()),'checks':checks,'accepted':sorted(accepted),
            'supporting':sorted(supporting),'condition_results':sorted(matched),
            'excluded_issue_ids':sorted(removed),'condition_only_ids':sorted(condition_ids-supporting),
            'global_issues':global_issues}

def material_source(decision,pages):
    material=str(decision.get('primary_material') or '')
    quote=str(decision.get('primary_material_source_quote') or '')
    matched=[p for p,t in pages.items() if len(norm(quote))>=15 and norm(quote) in norm(t)]
    # Preserve the reviewed material instead of silently replacing unknown alloys
    # with Ti64. A Ti-bearing coating on a non-Ti substrate is not sufficient.
    eligible=bool(re.search(r'(?i)\btitanium\b|\bTi[-– ]?\d|\bTiAl\b|\bTC\d|\bVT\d',material))
    excluded=bool(re.search(r'(?i)NiTi|nitinol|TiO2|titanium dioxide|\bsteel\b|\balumin(?:um|ium)\b|\bmagnesium\b',material))
    return {'verified':bool(matched) and eligible and not excluded,'material':material,
            'source_quote':quote,'pages':matched,'source_quote_sha256':sha(quote)}

STRUCTURED_MAPPING_RULE_VERSION = 'formal-v3-five-three-two'

def evaluate_structured_mapping_gate(directory:Path,digest:str,paper_id:str, *,
                                     rule_version:str=STRUCTURED_MAPPING_RULE_VERSION,
                                     shadow_input:dict|None=None,
                                     shadow_cache_dir:Path|None=None) -> dict:
    """Single versioned science-proof entry used by curation and preflight.

    This preserves the historical V2/V3 count rule. V4 claim coverage is a
    separate shadow assessment and cannot silently change this release gate.
    """
    if rule_version != STRUCTURED_MAPPING_RULE_VERSION:
        from scripts.formal_gate_semantics_v4 import RULE_VERSION, assemble_claim_window, assess_paper
        if rule_version != RULE_VERSION or shadow_input is None or shadow_cache_dir is None:
            raise ValueError('SHADOW_RULE_OR_INPUT_MISSING')
        if shadow_input.get('paper_id') != paper_id or shadow_input.get('pdf_sha256') != digest:
            return {'rule_version': RULE_VERSION, 'status': 'BLOCKED', 'pass': False,
                    'reason': 'SHADOW_SOURCE_IDENTITY_MISMATCH', 'checks': {}}
        payload_hash = sha(json.dumps(shadow_input, sort_keys=True, ensure_ascii=False))
        cache_path = Path(shadow_cache_dir) / f'{paper_id}.{RULE_VERSION}.json'
        cached = read(cache_path)
        if (cached.get('input_sha256') == payload_hash and cached.get('pdf_sha256') == digest
                and cached.get('paper_id') == paper_id and cached.get('rule_version') == RULE_VERSION):
            return cached
        claims = shadow_input.get('claims') or []
        pages = {int(key): value for key, value in (shadow_input.get('pages') or {}).items()}
        windows = [assemble_claim_window(claim, shadow_input.get('evidence') or [],
                   shadow_input.get('bundles') or [], pages, digest) for claim in claims]
        assessment = assess_paper(claims, windows, shadow_input.get('legacy_diagnostics') or {})
        inventory_audited = shadow_input.get('critical_claim_inventory_audited') is True
        methods_by_id = {str(bundle.get('fact_id')): bundle for bundle in shadow_input.get('bundles') or []
                         if bundle.get('role') == 'method'}
        method_sections = {'methods', 'materials and methods', 'experimental', 'experimental methods',
                           'experimental procedure', 'methodology'}
        method_provenance = all(
            any(str(methods_by_id.get(fact_id, {}).get('section') or '').strip().casefold()
                in method_sections for fact_id in window.get('method_fact_ids') or [])
            for window in windows if window.get('claim_id') in {
                str(claim.get('claim_id') or claim.get('evidence_id') or '')
                for claim in claims if claim.get('critical') is True
            }
        ) and bool(windows)
        passed = inventory_audited and assessment['status'] == 'CLAIM_COVERAGE_PASS' and method_provenance
        reason = (assessment['reason'] if passed else
                  'CRITICAL_CLAIM_INVENTORY_NOT_AUDITED' if not inventory_audited else
                  'METHOD_SECTION_PROVENANCE_UNVERIFIED' if assessment['status'] == 'CLAIM_COVERAGE_PASS'
                  and not method_provenance else assessment['reason'])
        outcome = {'rule_version': RULE_VERSION,
                   'status': 'PASS' if passed else 'BLOCKED', 'pass': passed,
                   'reason': reason,
                   'checks': {'critical_claim_inventory_audited': inventory_audited,
                              'critical_claims_source_aligned': assessment['status'] == 'CLAIM_COVERAGE_PASS',
                              'method_section_provenance': method_provenance},
                   'assessment': assessment, 'windows': windows, 'paper_id': paper_id,
                   'pdf_sha256': digest, 'input_sha256': payload_hash}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=cache_path.parent,
                                         prefix=cache_path.name+'.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(outcome, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, cache_path)
        return outcome

    def result(reason, checks=None):
        checks = checks or {}
        return {'rule_version':STRUCTURED_MAPPING_RULE_VERSION,
                'status':'PASS' if checks and all(checks.values()) else 'BLOCKED',
                'pass':bool(checks) and all(checks.values()),
                'reason':reason, 'checks':checks}

    proof=read(directory/'structured_mapping_proof_v2.json')
    if (proof.get('status')!='STRUCTURED_EQUIVALENCE_VERIFIED' or proof.get('pdf_sha256')!=digest
            or proof.get('paper_id')!=paper_id): return result('PROOF_IDENTITY_OR_STATUS_INVALID')
    for relative,expected in proof.get('artifact_hashes',{}).items():
        path=(directory/relative).resolve()
        if directory.resolve() not in path.parents or not path.is_file() or sha(path.read_bytes())!=expected:
            return result('PROOF_ARTIFACT_HASH_INVALID')
    required={'targeted_formal_remediation.json','full_source_review.json','metadata_verification.json',
              'bibliographic_verification.json',
              'isolated_evidence_workspace/data/evidence/trusted_evidence.csv',
              'isolated_evidence_workspace/data/evidence/condition_evidence_records.jsonl'}
    if not required<=set(proof.get('artifact_hashes',{})):
        return result('PROOF_REQUIRED_ARTIFACT_MISSING')
    _,evidence=table(directory/'isolated_evidence_workspace/data/evidence/trusted_evidence.csv')
    conditions=lane.read_jsonl(directory/'isolated_evidence_workspace/data/evidence/condition_evidence_records.jsonl')
    decision=read(directory/'targeted_formal_remediation.json').get('decision') or {}
    curated=curated_decision(decision,evidence,conditions)
    pages_path=directory/'isolated_evidence_workspace/data/deep_read'/paper_id/'page_records.jsonl'
    pages={int(p['page_number']):str(p.get('raw_text') or '') for p in lane.read_jsonl(pages_path)}
    by_id={e['evidence_id']:e for e in evidence}
    quote_pass=all(e.get('paper_id')==paper_id and len(norm(e.get('original_text')))>=15 and
                   norm(e['original_text']) in norm(pages.get(int(e['page_number']),'')) for e in evidence)
    link_pass=len(conditions)==len(evidence) and len({c['evidence_id'] for c in conditions})==len(evidence) and all(
        c.get('canonical_paper_id')==paper_id and c['evidence_id'] in by_id and
        str(c.get('page_number'))==str(by_id[c['evidence_id']]['page_number']) for c in conditions)
    checks={'historical_curated_decision':curated['pass'],
            'source_quotes_aligned':quote_pass,
            'condition_evidence_links_aligned':link_pass,
            'accepted_evidence_matches_workspace':set(curated['accepted'])==set(by_id)}
    return result('ALL_HISTORICAL_CHECKS_PASS' if all(checks.values()) else 'HISTORICAL_CHECK_BLOCKED', checks)

def mapping_valid(directory:Path,digest:str,paper_id:str) -> bool:
    """Compatibility adapter for existing V2/V3 callers."""
    return evaluate_structured_mapping_gate(directory,digest,paper_id)['pass']

def process(row,apply=False):
    cid=row['candidate_id']; directory=lane.INCOMING/cid
    deep=read(directory/'deep_read_report.json'); pid=deep.get('paper_id','')
    workspace=directory/'isolated_evidence_workspace'
    identity_repair=False
    if not pid:
        scientific=read(directory/'full_source_scientific_record.json')
        review=read(directory/'full_source_review.json')
        bundle=read(directory/'source_bundle.json')
        existing_id=scientific.get('paper_id')
        cached=bundle.get('pages') or []
        expected=int(row.get('integrity',{}).get('page_count') or 0)
        if (existing_id and existing_id==review.get('paper_id') and
            all(d.get('source_sha256')==row['sha256'] for d in (scientific,review,bundle)) and
            scientific.get('document_id')==cid and review.get('scientific_review_complete') is True and
            {int(p['pdf_page']) for p in cached}==set(range(1,expected+1)) and
            all(str(p.get('text') or '').strip() for p in cached)):
            pid=existing_id; deep['paper_id']=pid; identity_repair=True
            if apply:
                records=[]
                for page in cached:
                    headings=[s for s in bundle.get('sections',[]) if int(s.get('pdf_page') or 0)<=int(page['pdf_page'])]
                    section=headings[-1].get('title','unclassified') if headings else 'unclassified'
                    records.append({'paper_id':pid,'page_number':int(page['pdf_page']),'raw_text':page['text'],
                        'section_title':section,'parse_status':'REUSED_SHA_BOUND_EXISTING_CACHE',
                        'source_sha256':row['sha256'],'source_text_sha256':sha(page['text'])})
                write(workspace/'data/deep_read'/pid/'page_records.jsonl',
                    ''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in records),cid,True)
                write(directory/'deep_read_report.json',deep,cid)
    evidence_path=workspace/'data/evidence/trusted_evidence.csv'
    condition_path=workspace/'data/evidence/condition_evidence_records.jsonl'
    page_path=workspace/'data/deep_read'/pid/'page_records.jsonl'
    columns,evidence=table(evidence_path); conditions=lane.read_jsonl(condition_path)
    pages={int(p['page_number']):str(p.get('raw_text') or '') for p in lane.read_jsonl(page_path)}
    before_count=len(evidence)
    proof=bibliography_proof(directory,row)
    facts,fact_errors=verified_facts(directory,row)
    field_ids=read(directory/'full_source_scientific_record.json').get('field_fact_ids') or {}
    condition_fields={'fatigue_regime','loading_mode','stress_strain_control','stress_ratio_R','frequency','temperature',
                      'environment','surface_state','heat_treatment','specimen','process'}
    condition_fact_ids={i for k,values in field_ids.items() if k in condition_fields for i in values}
    fact_bundles=[]
    for f in facts:
        if f['fact_id'] not in condition_fact_ids or f['role'] not in {'method','result'} or not f['contiguous']: continue
        fields,anchors=local_conditions(f['full_source_quote'])
        # All facts remain as explicit sourced text even if no safely normalizable
        # scalar exists. 'mapped' is not synonymous with complete experimental attribution.
        links=[e['evidence_id'] for e in evidence if int(e['page_number'])==f['pdf_page']
               and norm(f['full_source_quote']) in norm(e['original_text'])]
        fact_bundles.append({**f,'condition_fields':fields,'field_provenance':anchors,'evidence_ids':links,
                             'result_attribution_verified':False})
    recovered=[]
    if not evidence:
        for f in facts:
            if f['role'] not in {'method','result'} or not f['contiguous']: continue
            quote=f['full_source_quote']; page=f['pdf_page']
            if len(norm(quote))<30 or norm(quote) not in norm(pages.get(page,'')): continue
            recovered.append({'evidence_id':'EV_V2_'+sha(cid+str(f['fact_id'])+quote)[:20].upper(),
                'paper_id':pid,'claim':f['claim'],'original_text':quote,'page_number':page,
                'section':f['section'],'role':f['role'],'review_status':'RECOVERED_FROM_VERIFIED_READER_SPANS',
                'fact_id':f['fact_id'],'source_bundle_id':f['source_local_bundle_id'],
                'source_text_hash':sha(pages[page]),'source_quote_sha256':sha(quote)})
    targeted=read(directory/'targeted_formal_remediation.json')
    decision=targeted.get('decision') or {}
    original=curated_decision(decision,evidence,conditions)
    by_e={e['evidence_id']:e for e in evidence}
    field_updates=[]
    for c in conditions:
        e=by_e.get(c.get('evidence_id'))
        if not e or c.get('canonical_paper_id')!=pid or e.get('paper_id')!=pid: continue
        quote=e.get('original_text',''); page=int(e['page_number'])
        if norm(quote) not in norm(pages.get(page,'')): continue
        values,anchors=local_conditions(quote)
        changes={k:v for k,v in values.items() if not meaningful(c.get(k))}
        if changes:
            c.update(changes)
            c.setdefault('field_provenance_v2',{}).update({k:{**anchors[k],'page':page,'pdf_sha256':row['sha256'],
                'evidence_id':e['evidence_id'],'source_text_hash':sha(pages[page]),'quote_sha256':sha(quote)} for k in changes})
            c['condition_bundle_id']=pid+':'+e['evidence_id']
            c['experiment_id']=c.get('experiment_id') or 'NOT_REPORTED'
            field_updates.append({'evidence_id':e['evidence_id'],'fields':sorted(changes)})
    mapped=curated_decision(decision,evidence,conditions)
    source=material_source(decision,pages)
    # A cached material quote may have layout-only whitespace differences. It is
    # accepted only against actual cached page text; no new material inference.
    metadata=read(directory/'metadata_verification.json')
    metadata_mapped=False
    if proof['status']=='BIBLIOGRAPHIC_IDENTITY_VERIFIED':
        fields=proof['fields']
        metadata.update(fields)
        metadata.update(candidate_id=cid,document_id=pid,critical_conflicts=[],
            bibliography_equivalence_proof=str(directory/'bibliography_equivalence_v2.json'))
        verified=set(metadata.get('verified_fields') or []) | set(proof['verified_fields'])
        if decision.get('resolved') is True and source['verified'] and not mapped['global_issues']:
            metadata.update(primary_material=source['material'],primary_material_source_quote=source['source_quote'],
                primary_process=decision.get('primary_process') or 'NOT_REPORTED',study_type=decision.get('study_type'),
                evidence_tier=metadata.get('evidence_tier') or 'TIER2_NEAR_DOMAIN',
                publication_stage=metadata.get('publication_stage') or 'PUBLISHED_ARTICLE_VERSION_UNSPECIFIED',
                open_access_status=metadata.get('open_access_status') or 'EXISTING_PUBLIC_LEGAL_ROUTE')
            verified.update({'primary_material','primary_process','study_type','publication_stage','open_access_status'})
        metadata['verified_fields']=sorted(verified); metadata_mapped=True
    accepted=set(mapped['accepted'])
    curated_e=[e for e in evidence if e['evidence_id'] in accepted]
    curated_c=[c for c in conditions if c['evidence_id'] in accepted]
    aligned=bool(curated_e) and all(e.get('paper_id')==pid and len(norm(e.get('original_text')))>=15
          and norm(e['original_text']) in norm(pages.get(int(e['page_number']),'')) for e in curated_e)
    linked=len(curated_c)==len(curated_e) and all(c.get('canonical_paper_id')==pid and
        str(c.get('page_number'))==str(by_e[c['evidence_id']]['page_number']) for c in curated_c)
    semantic_pass=(mapped['pass'] and aligned and linked and targeted.get('source_sha256')==row['sha256'])
    result={'candidate_id':cid,'paper_id':pid,'metadata_identity_mapped':metadata_mapped,
        'existing_paper_id_restored':identity_repair,
        'bibliography_checks':proof['checks'],'scientific_material_proof':source['verified'],
        'condition_fact_bundles':len(fact_bundles),'condition_facts_linked_to_evidence':sum(bool(f['evidence_ids']) for f in fact_bundles),
        'condition_scalar_records_repaired':len(field_updates),'evidence_before':before_count,
        'empty_evidence_recovered_records':len(recovered),'verified_fact_count':len(facts),'fact_rejections':fact_errors,
        'original_condition_subset_constraint':set(decision.get('condition_supported_evidence_ids') or [])<=set(decision.get('supporting_evidence_ids') or []),
        'original_condition_result_count':len(original['condition_results']), 'mapped':mapped,
        'semantic_mapping_pass':semantic_pass,'new_model_calls':0,'whole_paper_reread':False}
    if apply:
        write(directory/'bibliography_equivalence_v2.json',proof,cid)
        if metadata_mapped: write(directory/'metadata_verification.json',metadata,cid)
        write(directory/'cached_condition_bundles_v2.json',{'candidate_id':cid,'paper_id':pid,'pdf_sha256':row['sha256'],
              'bundles':fact_bundles,'cross_experiment_join_performed':False,'semantic_gate_pass':False},cid)
        write(directory/'recovered_evidence_v2.json',{'candidate_id':cid,'paper_id':pid,'pdf_sha256':row['sha256'],
              'records':recovered,'status':'DRAFT_RECOVERED_NOT_FORMAL','requires_result_condition_attribution':bool(recovered)},cid)
        if recovered and not evidence:
            active_columns,_=table(ROOT/'data/evidence/trusted_evidence.csv')
            # Restore actual structured rows, but leave semantic approval false.
            # Every recovered claim was already reviewed in a SHA-bound window.
            recovered_rows=[]; recovered_conditions=[]
            for ev in recovered:
                values,anchors=local_conditions(ev['original_text'])
                record={key:'' for key in active_columns}
                record.update({key:ev[key] for key in ('evidence_id','paper_id','claim','original_text','page_number','section','review_status')})
                record.update(canonical_paper_id=pid,evidence_type=ev['role'],
                    source_method='CACHED_REVIEWED_WINDOW_MAPPING_V2',extraction_method='EXACT_SEGMENT_HASH_RECONSTRUCTION',
                    experimental_conditions=json.dumps(values,ensure_ascii=False),support_or_counter='UNRESOLVED',
                    directness='NOT_REPORTED',confidence='NOT_REPORTED')
                recovered_rows.append(record)
                recovered_conditions.append({'condition_evidence_id':'CE_'+ev['evidence_id'],
                    'evidence_id':ev['evidence_id'],'canonical_paper_id':pid,'claim':ev['claim'],
                    'original_text':ev['original_text'],'page_number':ev['page_number'],'section':ev['section'],
                    **{k:'NOT_REPORTED' for k in CONDITION_KEYS},**values,
                    'source_hash':row['sha256'],'source_text_hash':ev['source_text_hash'],
                    'condition_bundle_id':ev['source_bundle_id'],
                    'experiment_id':'NOT_REPORTED','field_provenance_v2':anchors,
                    'status':'DRAFT_RESULT_ATTRIBUTION_PENDING'})
            write(evidence_path,csv_text(active_columns,recovered_rows),cid,True)
            write(condition_path,''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in recovered_conditions),cid,True)
            deep.update(evidence_count=len(recovered_rows),condition_evidence_count=len(recovered_conditions),
                        evidence_gate_pass=False,evidence_gate_reasons=['RECOVERED_CACHED_FACTS_NEED_RESULT_CONDITION_ATTRIBUTION'])
            write(directory/'deep_read_report.json',deep,cid)
        if field_updates or semantic_pass:
            write(condition_path,''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in (curated_c if semantic_pass else conditions)),cid,True)
        if semantic_pass:
            write(evidence_path,csv_text(columns,curated_e),cid,True)
            deep.update(evidence_count=len(curated_e),condition_evidence_count=len(curated_c),evidence_gate_pass=True)
            write(directory/'deep_read_report.json',deep,cid)
            write(directory/'evidence_alignment_review.json',{'candidate_id':cid,'paper_id':pid,
                'status':'EVIDENCE_CONDITION_PROVENANCE_VERIFIED','source_sha256':row['sha256'],
                'evidence_count':len(curated_e),'condition_evidence_count':len(curated_c),'unresolved_issues':[],
                'supporting_evidence_ids':mapped['supporting'],'condition_supported_evidence_ids':mapped['condition_results'],
                'excluded_issue_ids':mapped['excluded_issue_ids'],'model_assessed':True,'new_model_call':False,
                'proof_path':str(directory/'structured_mapping_proof_v2.json')},cid)
            inputs=['targeted_formal_remediation.json','full_source_review.json','metadata_verification.json',
                'bibliographic_verification.json','paper-card.md','paper_card_compatibility_proof.json','deep_read_report.json',
                'isolated_evidence_workspace/data/evidence/trusted_evidence.csv',
                'isolated_evidence_workspace/data/evidence/condition_evidence_records.jsonl',
                str(page_path.relative_to(directory)).replace('\\','/')]
            write(directory/'structured_mapping_proof_v2.json',{'status':'STRUCTURED_EQUIVALENCE_VERIFIED',
                'schema_version':'structured-mapping-v2','candidate_id':cid,'paper_id':pid,'pdf_sha256':row['sha256'],
                'material_source_proof':source,'curated_decision':mapped,'original_model_decision_unchanged':True,
                'artifact_hashes':{n:sha((directory/n).read_bytes()) for n in inputs if (directory/n).is_file()},
                'created_at':datetime.now(timezone.utc).isoformat()},cid)
        write(directory/'structured_mapping_result_v2.json',result,cid)
    return result

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--apply',action='store_true'); args=parser.parse_args()
    start=time.monotonic(); OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'mapping.lock'),timeout=0):
        if args.apply and (OUT/'mapping_results.json').is_file():
            completed=read(OUT/'mapping_results.json')
            if len(completed)==270:
                raise RuntimeError('LOCAL_MAPPING_ALREADY_COMPLETE: resume curation/promotion, do not repeat mapping')
        _,matrix=table(ROOT/'outputs/FORMAL_GATE_FAILURE_AUDIT_270/formal_gate_failure_matrix.csv')
        wanted={r['candidate_id'] for r in matrix}
        rows=[r for r in read(OLD/'frozen_cohort.json') if r['candidate_id'] in wanted]
        if len(rows)!=270: raise RuntimeError('FROZEN_270_COHORT_MISMATCH')
        active=lane.read_jsonl(lane.ACTIVE)
        if len(active)!=382: raise RuntimeError('BASELINE_CHANGED_REQUIRES_RESUME_NOT_REAPPLY')
        if not (OUT/'baseline.json').exists(): write(OUT/'baseline.json',{'formal':active,'audit_rows':matrix})
        priorities={r['candidate_id']:(0 if r['model_resolved']=='True' and r['semantic_audit_status']=='TARGETED_SEMANTIC_BLOCKED' else
                                     1 if r['bibliography_verified']=='True' else 2) for r in matrix}
        rows.sort(key=lambda r:(priorities[r['candidate_id']],r['candidate_id']))
        results=[]
        for row in rows:
            results.append(process(row,args.apply))
            if len(results)%25==0:
                write(OUT/'checkpoint.json',{'processed':len(results),'total':270,'model_calls':0})
        write(OUT/('mapping_results.json' if args.apply else 'mapping_dry_run.json'),results)
        print(json.dumps({'papers':len(results),'identity_mapped':sum(r['metadata_identity_mapped'] for r in results),
              'semantic_mapping_pass':sum(r['semantic_mapping_pass'] for r in results),
              'condition_bundle_papers':sum(r['condition_fact_bundles']>0 for r in results),
              'condition_scalar_papers':sum(r['condition_scalar_records_repaired']>0 for r in results),
              'empty_evidence_recovered_papers':sum(r['empty_evidence_recovered_records']>0 for r in results),
              'elapsed_seconds':round(time.monotonic()-start,2),'model_calls':0}))

if __name__=='__main__': main()
