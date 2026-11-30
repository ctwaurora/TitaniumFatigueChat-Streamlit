"""Consumption boundary, not a scientific verifier. Opt-in per-paper overlay.

Legacy records are not reclassified. Layered papers require exact, hash-bound
L2 receipts; broad page/section chunks are never verified by paper membership.
"""
import hashlib
import json
import re
from pathlib import Path

def load_consumption_policy(base_dir):
    path=Path(base_dir)/'data/system/layered_evidence_consumption.json'
    hold_path=Path(base_dir)/'data/system/evidence_review_hold_v4.json'
    if not path.exists() and not hold_path.exists():return None
    try:
        policy=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'policy':'document-evidence-graph-shadow-1','papers':{}}
        if policy.get('policy')!='document-evidence-graph-shadow-1' or not isinstance(policy.get('papers'),dict):raise ValueError('INVALID_POLICY')
        if any(not isinstance(p,dict) or not isinstance(p.get('claims',{}),dict) for p in policy['papers'].values()):raise ValueError('INVALID_PAPER_POLICY')
        if any(not isinstance(c,dict) for p in policy['papers'].values() for c in p.get('claims',{}).values()):raise ValueError('INVALID_CLAIM_POLICY')
        if hold_path.exists():
            held=json.loads(hold_path.read_text(encoding='utf-8'))
            if held.get('schema_version')!='tfc-evidence-review-hold-1.0' or not isinstance(held.get('entries'),list):raise ValueError('INVALID_REVIEW_HOLD')
            if any(not isinstance(r,dict) for r in held['entries']):raise ValueError('INVALID_REVIEW_HOLD_ENTRY')
            policy['review_holds']=[{'paper_id':r['paper_id'],'evidence_id':r['evidence_id']}
                for r in held['entries'] if r.get('status')=='PENDING_EXPERIMENT_ATTRIBUTION_REVIEW' and r.get('paper_id') and r.get('evidence_id')]
        return policy
    except (OSError,ValueError,TypeError):return {'invalid':True,'papers':{}}

def consumption_version(base_dir):
    path=Path(base_dir)/'data/system/layered_evidence_consumption.json'
    hold=Path(base_dir)/'data/system/evidence_review_hold_v4.json'
    if not path.exists() and not hold.exists():return ''
    h=hashlib.sha256(path.read_bytes() if path.exists() else b'NO_LAYERED_POLICY')
    h.update(hold.read_bytes() if hold.exists() else b'NO_REVIEW_HOLD')
    index_manifest=Path(base_dir)/'data/rag/manifest.json'
    h.update(hashlib.sha256(index_manifest.read_bytes()).digest() if index_manifest.is_file() else b'INDEX_MISSING')
    policy=load_consumption_policy(base_dir)
    dependencies=set()
    for paper in policy.get('papers',{}).values():
        for claim in paper.get('claims',{}).values():
            dependencies.update(str(claim.get(k,'')) for k in ('receipt_path','proof_path'))
    for name in sorted(dependencies):
        p=Path(name);h.update(name.encode())
        h.update(hashlib.sha256(p.read_bytes()).digest() if p.is_file() else b'MISSING')
    return ':layered:'+h.hexdigest()

def annotate_consumption(row, policy):
    result=dict(row)
    # Reuse the existing per-evidence review hold across Graph, vector fallback
    # and direct skill consumers. It does not reclassify the parent document.
    pid=str(row.get('paper_id') or row.get('canonical_paper_id') or row.get('document_id') or '')
    eid=str(row.get('evidence_id') or row.get('source_id') or row.get('doc_id') or row.get('created_from') or '').removeprefix('COND_')
    if any(r.get('paper_id')==pid and r.get('evidence_id')==eid for r in (policy or {}).get('review_holds',[])):
        result.update(l2_status='UNRESOLVED',scientific_fact_usable=False,l3_eligible=False,
                      consumption_reason='PENDING_EXPERIMENT_ATTRIBUTION_REVIEW')
        return result
    declared_layered=row.get('layered_document') or row.get('document_acceptance_policy')=='document-evidence-graph-shadow-1'
    if policy is None and not declared_layered:return result
    if policy is None:policy={'papers':{},'invalid':True}
    pid=str(row.get('paper_id') or row.get('canonical_paper_id') or row.get('document_id') or '')
    if pid not in policy.get('papers',{}) and not policy.get('invalid') and not declared_layered:return result
    paper=policy.get('papers',{}).get(pid,{})
    eid=str(row.get('evidence_id') or row.get('source_id') or row.get('claim_id') or
            (row.get('doc_id') if row.get('index_type')=='evidence' else '') or '')
    item=paper.get('claims',{}).get(eid,{})
    verified=False
    try:
        receipt=Path(item['receipt_path']);payload=receipt.read_bytes()
        check=json.loads(payload)
        proof=json.loads(Path(item['proof_path']).read_text(encoding='utf-8-sig'))
        proof_hash=hashlib.sha256(json.dumps(proof,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        window=next(w for w in check['windows'] if w['claim_id']==item['claim_id'])
        source=next(e for e in proof['evidence'] if e['evidence_id']==eid)
        text=str(row.get('original_text') or row.get('text') or row.get('source_text') or row.get('claim_text') or '')
        source_text=str(source.get('original_text') or '')
        verified=(hashlib.sha256(payload).hexdigest()==item['receipt_sha256'] and
            check.get('paper_id')==pid and check.get('pdf_sha256')==paper['pdf_sha256'] and
            check.get('rule_version')=='formal-claim-experiment-provenance-v4.1' and
            check.get('input_sha256')==proof_hash and
            window.get('status')=='SOURCE_ALIGNED' and
            window.get('evidence_id')==eid and
            bool(source_text) and hashlib.sha256(source_text.encode()).hexdigest()==item['text_sha256'] and
            re.sub(r'\s+',' ',text).strip()==re.sub(r'\s+',' ',source_text).strip() and
            str(row.get('page_number') or row.get('page'))==str(item['page']) and
            str(source.get('page_number'))==str(item['page']) and source.get('section')==item['section'] and
            (row.get('pdf_sha256') or row.get('source_hash') or row.get('file_hash_sha256'))==paper['pdf_sha256'] and
            bool(item.get('section')) and row.get('section')==item['section'] and not item.get('conflict_hold') and
            not paper.get('conflict_hold') and not policy.get('invalid'))
    except (KeyError,StopIteration,OSError,ValueError,TypeError):pass
    unresolved=item.get('status') if item.get('status') in {'UNRESOLVED','BLOCKED','CONFLICT'} else 'UNVERIFIED'
    result.update(l2_status='VERIFIED' if verified else unresolved,
        scientific_fact_usable=verified,layered_document=True,
        l3_eligible=verified and item.get('graph_gate_pass') is True,
        consumption_reason='HASH_BOUND_L2_RECEIPT' if verified else 'L2_PROOF_ABSENT_STALE_OR_UNRESOLVED')
    return result

def fact_usable(row):
    if row.get('layered_document') or row.get('document_acceptance_policy')=='document-evidence-graph-shadow-1':
        return row.get('scientific_fact_usable') is True
    return row.get('scientific_fact_usable') is not False

def safe_skill_input(value):
    """Prevent bypass by direct skill callers and prebuilt bundles."""
    from dataclasses import replace
    fields=('retrieved_evidence','condition_evidence','formula_records','support_evidence',
            'counter_evidence','condition_dependent_evidence','alternative_mechanism_evidence','supporting_context_evidence')
    rejected=[r for name in fields for r in getattr(value,name,[]) if not fact_usable(r)]
    if not rejected:return value
    safe={name:[r for r in getattr(value,name,[]) if fact_usable(r)] for name in fields}
    # Rebuild from safe rows via the existing bundle builder, rather than trusting
    # a previous bundle that may have synthesized an unverified statement.
    from src.evidence_bundle import build_evidence_bundle
    bundle=build_evidence_bundle(value.user_query,safe['support_evidence'],safe['counter_evidence'],safe['condition_dependent_evidence'],
        alternative=safe['alternative_mechanism_evidence'],supporting_context=safe['supporting_context_evidence'],
        retrieved_pool=safe['retrieved_evidence'],query_frame=value.query_frame,dataset_version=value.dataset_version).as_dict()
    bundle['unverified_evidence']=[{k:r.get(k) for k in ('evidence_id','doc_id','paper_id','page_number','section','l2_status','consumption_reason')} for r in rejected]
    return replace(value,**safe,evidence_bundle=bundle,previous_output=None)
