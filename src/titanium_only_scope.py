"""Reading-only material admission; independent of Formal/RAG qualifications."""
from pathlib import Path
import json,hashlib,re
POLICY='titanium-only-source-grounded-20261026'
def enabled(root):
    p=Path(root)/'config/titanium_only_policy.json'
    return p.is_file() and json.loads(p.read_text(encoding='utf-8')).get('enabled')is True
def decision(root,digest):
    p=Path(root)/'outputs/TITANIUM_ONLY_20261026/decisions.json'
    if not p.is_file():return None
    return next((r for r in json.loads(p.read_text(encoding='utf-8'))if r['sha256']==digest),None)
def screen_document(document,root):
    h=document['sha256'];r=decision(root,h)
    category={'TITANIUM':'A','UNRELATED':'D'}.get((r or{}).get('decision'),'C')
    record={'policy':POLICY,'category':category,'pdf_sha256':h,'document_id':document['document_id'],
        'title':document.get('canonical_title')or'',
        'reason':(r or{}).get('reason','TITANIUM_TOPIC_NOT_YET_SOURCE_VERIFIED'),
        'model_calls':0,'source_anchor':(r or{}).get('source_anchor')}
    return record
def source_proof_valid(row,bundle):
    proof=row.get('reading_scope_proof')or{}
    quote=str(proof.get('source_quote')or'')
    compact=lambda s:re.sub(r'\s+','',str(s)).casefold()
    return (proof.get('policy')==POLICY and proof.get('category')=='A'
        and proof.get('pdf_sha256')==row.get('source_sha256') and bool(quote)
        and hashlib.sha256(quote.encode()).hexdigest()==proof.get('source_text_sha256')
        and any(compact(quote)in compact(p.get('text')or'')for p in bundle.get('pages',[])))
