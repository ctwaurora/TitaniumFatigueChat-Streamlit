"""Artifact lifecycle for the existing publisher; no reading or science grants."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path

RECEIPT = 'publication_artifact_manifest.json'
OWNER = '.publication_owner.json'

def digest(data):
    return hashlib.sha256(data).hexdigest()

def tree(root):
    root=Path(root)
    return {p.relative_to(root).as_posix():digest(p.read_bytes()) for p in sorted(root.rglob('*')) if p.is_file()}

def fingerprint(files):
    return digest(json.dumps(files,sort_keys=True,ensure_ascii=False).encode())

def validate(root, pid, pdf_sha, version=None):
    root=Path(root)
    if not (root/RECEIPT).is_file():raise RuntimeError('PUBLICATION_ARTIFACT_INCOMPLETE_RECOVERY_REQUIRED:'+pid)
    receipt=json.loads((root/RECEIPT).read_text(encoding='utf-8'))
    if (receipt['paper_id']!=pid or receipt['pdf_sha256']!=pdf_sha
            or fingerprint(receipt['source_inputs'])!=receipt['input_version']
            or version is not None and receipt['input_version']!=version):
        raise RuntimeError('PUBLICATION_ARTIFACT_IDENTITY_CONFLICT:'+pid)
    actual=tree(root);actual.pop(RECEIPT,None)
    if actual!=receipt['files']:
        raise RuntimeError('PUBLICATION_ARTIFACT_CONTENT_CHANGED:'+pid)
    for source_name,target_name in [('metadata_verification.json','metadata_verification.json'),
            ('paper-card.md','paper_card.md'),('full_source_review.json','full_source_review.json'),
            ('paper_card_compatibility_proof.json','paper_card_compatibility_proof.json')]:
        if digest((root/target_name).read_bytes())!=receipt['source_inputs'].get('review/'+source_name):
            raise RuntimeError('PUBLICATION_REVIEW_INPUT_CHANGED:'+pid)
    status=json.loads((root/'extraction_status.json').read_text(encoding='utf-8'))
    pages=read_rows(root/'page_records.jsonl')
    if (status.get('paper_id')!=pid or status.get('file_hash_sha256')!=pdf_sha
            or status.get('deep_read_complete') is not True
            or len(pages)!=status.get('real_page_count')
            or [p.get('page_number') for p in pages]!=list(range(1,len(pages)+1))
            or any(p.get('paper_id')!=pid for p in pages)):
        raise RuntimeError('PUBLICATION_ARTIFACT_READING_INVALID:'+pid)
    card=(root/'paper_card.md').read_text(encoding='utf-8')
    cp=json.loads((root/'paper_card_compatibility_proof.json').read_text(encoding='utf-8'))
    review=json.loads((root/'full_source_review.json').read_text(encoding='utf-8'))
    if (cp.get('source_sha256')!=pdf_sha or cp.get('paper_card_sha256')!=digest(card.encode())
            or cp.get('structural_complete') is not True or review.get('source_sha256')!=pdf_sha
            or review.get('scientific_review_complete') is not True
            or review.get('reviewed_page_numbers')!=list(range(1,len(pages)+1))):
        raise RuntimeError('PUBLICATION_ARTIFACT_CARD_OR_REVIEW_INVALID:'+pid)
    for name,h in receipt['source_bindings'].items():
        path=Path(name)
        if not path.resolve().is_relative_to(root.resolve()) or digest(path.read_bytes())!=h:
            raise RuntimeError('PUBLICATION_SOURCE_PROOF_INVALID:'+pid)
    deep=root/'deep_read_report.json'
    report=json.loads(deep.read_text(encoding='utf-8'))
    if report.get('deep_read_complete') is not True or report.get('page_record_count')!=len(pages):
        raise RuntimeError('PUBLICATION_DEEP_READ_INCOMPLETE:'+pid)
    if report.get('full_source_scientific_record_sha256'):
        if digest((root/report['full_source_scientific_record']).read_bytes())!=report['full_source_scientific_record_sha256']:
            raise RuntimeError('PUBLICATION_FULL_READING_RECORD_CHANGED:'+pid)
    return receipt

def source_version(item, source_deep):
    source_deep=Path(source_deep)
    files={'deep/'+k:v for k,v in tree(source_deep).items()}
    directory=Path(item['provenance_path']).parent
    # Retrieval receipts change with membership; scientific artifact versions do
    # not. Current retrieval is separately rechecked by promoter.preflight.
    for name in ('metadata_verification.json','paper-card.md','full_source_review.json',
                 'paper_card_compatibility_proof.json','deep_read_report.json',
                 'full_source_scientific_record.json','source_bundle.json'):
        path=directory/name
        if path.is_file():files['review/'+name]=digest(path.read_bytes())
    return fingerprint(files),files

def plan(item, source_deep, target, base_dir, target_pdf):
    pid=item['paper_id'];sha=item['sha256'];target=Path(target);base_dir=Path(base_dir)
    status=json.loads((Path(source_deep)/'extraction_status.json').read_text(encoding='utf-8'))
    if status.get('paper_id')!=pid or status.get('file_hash_sha256')!=sha or not status.get('deep_read_complete'):
        raise RuntimeError('PUBLICATION_SOURCE_IDENTITY_OR_COMPLETENESS:'+pid)
    version,inputs=source_version(item,source_deep)
    result={'input_version':version,'source_inputs':inputs,'legacy_root':str(target.resolve()),
            'target_root':str(target.resolve()),'action':'CREATE','prior_tree':tree(target) if target.exists() else {}}
    if target.exists():
        if (target/RECEIPT).is_file():
            validate(target,pid,sha,version);result['action']='REUSE';return result
        prior=json.loads((target/'extraction_status.json').read_text(encoding='utf-8'))
        if prior.get('paper_id')!=pid or prior.get('file_hash_sha256')!=sha:
            raise RuntimeError('EXISTING_DEEP_READ_IDENTITY_CONFLICT:'+pid)
        import fitz
        pages=read_rows(target/'page_records.jsonl')
        if not pages or not any(p.get('raw_text','').strip() for p in pages):
            raise RuntimeError('EXISTING_DEEP_READ_PROVENANCE_UNCONFIRMED:'+pid)
        norm=lambda t:re.sub(r'\s+','',str(t)).casefold()
        with fitz.open(item['file_path']) as pdf:
            for page in pages:
                number=int(page.get('page_number') or 0)
                if page.get('paper_id')!=pid or not 1<=number<=len(pdf):
                    raise RuntimeError('EXISTING_DEEP_READ_PAGE_IDENTITY_CONFLICT:'+pid)
                # Legacy extraction removed headers/whitespace. Require every
                # retained character in order from the SAME actual PDF page;
                # no similarity threshold certifies a conflicting old cache.
                actual=iter(norm(pdf[number-1].get_text()))
                if not all(any(c==q for c in actual) for q in norm(page.get('raw_text',''))):
                    raise RuntimeError('EXISTING_DEEP_READ_CONTENT_CONFLICT:'+pid)
        # A different completed version needs explicit adjudication. Only the
        # proven PARTIAL -> fully reviewed transition is automatic here.
        review=json.loads((Path(item['provenance_path']).parent/'full_source_review.json').read_text(encoding='utf-8'))
        if (prior.get('deep_read_complete') is not False or prior.get('status')!='PARTIAL'
                or review.get('source_sha256')!=sha or review.get('scientific_review_complete') is not True
                or review.get('paper_card_audit_status')!='PASS'
                or item.get('layered_acceptance',{}).get('L1',{}).get('pass') is not True):
            raise RuntimeError('EXISTING_DEEP_READ_VERSION_CONFLICT:'+pid)
        for row in read_rows(base_dir/'data/paper_manifest.jsonl'):
            if row.get('paper_id')==pid:continue
            ref=Path(str(row.get('page_record_path') or '__none__')).resolve()
            if ref.is_relative_to(target.resolve()):
                raise RuntimeError('DEEP_READ_SHARED_OTHER_ID:'+pid)
        destination=target/'publication_versions'/version[:24]
        result.update(target_root=str(destination.resolve()),action='VERSIONED_CREATE')
        if destination.exists():
            validate(destination,pid,sha,version);result['action']='REUSE'
    return result

def read_rows(path):
    if not Path(path).exists():return []
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8-sig').splitlines() if x.strip()]

def check_plan(item, source_deep, spec):
    version,_=source_version(item,source_deep)
    if version!=spec['input_version']:raise RuntimeError('PUBLICATION_SOURCE_CHANGED')
    root=Path(spec['target_root'])
    if spec['action']=='REUSE':validate(root,item['paper_id'],item['sha256'],version)
    elif root.exists():raise RuntimeError('PUBLICATION_TARGET_APPEARED')
    legacy=Path(spec['legacy_root'])
    if spec['action']=='VERSIONED_CREATE':
        current=tree(legacy)
        # Prior immutable branches may coexist; the original root files cannot
        # change between planning and the transaction acquiring its barrier.
        for key,h in spec['prior_tree'].items():
            if current.get(key)!=h:raise RuntimeError('EXISTING_READING_CHANGED_DURING_PREFLIGHT')

def seal(root, item, spec, source_bindings):
    root=Path(root)
    if (root/RECEIPT).exists():raise RuntimeError('PUBLICATION_ARTIFACT_MANIFEST_ALREADY_EXISTS')
    value={'schema_version':'publication-artifact-1','paper_id':item['paper_id'],
        'pdf_sha256':item['sha256'],'input_version':spec['input_version'],
        'source_inputs':spec['source_inputs'],'source_bindings':source_bindings,'files':tree(root)}
    (root/RECEIPT).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    validate(root,item['paper_id'],item['sha256'],spec['input_version'])
    return value

def publication_root(base_dir,paper):
    """Resolve only explicitly registered, validated published artifacts."""
    root=Path(base_dir)/'data/deep_read'/paper['paper_id']
    if not paper.get('publication_artifact_root'):return root
    resolved=Path(paper['publication_artifact_root']).resolve()
    if not resolved.is_relative_to(root.resolve()):raise RuntimeError('PUBLICATION_ROOT_OUTSIDE_PAPER')
    validate(resolved,paper['paper_id'],paper['file_hash_sha256'],paper['publication_artifact_version'])
    return resolved
