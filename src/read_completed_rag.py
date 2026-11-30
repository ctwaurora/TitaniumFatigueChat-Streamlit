"""Read-completed source partition. Neither Formal membership nor fact eligibility.

Reuses the production Stage-3 BM25/vector/lookup components. Immutable builds
are activated by one pointer, and never overwrite the Formal RAG or reviews.
"""
from __future__ import annotations
import json,hashlib,re,shutil,sqlite3,uuid,html,unicodedata
from pathlib import Path
from collections import Counter
from functools import lru_cache
from src.local_state_io import atomic_write_json,atomic_write_jsonl,publication_session
from src.serving_generation import POINTER as SERVING_POINTER,pinned_pair,pinned_read,read_pair

POLICY='read-completed-source-1'
SCOPE_POLICY='titanium-alloy-primary-lens-and-bound-material-3'
def read(path,default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return {} if default is None else default
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()
def norm(text):return re.sub(r'\W+','',str(text).casefold())
def title_text(text):
    text=html.unescape(str(text)).replace('α','alpha').replace('β','beta')
    text=text.translate(str.maketrans({c:'-' for c in '‐‑‒–—−'})).replace('\u00ad','')
    text=re.sub(r'(\w)[-–]\s*\n(\w)',r'\1\2',text)
    return ''.join(c for c in unicodedata.normalize('NFKD',text.casefold()) if not unicodedata.combining(c))
def root(base):return Path(base)/'data/read_completed_rag'
def pointer(base):return root(base)/'active.json'
def version(base):
    path=pointer(base)
    return sha(path) if path.is_file() else 'disabled'

def inventory(base):
    import fitz
    from src.pdf_storage import resolve_pdf_path
    from scripts.new_unread_reading_lane import source_review_complete
    from src.stage1_store import normalize_doi,normalize_title
    base=Path(base)
    with publication_session(base):
        formal=[json.loads(s) for s in (base/'data/system/active_formal_registry.jsonl').read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        formal_identity={r['document_id']:r['sha256'] for r in formal}
    catalog=read(base/'paper/library/CATALOG.json')['documents']
    queued=read(root(base)/'incremental_queue.json')
    known_catalog_shas={d.get('sha256') for d in catalog}
    for digest,entry in queued.items():
        if digest in known_catalog_shas or not entry.get('source_directory') or not entry.get('pdf_path'):continue
        catalog.append({'document_id':entry['paper_id'],'sha256':digest,'canonical_title':entry.get('title',''),
            'doi':entry.get('doi',''),'files':[{'path':entry['pdf_path'],'sha256':digest}],
            'reading_state':'已读','reading_basis':[{'path':str(Path(entry['source_directory'])/'full_source_review.json'),'PDF_SHA_match':True}]})
    state=read(base/'data/tasks/full_library_deep_read/continuous_reader_state.json')
    overrides=read(root(base)/'source_identity_overrides.json')
    scope_records={r['sha256']:r for r in read(base/'outputs/TITANIUM_ONLY_20261026/decisions.json',[])}
    historical_scope=read(base/'data/system/formal_history_reconciliation.json').get('items',{})
    results={}
    for r in state.get('results',[]):
        if r.get('status')=='FULL_SOURCE_REVIEWED':results.setdefault(r.get('source_sha256'),[]).append(r)
    fids=set(formal_identity);fsha=set(formal_identity.values())
    ftitles={normalize_title(r['title']) for r in formal}
    fdoi={normalize_doi(r.get('doi') or '') for r in formal}-{''}
    rows=[];members=[];dedup={};seen_sha=set()
    alloy=re.compile(r'titanium[-\s]+(?:base[d-]?[-\s]+)?alloy|titanium\s+and\s+its\s+alloys|titanium[-\s]+aluminide|\bti\s*-?\s*\d+(?:\.\d+)?\s*(?:al|nb|mo|zr|mn|v|sn|cr|fe|hf|ta)|\bti-?(?:64|6242|6246|5553|55511|17|21s)\b|\bti\s*-?\s*(?:al|nb|mo|zr|mn)|\btial\b|nickel[-\s]*titanium|nickeltitanium|\bniti\b|\btini\b|钛合金|チタン合金|титанов\w*\s+сплав|\btc\s*\d|\btb\s*\d|\bta\s*\d',re.I)
    for i,d in enumerate(catalog):
        digest=d.get('sha256');pid=d['document_id']
        if digest in seen_sha:continue
        seen_sha.add(digest)
        log={'paper_id':pid,'sha256':digest,'title':d.get('canonical_title'),'category':None}
        correction=historical_scope.get(pid,{})
        if correction.get('sha256')==digest and correction.get('related') is False:
            log.update(category='D',reason='HISTORICAL_SCOPE_REVIEW_EXCLUDED');rows.append(log);continue
        if digest in fsha or pid in fids and normalize_title(d.get('canonical_title') or '') in ftitles:
            log.update(category='A',reason='EXISTING_FORMAL_REUSED');rows.append(log);continue
        if pid in fids:
            log.update(category='C',reason='FORMAL_ID_COLLISION_REQUIRES_VERSION_IDENTITY_CHECK');rows.append(log);continue
        paths=[resolve_pdf_path(f['path'],base) for f in d.get('files',[]) if f.get('sha256')==digest]
        paths=[p for p in paths if p.is_file() and p.resolve().is_relative_to((base/'paper').resolve()) and not any('回收' in x for x in p.parts)]
        proof_paths=[resolve_pdf_path(b.get('path') or '',base).parent for b in d.get('reading_basis',[]) if b.get('PDF_SHA_match')]
        proof_paths += [Path(r['artifact_directory']) for r in results.get(digest,[]) if r.get('artifact_directory')]
        if d.get('review_proof'):proof_paths.append(resolve_pdf_path(d['review_proof'],base).parent)
        if not proof_paths and d.get('reading_state')!='已读':continue
        try:
            if not paths:raise ValueError('PDF_MISSING_OR_RECYCLED')
            pdf=paths[0]
            if sha(pdf)!=digest:raise ValueError('PDF_SHA_MISMATCH')
            with fitz.open(pdf) as doc:
                pages=len(doc)
                front='\n'.join(doc[n].get_text() for n in range(min(3,pages)))
                directory=next((p for p in dict.fromkeys(proof_paths) if source_review_complete(p,digest,pages)),None)
                if directory is None:raise ValueError('FULL_SOURCE_REVIEW_OR_CARD_NOT_COMPLETE_FOR_CURRENT_SHA')
                bundle=read(directory/'source_bundle.json')
                if bundle.get('source_sha256')!=digest:raise ValueError('SOURCE_BUNDLE_SHA_UNBOUND')
                page_rows=bundle.get('pages',[])
                if [p.get('pdf_page') for p in page_rows]!=list(range(1,pages+1)):raise ValueError('PAGE_LOCATORS_INCOMPLETE')
                if not front.strip():front='\n'.join(p.get('text','') for p in page_rows[:3])
                title=str(d.get('canonical_title') or '').strip()
                topic=state.get('topic_relevance',{}).get(digest,{})
                override=overrides.get(digest)
                if override:
                    if (override['pdf_sha256']!=digest or sha(directory/'source_bundle.json')!=override['source_cache_sha256']
                            or norm(title_text(override['source_quote'])) not in norm(title_text('\n'.join(p.get('text','') for p in page_rows[:3])))):
                        raise ValueError('SOURCE_IDENTITY_OVERRIDE_BINDING_INVALID')
                    if override.get('visual_title_verified') and sha(override['visual_page_image'])!=override['visual_page_sha256']:
                        raise ValueError('VISUAL_TITLE_PROOF_CHANGED')
                    if override.get('exclude_reason'):
                        log.update(category='D',reason=override['exclude_reason']);rows.append(log);continue
                    title=override['title']
                md=read(directory/'metadata_verification.json')
                if md.get('pdf_sha256',md.get('sha256',digest))==digest and md.get('title') and not md.get('critical_conflicts'):
                    title=md['title']
                card=(directory/'paper-card.md').read_text(encoding='utf-8-sig')
                candidates=[title,bundle.get('metadata',{}).get('title','')]
                candidates+=re.findall(r'(?:标题为|标题[：:]|Title[：:])\s*["“]([^"”\n]+)',card[:4500],re.I)
                candidates+=re.findall(r'(?:标题|题目|Title)[：:]\s*([^;；\n]+)',card[:4500],re.I)
                candidates.append(topic.get('title',''))
                cache_front='\n'.join(p.get('text','') for p in page_rows[:3])
                def coverage_of(value):
                    if norm(title_text(value)) and norm(title_text(value)) in norm(title_text(front+'\n'+cache_front)):return 1.0
                    words={w for w in re.findall(r'\w+',title_text(value)) if len(w)>2}
                    return sum(w in title_text(front+'\n'+cache_front) for w in words)/max(1,len(words))
                if (not title or coverage_of(title)<.85) and not (override and override.get('visual_title_verified')):
                    title=next((x.strip() for x in candidates[1:] if len(x.strip())>15 and coverage_of(x)>=.85),'')
                title=html.unescape(title)
                coverage=coverage_of(title)
                identity_proof=read(directory/'reading_identity_verification.json')
                # Historical OCR has known glyph substitutions. Reuse the
                # existing SHA-bound front-title audit + verified title field;
                # no threshold is reduced and no source title is invented.
                audited_title=(identity_proof.get('pdf_sha256')==digest and not identity_proof.get('hard_conflicts')
                    and float(identity_proof.get('pdf_front_title_word_coverage') or 0)>=.85
                    and md.get('document_id') in {pid,*d.get('identity_aliases',[])}
                    and 'title' in (md.get('verified_fields') or []) and not md.get('critical_conflicts'))
                audited_title=audited_title or bool(override and override.get('visual_title_verified'))
                if not title and audited_title:title=html.unescape(md['title'])
                if not title or coverage<.85 and not audited_title or d.get('identity_conflict'):raise ValueError('TITLE_OR_IDENTITY_REQUIRES_RECONCILIATION')
                abstract='\n'.join(p.get('text','') for p in page_rows[:2])
                material_review=scope_records.get(digest,{})
                anchor=material_review.get('source_anchor') or {};quote=anchor.get('source_quote') or ''
                main_text=re.split(r'(?im)^\s*(?:\d+[. ]*)?references\s*$', '\n'.join(p.get('text','') for p in page_rows))[0]
                lens_match=re.search(r'(?im)^>?\s*(?:Primary analytical lens|主要分析视角)\s*[:：](.*)$',card[:2500].replace('**',''))
                primary_lens=lens_match.group(1) if lens_match else ''
                scientific=read(directory/'full_source_scientific_record.json')
                method_material=[]
                for fact in scientific.get('page_grounded_facts',[]):
                    role=str(fact.get('role') or '').casefold();q=str(fact.get('source_quote') or '')
                    number=int(fact.get('pdf_page') or 0)
                    if (role in {'method','methods','material','material specification','specimen'} and 1<=number<=pages
                        and len(q)>=15 and norm(q) in norm(page_rows[number-1].get('text','')) and alloy.search(title_text(q))):
                        method_material.append({'pdf_page':number,'source_quote':q})
                primary_proven=bool(alloy.search(title_text(primary_lens)) or method_material)
                bound_scope=(material_review.get('strict_alloy_reading_approved') is True and material_review.get('decision')=='TITANIUM'
                    and quote and hashlib.sha256(quote.encode()).hexdigest()==anchor.get('source_text_sha256')
                    and any(norm(quote) in norm(p.get('text','')) for p in page_rows)
                    and bool(alloy.search(title_text(main_text))) and primary_proven)
                generic=norm(title) in {norm(x) for x in ['Kyushu University Institutional Repository','九州大学学術情報リポジトリ','The Japan Society of Mechanical Engineers','Research Article','Untitled','International Journal of Fatigue']}
                if generic:raise ValueError('SOURCE_HEADER_NOT_RELIABLE_PAPER_TITLE')
                pure_title=re.search(r'commercially pure|pure titanium|\bcp\s*(?:ti|titanium)|纯钛',title,re.I)
                if pure_title and not alloy.search(title_text(title)):
                    log.update(category='D',reason='PURE_TITANIUM_NOT_ALLOY_STUDY');rows.append(log);continue
                if re.search(r'nickel.rich',title,re.I) and material_review.get('strict_alloy_reading_approved') is False:
                    raise ValueError('NICKEL_RICH_PRIMARY_MATERIAL_SCOPE_UNCONFIRMED')
                if (not alloy.search(title_text(title)) and not bound_scope and not
                    (topic.get('category')=='A' and topic.get('pdf_sha256')==digest and primary_proven and alloy.search(title_text(abstract)))):
                    log.update(category='D',reason='TITANIUM_ALLOY_PRIMARY_TOPIC_NOT_PROVEN');rows.append(log);continue
                # A steel/aluminium study merely citing titanium in references
                # is not accepted: alloy proof must be in title/front matter.
                doi=normalize_doi(d.get('doi') or '')
                bib=read(directory/'bibliographic_verification.json')
                doi_verified=bool(doi) and (doi.casefold() in page_rows[0].get('text','').casefold() or
                    bib.get('status')=='VERIFIED_BIBLIOGRAPHY_ONLY' and bib.get('pdf_sha256')==digest and not bib.get('critical_conflicts') and normalize_doi(bib.get('doi') or '')==doi)
                if not doi_verified:doi=''
                if md.get('study_type') in {'PRESENTATION','PRESENTATION_NOT_ORIGINAL_MAIN_PAPER'}:
                    log.update(category='D',reason='EXPLICIT_PRESENTATION_NOT_RESEARCH_PAPER');rows.append(log);continue
                title_key=normalize_title(title)
                if title_key in ftitles or any(norm(title_text(title))==norm(title_text(r['title'])) for r in formal) or doi and doi in fdoi:
                    log.update(category='A',reason='FORMAL_IDENTITY_ALTERNATE_VERSION_NOT_DUPLICATED');rows.append(log);continue
                # The PDF-bound front title is primary. A questionable external
                # DOI is omitted, never used to invent an identity or merge.
                identity='TITLE:'+norm(title_text(title))
                canonical=dedup.setdefault(identity,pid)
                text_hash=hashlib.sha256(norm('\n'.join(p.get('text','') for p in page_rows)).encode()).hexdigest()
                if any(m['text_fingerprint']==text_hash for m in members):
                    log.update(category='DUPLICATE',reason='EXACT_NORMALIZED_FULLTEXT_DUPLICATE');rows.append(log);continue
                source_files={str((directory/name).resolve()):sha(directory/name) for name in
                    ['full_source_review.json','paper-card.md','source_bundle.json','deep_read_report.json']}
                for name in ['reading_identity_verification.json','metadata_verification.json','bibliographic_verification.json','full_source_scientific_record.json','paper-card-audit.json','audit-report.json']:
                    if (directory/name).is_file():source_files[str((directory/name).resolve())]=sha(directory/name)
                if override:source_files[str((root(base)/'source_identity_overrides.json').resolve())]=sha(root(base)/'source_identity_overrides.json')
                if override and override.get('visual_title_verified'):source_files[override['visual_page_image']]=override['visual_page_sha256']
                member={'paper_id':canonical,'identity_aliases':list(dict.fromkeys([pid,*d.get('identity_aliases',[])])),
                    'title':title,'doi':doi,'unverified_doi':d.get('doi') if not doi_verified else '',
                    'version_id':digest,'file_hash_sha256':digest,'source_pdf_path':str(pdf.resolve()),
                    'page_count':pages,'source_directory':str(directory),'source_bindings':source_files,
                    'title_front_coverage':coverage,'text_fingerprint':text_hash,'source_status':'READ_COMPLETED / NOT_FORMAL',
                    'title_verification_method':'VISUAL_PDF_FRONT_SHA_BOUND' if override and override.get('visual_title_verified') else 'PDF_FRONT_AND_EXISTING_REVIEW_IDENTITY',
                    'material_scope_proof':dict(anchor,policy=material_review.get('policy'),pdf_sha256=digest,primary_lens=primary_lens,method_material_quotes=method_material[:3]) if bound_scope else {'basis':'PDF_FRONT_PRIMARY_ALLOY_STUDY'},
                    'reading_status':'READ_COMPLETED','formal_status':'NOT_FORMAL','l2_status':'UNVERIFIED','l3_eligible':False}
                members.append(member);log.update(category='B',reason='SHA_BOUND_COMPLETE_REVIEW_AND_PDF_FRONT_IDENTITY',canonical_id=canonical,version_id=digest)
        except Exception as exc:log.update(category='C',reason=str(exc),error_type=type(exc).__name__)
        rows.append(log)
        if (i+1)%100==0:print('READ_COMPLETED_AUDIT',i+1,len(members),flush=True)
    audit={'schema_version':POLICY,'scope_policy':SCOPE_POLICY,'formal_identity':formal_identity,'formal_count':len(formal),
        'catalog_records':len(catalog),'categories':dict(Counter(r['category'] for r in rows)),
        'extended_independent_papers':len({m['paper_id'] for m in members}),'extended_content_versions':len(members),
        'members':members,'classification':rows}
    return reconcile_identities(base,audit)

def reconcile_identities(base,audit):
    """Bind printed identifiers and join publication/version aliases. No model."""
    from src.stage1_store import normalize_doi
    formal=[json.loads(s) for s in (Path(base)/'data/system/active_formal_registry.jsonl').read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    fdoi={normalize_doi(r.get('doi') or '') for r in formal}-{''}
    classified={r['sha256']:r for r in audit['classification']}
    members=[]
    for m in audit['members']:
        page=read(Path(m['source_directory'])/'source_bundle.json')['pages'][0]['text']
        printed={normalize_doi(x.rstrip('.,;)')) for x in re.findall(r'(?:doi\s*[:：]?\s*(?:https?://(?:dx\.)?doi\.org/)?|https?://(?:dx\.)?doi\.org/)(10\.\d{4,9}/[^\s<>]+)',page,re.I)}
        if not m.get('doi') and len(printed)==1:
            m['doi']=next(iter(printed));m['doi_basis']='UNIQUE_IDENTIFIER_PRINTED_ON_PDF_FRONT'
        m['version_relation']=('PREPRINT' if re.search(r'\bpreprint\b|Posted Date',page,re.I) else
            'ACCEPTED_MANUSCRIPT' if re.search(r'accepted manuscript|author.?s version|Revised Manuscript',page,re.I) else 'PDF_CONTENT_VERSION_UNSPECIFIED')
        if m['doi'] in fdoi:
            classified[m['version_id']].update(category='A',reason='PRINTED_DOI_FORMAL_IDENTITY_VERSION_REUSED')
            continue
        members.append(m)
    parents=list(range(len(members)));keys={}
    def find(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    for i,m in enumerate(members):
        for key in ['title:'+norm(title_text(m['title'])),*(['doi:'+m['doi']] if m.get('doi') else [])]:
            if key in keys:parents[find(i)]=find(keys[key])
            else:keys[key]=i
    groups={}
    for i,m in enumerate(members):groups.setdefault(find(i),[]).append(m)
    previous=read(pointer(base));old_members=read(Path(previous['release'])/'inventory.json').get('members',[]) if previous.get('enabled') else []
    old_ids={m['version_id']:m['paper_id'] for m in old_members}
    for group in groups.values():
        canonical=next((old_ids[m['version_id']] for m in group if m['version_id'] in old_ids),group[0]['paper_id'])
        aliases=list(dict.fromkeys(a for m in group for a in [m['paper_id'],*m['identity_aliases']]))
        for m in group:
            m['paper_id']=canonical;m['identity_aliases']=aliases
            classified[m['version_id']]['canonical_id']=canonical
    audit.update(members=members,categories=dict(Counter(r['category'] for r in audit['classification'])),
        extended_independent_papers=len(groups),extended_content_versions=len(members))
    return audit

def chunks(member):
    bundle=read(Path(member['source_directory'])/'source_bundle.json')
    for page in bundle['pages']:
        text=page.get('text','')
        # Complete page text, including tables/captions when extracted. No card
        # summary substitution. Offsets refer to retained SHA-bound page cache.
        for start in range(0,len(text),1400):
            body=text[start:start+1400]
            if not body.strip():continue
            number=page['pdf_page']
            yield {**{k:member[k] for k in ['paper_id','title','doi','file_hash_sha256','source_pdf_path','source_status','formal_status','reading_status','version_id']},
                'doc_id':f"RC_{member['file_hash_sha256'][:20]}_{number:05d}_{start:06d}",
                'index_type':'page','page_number':number,'section':'SOURCE_PAGE','text':body,'original_text':body,
                'source_location':{'pdf_page':number,'character_start':start,'character_end':start+len(body),
                    'cache_sha256':member['source_bindings'][str((Path(member['source_directory'])/'source_bundle.json').resolve())]},
                'experimental_conditions':{},'directness':'MENTION_ONLY','confidence':0,
                'scientific_fact_usable':False,'l2_status':'UNVERIFIED','l3_eligible':False,
                'document_acceptance_policy':POLICY}

def build(base,audit):
    import joblib,numpy as np
    from src import unified_rag as r
    base=Path(base)
    audit=reconcile_identities(base,audit)
    signature=hashlib.sha256(json.dumps({'members':audit['members'],'formal':audit['formal_identity'],'policy':POLICY},sort_keys=True).encode()).hexdigest()[:20]
    release=root(base)/'releases'/signature
    if release.exists():
        if read(release/'validation.json').get('passed'):return release
        release=release.with_name(signature+'-'+uuid.uuid4().hex[:8])
    release.mkdir(parents=True)
    atomic_write_json(release/'inventory.json',audit)
    documents=[c for m in audit['members'] for c in chunks(m)]
    paths=r.rag_paths(release);paths['bm25_dir'].mkdir(parents=True);paths['vector_dir'].mkdir()
    for key in r.INDEX_FILES:r._atomic_jsonl(paths[key],documents if key=='page' else [])
    r._build_document_lookup(documents,paths['document_lookup'])
    print('BUILD_READ_COMPLETED_BM25',len(documents),flush=True)
    r._build_bm25(documents,paths['bm25'])
    # Freeze the existing fit; adding this partition cannot alter Formal ranks.
    model_path=base/'data/rag/vector/model.joblib'
    with publication_session(base):
        model_sha=sha(model_path);shutil.copy2(model_path,paths['vector_model'])
        if sha(paths['vector_model'])!=model_sha:raise RuntimeError('FORMAL_MODEL_COPY_VERSION_CHANGED')
    model=joblib.load(paths['vector_model'])
    matrix=np.lib.format.open_memmap(paths['vector_embeddings'],mode='w+',dtype=np.float32,
        shape=(len(documents),model['svd'].n_components if model['svd'] is not None else len(model['vectorizer'].vocabulary_)))
    for start in range(0,len(documents),512):
        sparse=model['vectorizer'].transform([r._vector_index_text(d) for d in documents[start:start+512]])
        dense=model['svd'].transform(sparse) if model['svd'] is not None else sparse.toarray()
        matrix[start:start+len(dense)]=np.asarray(model['normalizer'].transform(dense),dtype=np.float32)
    matrix.flush();del matrix,model
    r._atomic_json(paths['vector_ids'],[d['doc_id'] for d in documents])
    manifest={'schema_version':r.RAG_SCHEMA_VERSION,'vector_text_version':r.VECTOR_TEXT_VERSION,
        'paper_ids':sorted({m['paper_id'] for m in audit['members']}),'built_at':r._now(),
        'document_counts':{'page':len(documents)},'source_of_truth':str(paths['manifest']),
        'legacy_direct_access_allowed':False,'read_completed_partition':True,'base_model_sha256':model_sha}
    r._atomic_json(paths['manifest'],manifest)
    r._atomic_jsonl(release/'data/paper_manifest.jsonl',[dict(m,identity_aliases=m['identity_aliases']) for m in audit['members']])
    validation=validate(base,release,audit,documents)
    atomic_write_json(release/'validation.json',validation)
    return release

def validate(base,release,audit,documents=None):
    import fitz,numpy as np
    from src import unified_rag as r
    documents=documents or [c for m in audit['members'] for c in chunks(m)]
    expected={d['doc_id']:d for d in documents};assert len(expected)==len(documents)
    with sqlite3.connect(r.rag_paths(release)['document_lookup']) as db:
        stored={d['doc_id']:d for (payload,) in db.execute('SELECT payload FROM documents') for d in [json.loads(payload)]}
    assert expected==stored,'LOOKUP_SOURCE_CONTENT_DIFFERS'
    assert len(np.load(r.rag_paths(release)['vector_embeddings'],mmap_mode='r'))==len(documents)
    assert read(r.rag_paths(release)['vector_ids'],[])==list(expected)
    bm=read(r.rag_paths(release)['bm25'])
    assert bm['document_ids']==list(expected),'BM25_MEMBERSHIP_DIFFERS'
    checks=[]
    for m in audit['members']:
        assert sha(m['source_pdf_path'])==m['file_hash_sha256']
        assert all(sha(p)==h for p,h in m['source_bindings'].items())
        with fitz.open(m['source_pdf_path']) as pdf:assert len(pdf)==m['page_count']
        local=[d for d in documents if d['version_id']==m['version_id']]
        cache=read(Path(m['source_directory'])/'source_bundle.json')
        assert {d['page_number'] for d in local}=={p['pdf_page'] for p in cache['pages'] if p.get('text','').strip()}
        for d in local:
            loc=d['source_location'];original=cache['pages'][d['page_number']-1]['text']
            assert original[loc['character_start']:loc['character_end']]==d['original_text']
        checks.append({'paper_id':m['paper_id'],'version_id':m['version_id'],'pdf_sha_valid':True,'all_cached_text_and_locators_valid':True,'chunks':len(local)})
    index_files={str(p.relative_to(release)):sha(p) for p in r.rag_paths(release)['root'].rglob('*') if p.is_file()}
    return {'passed':True,'content_versions':len(checks),'chunks':len(documents),'checks':checks,'index_files_sha256':index_files}

def activate(base,release):
    from src.dataset_versioning import formal_membership_snapshot
    from filelock import FileLock
    base=Path(base);release=Path(release).resolve()
    assert release.is_relative_to((root(base)/'releases').resolve())
    validation=read(release/'validation.json');assert validation.get('passed')
    with FileLock(str(root(base)/'update.lock'),timeout=0),publication_session(base,write=True,timeout=-1):
        marker=Path(base)/'.publication_state.json'
        state=read(marker) if marker.is_file() else {}
        if state.get('status') in {'BUILDING','RECOVERY_REQUIRED'}:
            raise RuntimeError('PUBLICATION_RECOVERY_REQUIRED')
        before=read(pointer(base));audit=read(release/'inventory.json')
        members=formal_membership_snapshot(base)
        if {r['document_id']:r['sha256'] for r in members['rows']}!=audit['formal_identity']:raise RuntimeError('FORMAL_CHANGED_REBUILD_OR_REVALIDATE')
        protected={str(p):sha(p) for p in [base/'data/rag/manifest.json',base/'data/system/active_formal_registry.jsonl']}
        atomic_write_json(root(base)/'activation_history'/f'{uuid.uuid4().hex}.json',{'previous':before,'release':str(release),'formal_guard':protected})
        atomic_write_json(pointer(base),{'enabled':True,'policy':POLICY,'release':str(release),
            'manifest_sha256':sha(release/'data/rag/manifest.json'),'inventory_sha256':sha(release/'inventory.json'),
            'validation_sha256':sha(release/'validation.json'),'previous':before.get('release')})
        assert all(sha(p)==h for p,h in protected.items())

def active_release(base):
    pin=pinned_pair(base)
    if pin is not None:return pin.extension
    if (Path(base)/SERVING_POINTER).is_file():return read_pair(base).extension
    config=read(pointer(base))
    if not config.get('enabled'):return None
    release=Path(config['release']).resolve()
    if not release.is_relative_to((root(base)/'releases').resolve()):raise RuntimeError('READ_COMPLETED_RELEASE_OUTSIDE_ROOT')
    for field,path in [('manifest_sha256',release/'data/rag/manifest.json'),('inventory_sha256',release/'inventory.json'),('validation_sha256',release/'validation.json')]:
        if sha(path)!=config[field]:raise RuntimeError('READ_COMPLETED_RELEASE_VERSION_MISMATCH')
    for rel,digest in read(release/'validation.json')['index_files_sha256'].items():
        path=release/rel;stat=path.stat()
        if _cached_sha(str(path),stat.st_mtime_ns,stat.st_size)!=digest:raise RuntimeError('READ_COMPLETED_INDEX_INTEGRITY_FAILED')
    return release

@lru_cache(maxsize=128)
def _cached_sha(path,mtime,size):return sha(path)

def rollback(base,config=None):
    from filelock import FileLock
    with FileLock(str(root(base)/'update.lock'),timeout=0),publication_session(base,write=True,timeout=-1):
        atomic_write_json(pointer(base),config or {'enabled':False,'policy':POLICY,'reason':'FORMAL_ONLY_ROLLBACK'})

def queue_signature(base):
    state=read(Path(base)/'data/tasks/full_library_deep_read/continuous_reader_state.json')
    completed=sorted({r.get('source_sha256') for r in state.get('results',[]) if r.get('status')=='FULL_SOURCE_REVIEWED' and r.get('source_sha256')})
    catalog=read(Path(base)/'paper/library/CATALOG.json')
    stable=[{k:d.get(k) for k in ('document_id','sha256','canonical_title','reading_state','canonical_original','review_proof')} for d in catalog.get('documents',[])]
    queue=read(root(base)/'incremental_queue.json')
    queued=[{k:r.get(k) for k in ('paper_id','sha256','source_directory','pdf_path','title','doi')} for r in queue.values()]
    proof_dirs={Path(r['source_directory']) for r in queue.values() if r.get('source_directory')}
    for d in catalog.get('documents',[]):
        if d.get('review_proof'):proof_dirs.add(Path(base)/d['review_proof'])
        for proof in d.get('reading_basis',[]):
            if proof.get('PDF_SHA_match') and proof.get('path'):proof_dirs.add(Path(base)/proof['path'])
    for result in state.get('results',[]):
        if result.get('status')=='FULL_SOURCE_REVIEWED' and result.get('artifact_directory'):
            proof_dirs.add(Path(result['artifact_directory']))
    stats=[]
    from src.pdf_storage import resolve_pdf_path
    physical={resolve_pdf_path(f['path'],Path(base)) for d in catalog.get('documents',[]) for f in d.get('files',[]) if f.get('path')}
    physical.update(resolve_pdf_path(q['pdf_path'],Path(base)) for q in queue.values() if q.get('pdf_path'))
    for path in physical:
        if path.is_file():
            st=path.stat();stats.append((str(path),st.st_mtime_ns,st.st_size))
        else:stats.append((str(path),0,0))
    for path in proof_dirs:
        directory=path.parent if path.suffix=='.json' else path
        for name in ['full_source_review.json','paper-card.md','source_bundle.json','reading_identity_verification.json','metadata_verification.json',
                     'bibliographic_verification.json','deep_read_report.json','full_source_scientific_record.json','paper-card-audit.json','audit-report.json']:
            p=directory/name
            if p.is_file():
                st=p.stat();stats.append((str(p),st.st_mtime_ns,st.st_size))
    override=root(base)/'source_identity_overrides.json'
    return hashlib.sha256(json.dumps({'completed':completed,'catalog':stable,'queued':queued,'proof_stats':sorted(stats),
        'overrides':sha(override) if override.is_file() else '',
        'subject_decisions':sha(Path(base)/'outputs/TITANIUM_ONLY_20261026/decisions.json') if (Path(base)/'outputs/TITANIUM_ONLY_20261026/decisions.json').is_file() else '',
        'code':sha(Path(__file__)),'scope_policy':SCOPE_POLICY,'formal':sha(Path(base)/'data/system/active_formal_registry.jsonl')},sort_keys=True).encode()).hexdigest()

def incremental_cycle(base):
    from filelock import FileLock
    base=Path(base);root(base).mkdir(parents=True,exist_ok=True)
    if pointer(base).is_file() and not read(pointer(base)).get('enabled'):
        return {'status':'DISABLED_FORMAL_ONLY','reason':'ACTIVATION_REQUIRED_AFTER_ROLLBACK'}
    with FileLock(str(root(base)/'build.lock'),timeout=0):
        for failure in (root(base)/'enqueue_failures').glob('*.json'):
            entry=read(failure)
            if entry.get('status')!='PENDING_SOURCE_VALIDATION':continue
            enqueue_completed(base,entry['paper_id'],entry['sha256'],**{k:entry[k] for k in ('source_directory','pdf_path','title','doi') if k in entry})
            atomic_write_json(failure,dict(entry,status='RECOVERED_TO_QUEUE'))
        signature=queue_signature(base);checkpoint=read(root(base)/'incremental_checkpoint.json')
        if checkpoint.get('input_signature')==signature:return {'status':'WAITING_FOR_CHANGED_COMPLETED_SOURCES','release':checkpoint.get('release')}
        try:
            audit=inventory(base);release=build(base,audit);activate(base,release)
            queue_path=root(base)/'incremental_queue.json'
            with FileLock(str(queue_path)+'.lock',timeout=5):
                queue=read(queue_path);classifications={r['sha256']:r for r in audit['classification']}
                for digest,entry in queue.items():
                    row=classifications.get(digest)
                    if row:
                        entry.update(status='INDEXED' if row.get('category')=='B' else 'FORMAL_REUSED' if row.get('category')=='A' else 'BLOCKED',reason=row.get('reason'))
                atomic_write_json(queue_path,queue)
            status={'status':'COMPLETED','input_signature':signature,'release':str(release),
                'papers':audit['extended_independent_papers'],'content_versions':audit['extended_content_versions']}
        except Exception as exc:
            status={'status':'BLOCKED_NO_READING_RETRY','input_signature':signature,'error':type(exc).__name__+':'+str(exc)}
        atomic_write_json(root(base)/'incremental_checkpoint.json',status)
        return status

@pinned_read
def search(question,*,base_dir,top_k=10,mode='hybrid',release=None):
    from src import unified_rag as r
    if release is None:release=active_release(base_dir)
    else:
        release=Path(release).resolve()
        if not release.is_relative_to((root(base_dir)/'releases').resolve()) or not read(release/'validation.json').get('passed'):
            raise RuntimeError('UNVALIDATED_STAGED_SOURCE_PARTITION')
    if release is None:return {'results':[],'status':'DISABLED','errors':[]}
    audit=read(release/'inventory.json');query=str(question).strip()
    from src.stage1_store import normalize_doi,normalize_title
    matches={m['paper_id'] for m in audit['members'] if query in [m['paper_id'],*m['identity_aliases']] or
             normalize_title(query)==normalize_title(m['title']) or m['doi'] and normalize_doi(query)==m['doi']}
    lexical=r._bm25_scores(query,release) if mode!='vector' else {}
    vector=r._vector_scores(query,release) if mode!='bm25' else {}
    scores={}
    for lane in [lexical,vector]:
        for rank,(key,value) in enumerate(sorted(lane.items(),key=lambda t:t[1],reverse=True),1):
            if value>0:scores[key]=scores.get(key,0)+1/(60+rank)
    keys=[key for key,_ in sorted(scores.items(),key=lambda t:t[1],reverse=True)[:max(100,top_k*10)]]
    if matches:
        with sqlite3.connect(r.rag_paths(release)['document_lookup']) as db:
            for pid in matches:keys.extend(row[0] for row in db.execute("SELECT doc_id FROM documents WHERE json_extract(payload,'$.paper_id')=? LIMIT 20",(pid,)))
    docs=r._load_documents_by_ids(release,keys)
    from src.dataset_versioning import formal_membership_snapshot
    with publication_session(Path(base_dir)):
        formal=formal_membership_snapshot(Path(base_dir))['rows']
    fids={d['document_id'] for d in formal};fsha={d['sha256'] for d in formal}
    ftitles={normalize_title(d['title']) for d in formal};fdoi={normalize_doi(d.get('doi') or '') for d in formal}-{''}
    docs=[d for d in docs if d['paper_id'] not in fids and d['file_hash_sha256'] not in fsha and normalize_title(d['title']) not in ftitles and (not d['doi'] or d['doi'] not in fdoi)]
    docs.sort(key=lambda d:(d['paper_id'] in matches,scores.get(d['doc_id'],0)),reverse=True)
    output=[];versions={};checked={}
    for d in docs:
        pdf=Path(d['source_pdf_path']);sig=d['file_hash_sha256']
        if sig not in checked:checked[sig]=pdf.is_file() and sha(pdf)==sig
        if not checked[sig]:continue
        if d['paper_id'] in versions and versions[d['paper_id']]!=sig:continue
        versions[d['paper_id']]=sig
        output.append(dict(d,document_retrieval_score=scores.get(d['doc_id'],0),identity_match=d['paper_id'] in matches))
        if len(output)>=top_k:break
    return {'results':output,'status':'READ_COMPLETED_SOURCES','errors':[],
        'bm25_executed':mode!='vector','vector_executed':mode!='bm25','identity_paper_ids':sorted(matches),
        'extended_paper_count':audit['extended_independent_papers'],'content_versions':audit['extended_content_versions']}

def enqueue_completed(base,paper_id,source_sha,**source):
    # Separate queue/checkpoint; failures here never invalidate a paid review.
    from filelock import FileLock
    base=Path(base);path=root(base)/'incremental_queue.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(path)+'.lock',timeout=5):
        queue=read(path);prior=queue.get(source_sha,{})
        if prior.get('status') in {'INDEXED','FORMAL_REUSED','BLOCKED'} and all(prior.get(k)==v for k,v in source.items()):
            return {'status':'EXISTING_CHECKPOINT_REUSED'}
        queue[source_sha]={**prior,'paper_id':paper_id,'sha256':source_sha,'status':'PENDING_SOURCE_VALIDATION',**source}
        atomic_write_json(path,queue)
    return ensure_worker(base)

def ensure_worker(base):
    """Local application worker, not a second reader or a model scheduler."""
    import subprocess,sys,time
    from filelock import FileLock,Timeout
    base=Path(base);script=base/'scripts/run_read_completed_rag_worker.py'
    if not read(pointer(base)).get('enabled') or not script.is_file():return {'status':'QUEUED'}
    with FileLock(str(root(base)/'worker_start.lock'),timeout=5):
        try:
            with FileLock(str(root(base)/'worker.lock'),timeout=0):pass
        except Timeout:return {'status':'WORKER_RUNNING'}
        prior=read(root(base)/'worker_start.json')
        if time.time()-float(prior.get('at',0))<15:return {'status':'WORKER_STARTING','pid':prior.get('pid')}
        with (root(base)/'worker.log').open('a',encoding='utf-8') as log:
            process=subprocess.Popen([sys.executable,'-X','utf8',str(script),'--continuous'],cwd=base,
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        started={'status':'WORKER_STARTING','pid':process.pid,'at':time.time()}
        atomic_write_json(root(base)/'worker_start.json',started)
        return started
