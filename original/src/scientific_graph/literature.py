"""Derived literature view over Registry/catalog/read-RAG. No certification writes.
Uses existing GraphIndex JSONL schema and canvas; raw spans remain unverified.
"""
import json,re,hashlib,uuid
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
from src import read_completed_rag as io
from src.local_state_io import atomic_write_json,atomic_write_jsonl,publication_session,publication_state
from src.serving_generation import POINTER as SERVING_POINTER,pinned_pair,pinned_read,read_pair
from src.pdf_storage import resolve_pdf_path
from .ontology import mentions
from .retrieval import GraphIndex
POLICY='literature-source-1'

def _extension_release(b, release=None):
    if release is None:return io.active_release(b)
    resolved=Path(release).resolve(strict=True)
    if not resolved.is_relative_to((io.root(b)/'releases').resolve()):
        raise ValueError('LITERATURE_EXTENSION_OUTSIDE_ROOT')
    if io.read(resolved/'validation.json').get('passed') is not True:
        raise ValueError('LITERATURE_EXTENSION_NOT_VALIDATED')
    return resolved

@pinned_read
def membership_snapshot(b,extension_release=None):
    """One identity/version snapshot over the existing Formal and RAG records."""
    from src.dataset_versioning import formal_membership_snapshot
    b=Path(b)
    with publication_session(b):
        formal=formal_membership_snapshot(b)['rows'];release=_extension_release(b,extension_release)
        ext=io.read(release/'inventory.json');ids={r['document_id'] for r in formal}|{r['paper_id'] for r in ext['members']}
        fingerprints={'formal_registry':io.sha(b/'data/system/active_formal_registry.jsonl'),
            'formal_rag':io.sha(b/'data/rag/manifest.json'),'extension_inventory':io.sha(release/'inventory.json'),
            'pdf_aliases':io.sha(b/'data/system/pdf_path_aliases.json')}
        return {'signature':ident(*sorted(fingerprints.items())),'paper_ids':sorted(ids),
            'formal_ids':sorted(r['document_id'] for r in formal),'extension_ids':sorted({r['paper_id'] for r in ext['members']}),
            'formal_rows':formal,'extension_release':str(release),'fingerprints':fingerprints}
def home(b):return Path(b)/'data/scientific_graph/literature'
def readjl(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf-8-sig').splitlines() if x.strip()] if Path(p).is_file() else []
def iterjl(p):
    with Path(p).open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():yield json.loads(line)
def ident(*xs):return hashlib.sha256('|'.join(map(str,xs)).encode()).hexdigest()[:24]
def active(b):
    pin=pinned_pair(b)
    if pin is not None:return pin.graph
    if (Path(b)/SERVING_POINTER).is_file():return read_pair(b).graph
    c=io.read(home(b)/'active.json');p=Path(c['directory']) if c.get('enabled') else None
    if p:
        if not p.resolve().is_relative_to((home(b)/'releases').resolve()):raise ValueError('LITERATURE_PATH_INVALID')
        if io.sha(p/'graph_manifest.json')!=c['manifest_sha256']:raise ValueError('LITERATURE_VERSION_INVALID')
    return p
@lru_cache(maxsize=2048)
def _sha(path,mtime,size):return io.sha(path)
def pdf_valid(path,digest):
    p=Path(path)
    try:
        if not p.is_file():return False
        s=p.stat();return _sha(str(p),s.st_mtime_ns,s.st_size)==digest
    except OSError:return False
def source_members(b,extension_release=None):
    from scripts.new_unread_reading_lane import source_review_complete
    b=Path(b);cat=io.read(b/'paper/library/CATALOG.json')['documents']
    ext=io.read(_extension_release(b,extension_release)/'inventory.json');formal=readjl(b/'data/system/active_formal_registry.jsonl')
    state=io.read(b/'data/tasks/full_library_deep_read/continuous_reader_state.json')
    results=defaultdict(list);last_results={}
    for r in state.get('results',[]):
        if r.get('source_sha256'):last_results[r['source_sha256']]=r
        if r.get('status')=='FULL_SOURCE_REVIEWED' and r.get('artifact_directory'):results[r.get('source_sha256')].append(Path(r['artifact_directory']))
    # Reuse the SHA-bound subject audit. It is not L1/L2 certification.
    scope={r['paper_id']:r for r in io.read(b/'deliverables/read_completed_rag_20261029/formal_alloy_scope.json',[]) if r['status']=='CONFIRMED_TITANIUM_ALLOY_REVIEW'}
    reconciled=io.read(b/'data/system/formal_history_reconciliation.json').get('items',{})
    f={r['document_id']:r for r in formal};fsha={r['sha256'] for r in formal};aliases={}
    for m in ext['members']:
        for a in m['identity_aliases']:aliases[a]=m['paper_id']
    for r in formal:aliases[r['document_id']]=r['document_id']
    fmsha={r['sha256']:r['document_id'] for r in formal}
    for m in ext['members']:fmsha[m['version_id']]=m['paper_id']
    rows={};members=[];gaps=[]
    for d in cat:
        pid=fmsha.get(d.get('sha256'),aliases.get(d['document_id'],d['document_id']))
        paths=[resolve_pdf_path(x['path'],b) for x in d.get('files',[]) if x.get('sha256')==d.get('sha256')]
        paths=[p for p in paths if p.is_file() and not any('回收' in x for x in p.parts)]
        row=rows.setdefault(pid,{'paper_id':pid,'title':d.get('canonical_title') or pid,'doi':d.get('doi') or '',
            'versions':[],'reading_status':d.get('reading_state','UNKNOWN'),'scope_status':'PENDING_SCOPE',
            'formal':pid in f,'rag_status':'NOT_INDEXED','graph_paper':False,'science_relations':False,'l2_status':'NOT_ASSERTED',
            'deepread':[],'paper_cards':[]})
        correction=reconciled.get(pid,{})
        if correction.get('sha256')==d.get('sha256') and correction.get('related') is False:
            row.update(scope_status='OUT_OF_SCOPE_CONFIRMED',scope_reason=correction['scope_reason'],read_method=correction['read_method'])
            original=Path(correction['original_read_directory'])
            status_name='extraction_status.json' if correction['read_method']=='LEGACY_STAGE2_FULL_PAGE_DEEPREAD' else 'deep_read_report.json'
            row['deepread'].append(str(original/status_name))
            if (original/'paper-card.md').is_file():row['paper_cards'].append(str(original/'paper-card.md'))
        if d.get('sha256') not in {v['sha256'] for v in row['versions']}:
            row['versions'].append({'sha256':d.get('sha256'),'path':str(paths[0]) if paths else '',
                'file_available':bool(paths),'identity_conflict':bool(d.get('identity_conflict'))})
    for pid,r in f.items():
        row=rows.setdefault(pid,{'paper_id':pid,'versions':[],'deepread':[],'paper_cards':[]})
        row.update(title=r['title'],doi=r.get('doi',''),formal=True,rag_status='FORMAL',graph_paper=False,science_relations=False)
        row.setdefault('reading_status','UNKNOWN');row.setdefault('scope_status','PENDING_SCOPE');row['l2_status']='NOT_ASSERTED'
        digest=r['sha256'];d=next((x for x in cat if x.get('sha256')==digest),{})
        dirs=[]
        if d.get('review_proof'):dirs.append(resolve_pdf_path(d['review_proof'],b).parent)
        dirs += [resolve_pdf_path(x['path'],b).parent for x in d.get('reading_basis',[]) if x.get('PDF_SHA_match')]
        dirs+=results.get(digest,[])
        from scripts.new_unread_reading_lane import source_review_complete
        directory=next((p for p in dict.fromkeys(dirs) if source_review_complete(p,digest,int(r.get('page_count') or 0))),None)
        subject=scope.get(pid,{})
        correction=reconciled.get(pid,{})
        corrected_scope=correction.get('related') is True and correction.get('sha256')==digest and correction.get('read_complete_verified') is True
        modern_complete=bool(directory);legacy_complete=False
        if corrected_scope:
            original=Path(correction['original_read_directory'])
            status_path=original/('extraction_status.json' if correction['read_method']=='LEGACY_STAGE2_FULL_PAGE_DEEPREAD' else 'deep_read_report.json')
            pages_path=original/('page_records.jsonl' if correction['read_method']=='LEGACY_STAGE2_FULL_PAGE_DEEPREAD' else 'source_bundle.json')
            try:proof_valid=io.sha(status_path)==correction['original_status_sha256'] and io.sha(pages_path)==correction['original_pages_sha256']
            except OSError:proof_valid=False
            if not proof_valid:
                gaps.append({'paper_id':pid,'reason':'HISTORICAL_READ_PROOF_CHANGED'});corrected_scope=False
            else:
                directory=Path(correction['graph_source_directory'])
                legacy_complete=correction['read_method']=='LEGACY_STAGE2_FULL_PAGE_DEEPREAD'
                if not legacy_complete:modern_complete=True
        path=resolve_pdf_path(r['local_file_path'],b)
        available=pdf_valid(path,digest);scope_ok=subject.get('pdf_sha256')==digest or corrected_scope
        ready=bool(directory and scope_ok and available)
        # A registered RAG identity gets a Paper node even when reading, source
        # access or scientific extraction needs attention. These are states.
        members.append({'paper_id':pid,'title':r['title'],'doi':r.get('doi',''),'source_pdf_path':str(path),'file_hash_sha256':digest,'source_directory':str(directory) if directory else '',
            'formal':True,'read_reconciliation':correction if corrected_scope else {},'pdf_available':available,
            'modern_review_complete':modern_complete,'legacy_read_complete':legacy_complete,'scientific_source_ready':ready})
        if not available:gaps.append({'paper_id':pid,'reason':'PDF_MISSING_OR_SHA_CHANGED'})
        if not directory or not scope_ok:gaps.append({'paper_id':pid,'reason':'FORMAL_REVIEW_OR_SCOPE_NOT_CONFIRMED','read_complete':modern_complete})
    for m in ext['members']:
        if m['paper_id'] in f or m['version_id'] in fsha:continue
        available=pdf_valid(resolve_pdf_path(m['source_pdf_path'],b),m['version_id'])
        complete=source_review_complete(Path(m['source_directory']),m['version_id'],m['page_count'])
        members.append(dict(m,formal=False,pdf_available=available,modern_review_complete=complete,legacy_read_complete=False,
            scientific_source_ready=available and complete,source_pdf_path=str(resolve_pdf_path(m['source_pdf_path'],b))))
        if not available:gaps.append({'paper_id':m['paper_id'],'reason':'EXTENDED_PDF_UNAVAILABLE_OR_SHA_CHANGED'})
    for m in members:
        pid=m['paper_id']
        # An upload may be published through the validated extension queue
        # before it is represented in the older acquisition catalog.
        row=rows.setdefault(pid,{'paper_id':pid,'versions':[],'deepread':[],'paper_cards':[],
            'formal':m['formal'],'graph_paper':False,'science_relations':False,'l2_status':'NOT_ASSERTED'})
        row.update(reading_status='READ_COMPLETED' if m['modern_review_complete'] else 'LEGACY_DEEPREAD_COMPLETE' if m['legacy_read_complete'] else row.get('reading_status','UNCONFIRMED'),
            modern_review_complete=m['modern_review_complete'],legacy_read_complete=m['legacy_read_complete'],pdf_available=m['pdf_available'],scientific_source_ready=m['scientific_source_ready'],
            scope_status='TITANIUM_ALLOY_SOURCE_VERIFIED' if m['scientific_source_ready'] else row.get('scope_status','PENDING_SCOPE'),
            rag_status='FORMAL' if m['formal'] else 'READ_COMPLETED / NOT_FORMAL')
        if not any(v['sha256']==m['file_hash_sha256'] for v in row['versions']):
            row['versions'].append({'sha256':m['file_hash_sha256'],'path':m['source_pdf_path'],'file_available':m['pdf_available'],'identity_conflict':False})
        correction=m.get('read_reconciliation') or {}
        row['title']=m['title'];row['doi']=m['doi']
        admission=state.get('admission',{}).get(m['file_hash_sha256'],{});last=last_results.get(m['file_hash_sha256'],{})
        row['reader_checkpoint_status']=admission.get('status',last.get('status','NOT_RECORDED'))
        row['reader_last_result_status']=last.get('status','NOT_RECORDED');row['reader_last_result_reason']=last.get('reason','')
        if m['source_directory']:row['deepread'].append(str(Path(correction['original_read_directory'])/'extraction_status.json') if correction.get('read_method')=='LEGACY_STAGE2_FULL_PAGE_DEEPREAD' else str(Path(m['source_directory'])/'deep_read_report.json'))
        if correction:
            row['historical_read_method']=correction['read_method'];row['semantic_enhancement_applied']=correction.get('semantic_enhancement_applied');row['semantic_failed_batches']=correction.get('semantic_failed_batches');row['scope_status']=correction['topic_status']
            row['read_completeness_basis']='EXISTING_COMPLETED_EXTRACTION_NOT_NEW_FULL_SOURCE_SEMANTIC_REVIEW' if correction['read_method']=='LEGACY_STAGE2_FULL_PAGE_DEEPREAD' else 'EXISTING_FULL_SOURCE_REVIEW'
            row['read_artifact_gaps']=correction['missing_notes']
        if m['source_directory']:
            card_directory=Path(correction['original_read_directory']) if m['legacy_read_complete'] else Path(m['source_directory'])
            cards=[p for name in ['paper-card.md','paper_card.md'] for p in [card_directory/name] if p.is_file()]
            row['paper_cards'].extend(str(p) for p in cards if str(p) not in row['paper_cards'])
            if m['legacy_read_complete'] and cards:
                partial=io.read(card_directory/'audit-report.json').get('summary',{}).get('status')=='pass' and 'Card completeness: Partial' in cards[0].read_text(encoding='utf-8-sig')[:1600]
                row['paper_card_status']='PARTIAL_SOURCE_CARD_AUDITED' if partial else 'EXISTING_LEGACY_CARD_NOT_REAUDITED'
                row['read_artifact_gaps']='旧版全页DeepRead完成；Partial来源卡已补齐，但未完成新版全文语义审读与实验组独立归因。' if partial else correction['missing_notes']
    return rows,members,gaps,ext
def signature(b,extension_release=None):
    b=Path(b);release=_extension_release(b,extension_release)
    paths=[b/'data/system/active_formal_registry.jsonl',b/'paper/library/CATALOG.json',
           release/'inventory.json' if extension_release is not None else io.pointer(b),Path(__file__)]
    paths += [b/'data/system/evidence_review_hold_v4.json',b/'data/tasks/full_library_deep_read/continuous_reader_state.json',b/'data/evidence/condition_evidence_records.jsonl',b/'data/system/formal_history_reconciliation.json',b/'data/system/pdf_path_aliases.json',b/'deliverables/read_completed_rag_20261029/formal_alloy_scope.json']
    ext=io.read(release/'inventory.json')
    dirs={Path(m['source_directory']) for m in ext['members']}
    cat=io.read(b/'paper/library/CATALOG.json')['documents']
    dirs.update(resolve_pdf_path(d['review_proof'],b).parent for d in cat if d.get('review_proof'))
    for d in dirs:
        paths += [d/n for n in ['full_source_scientific_record.json','literature_relations.json','source_bundle.json','full_source_review.json','reading_identity_verification.json']]
    for item in io.read(b/'data/system/formal_history_reconciliation.json').get('items',{}).values():
        if item.get('related'):
            directory=Path(item['original_read_directory']);paths += [directory/name for name in ['extraction_status.json','page_records.jsonl','paper-card.md','paper_card.md','audit-report.json']]+[Path(item['graph_source_directory'])/'source_bundle.json']
    paths += [resolve_pdf_path(r['local_file_path'],b) for r in readjl(b/'data/system/active_formal_registry.jsonl')]
    return ident(*sorted({(str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in paths if p.is_file()}))

def content_signature(b,members):
    """Scientific source inputs, separate from PDF locations and view metadata."""
    b=Path(b);paths={b/'data/evidence/condition_evidence_records.jsonl',b/'data/system/evidence_review_hold_v4.json',b/'data/system/formal_history_reconciliation.json',
        b/'deliverables/read_completed_rag_20261029/formal_alloy_scope.json'}
    for m in members:
        if m['source_directory']:
            directory=Path(m['source_directory'])
            paths.update(directory/n for n in ['source_bundle.json','full_source_scientific_record.json','literature_relations.json','full_source_review.json','deep_read_report.json'])
        correction=m.get('read_reconciliation') or {}
        if correction:paths.add(Path(correction['original_read_directory'])/'extraction_status.json')
    return ident('literature-fact-extraction-1',sorted((m['paper_id'],m['file_hash_sha256']) for m in members),
        sorted((str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in paths if p.is_file()))

def coverage_summary(rows,members,gaps,ext,node_types,edge_types,related_papers,rejected=None):
    production={m['paper_id'] for m in members};graph_ids={pid for pid,row in rows.items() if row['graph_paper']}
    modern={m['paper_id'] for m in members if m['modern_review_complete']};legacy={m['paper_id'] for m in members if m['legacy_read_complete']}
    assert graph_ids==production,'GRAPH_PAPER_MEMBERSHIP_MISMATCH'
    return {'independent_identities':len(rows),'pdf_content_versions':len({v['sha256'] for row in rows.values() for v in row['versions']}),
        'production_papers':len(production),'valid_read_alloy_papers':len(modern),'complete_read_papers':len(modern),
        'legacy_full_page_read_papers':len(legacy),'read_completion_basis':{'modern_full_source_review':len(modern),'legacy_full_page_deepread':len(legacy),'legacy_is_not_new_full_source_semantic_review':True},
        'pdf_available_papers':len({m['paper_id'] for m in members if m['pdf_available']}),
        'formal_members':sum(row['formal'] for row in rows.values()),'extended_rag_papers':len({m['paper_id'] for m in ext['members']}),
        'unified_rag_papers':len(production),'graph_papers':len(graph_ids),'source_relation_papers':len(related_papers),
        'relation_gap_papers':sorted(production-set(related_papers)),
        'reading_status_counts':dict(Counter(rows[pid]['reading_status'] for pid in production)),
        'nodes':sum(node_types.values()),'edges':sum(edge_types.values()),'node_types':dict(node_types),'edge_types':dict(edge_types),
        'rejected':dict(rejected or {}),'gaps':gaps,'rag_deferred_source_records':ext['categories'],
        'prior_100_batch_identity':'NOT_UNIQUELY_IDENTIFIABLE_FROM_NUMBER','new_model_calls':0,'tokens':0,'new_L2':0,'new_L3':0}

def _activate_graph(b,dest,summary,previous):
    """Publish the graph pointer and its summary as one visible generation."""
    b=Path(b);dest=Path(dest);marker=b/'.publication_state.json'
    with publication_session(b,write=True,timeout=-1):
        state=io.read(marker) if marker.is_file() else {}
        if state.get('status') in {'BUILDING','RECOVERY_REQUIRED'}:
            raise RuntimeError('PUBLICATION_RECOVERY_REQUIRED')
        publication_state(b,'BUILDING',kind='LITERATURE_GRAPH',target=str(dest))
        atomic_write_json(home(b)/'active.json',{'enabled':True,'directory':str(dest),
            'manifest_sha256':io.sha(dest/'graph_manifest.json'),'previous':str(previous) if previous else None})
        atomic_write_json(b/'data/system/unified_literature_summary.json',summary)
        publication_state(b,'COMMITTED',kind='LITERATURE_GRAPH',target=str(dest))

def publish_reused_graph(b,base,rows,members,gaps,ext,*,reuse_reason):
    """Reuse validated immutable graph bytes; refresh only the derived view.

    Used for location/status changes. No re-extraction or RAG build is run.
    """
    import os,shutil
    b=Path(b);base=Path(base);node_types=Counter();edge_types=Counter();paper_ids=set();related=set()
    for line in (base/'nodes.jsonl').open(encoding='utf-8-sig'):
        if not line.strip():continue
        node=json.loads(line);node_types[node['entity_type']]+=1
        if node['entity_type']=='Paper':paper_ids.add(node['paper_id'])
    for line in (base/'edges.jsonl').open(encoding='utf-8-sig'):
        if line.strip():edge_types[json.loads(line)['relation_type']]+=1
    for line in (base/'sources.jsonl').open(encoding='utf-8-sig'):
        if line.strip():related.add(json.loads(line)['paper_id'])
    snap=membership_snapshot(b);assert paper_ids==set(snap['paper_ids'])=={m['paper_id'] for m in members}
    for pid,row in rows.items():row.update(graph_paper=pid in paper_ids,science_relations=pid in related)
    gaps=list(gaps)+[{'paper_id':pid,'reason':'NO_SOURCE_ALIGNED_RELATIONS_IN_ACTIVE_GRAPH'} for pid in sorted(paper_ids-related)]
    summary=coverage_summary(rows,members,gaps,ext,node_types,edge_types,related,io.read(base/'graph_manifest.json')['summary'].get('rejected'))
    sig=signature(b);dest=home(b)/'releases'/(sig+'-'+uuid.uuid4().hex[:6]);dest.mkdir(parents=True)
    for name in ['nodes.jsonl','edges.jsonl','claims.jsonl','condition_bundles.jsonl','sources.jsonl']:
        try:os.link(base/name,dest/name)
        except OSError:shutil.copy2(base/name,dest/name)
    atomic_write_jsonl(dest/'unified_rows.jsonl',rows.values())
    atomic_write_json(dest/'graph_quality_report.json',{'quality':{'status':'PASS'},'scope':'SOURCE_BOUND_LITERATURE_NOT_SCIENTIFIC_CERTIFICATION','reuse_reason':reuse_reason})
    atomic_write_json(dest/'graph_manifest.json',{'status':'PROTOTYPE_QUALITY_PASS','graph_version':POLICY+'-'+sig,'input_signature':sig,
        'source_corpus_version':str(io.active_release(b)),'source_snapshot':{k:v for k,v in snap.items() if k!='formal_rows'},'content_signature':content_signature(b,members),
        'reused_graph':str(base),'reuse_reason':reuse_reason,'summary':summary})
    old=active(b);assert membership_snapshot(b)['signature']==snap['signature'],'SOURCE_CHANGED_DURING_METADATA_UPDATE'
    _activate_graph(b,dest,summary,old)
    return {'status':'METADATA_UPDATED','directory':str(dest),**{k:v for k,v in summary.items() if k!='gaps'}}
def _append_members(b,members,rows,nodes,edges,sources,paper_rel,rejections,gaps):
    held={x['paper_id'] for x in io.read(b/'data/system/evidence_review_hold_v4.json').get('entries',[])}
    legacy=defaultdict(list)
    for r in readjl(b/'data/evidence/condition_evidence_records.jsonl'):
        legacy[r.get('canonical_paper_id') or r.get('paper_id')].append(r)
    def node(key,kind,label,**props):nodes.setdefault(key,{'node_id':key,'entity_type':kind,'canonical_name':label,**props});return key
    def edge(left,right,kind,source=None):
        key=ident(left,right,kind,source.get('doc_id') if source else '')
        edges[key]={'source_id':left,'target_id':right,'relation_type':kind,'evidence_id':source.get('doc_id') if source else None,
            'paper_id':source.get('paper_id') if source else None,'source_hash':source.get('file_hash_sha256') if source else None,
            'source_text_hash':source.get('source_text_hash') if source else None,'l2_status':'UNVERIFIED','l3_eligible':False}
    for m in members:
        pid=m['paper_id'];digest=m['file_hash_sha256'];directory=Path(m['source_directory']);paper=node('PAPER:'+pid,'Paper',m['title'],paper_id=pid,doi=m['doi'])
        version=node('VERSION:'+digest,'ContentVersion',digest[:16],paper_id=pid,pdf_sha256=digest,pdf_path=m['source_pdf_path'])
        edge(paper,version,'HAS_VERSION');rows[pid]['graph_paper']=True
        if not m['scientific_source_ready']:continue
        cache=io.read(directory/'source_bundle.json');pages={int(p['pdf_page']):p['text'] for p in cache.get('pages',[])}
        structured_path=directory/'full_source_scientific_record.json'
        if not structured_path.is_file():structured_path=directory/'literature_relations.json'
        structured=io.read(structured_path)
        if structured.get('source_sha256') not in {None,digest}:rejections['STRUCTURED_SHA_MISMATCH']+=1;continue
        facts=structured.get('page_grounded_facts',[])
        if not facts:
            facts=[{'source_quote':r.get('original_text'),'pdf_page':int(r['page_number']),
                'section':r.get('section'),'role':'EXISTING_CONDITION_EVIDENCE_UNVERIFIED','claim':r.get('claim'),
                '_source_file':str(b/'data/evidence/condition_evidence_records.jsonl')} for r in legacy.get(pid,[])
                if str(r.get('page_number') or '').isdigit()]
        if not facts:gaps.append({'paper_id':pid,'reason':'NO_EXISTING_PAGE_GROUNDED_FACTS'})
        for fact in facts:
            quote=str(fact.get('source_quote') or '');page=int(fact.get('pdf_page') or 0)
            if len(quote)<30 or page not in pages or io.norm(quote) not in io.norm(pages[page]):rejections['QUOTE_NOT_BOUND_OR_TOO_SHORT']+=1;continue
            eid='LG_'+ident(pid,digest,page,quote);ev='EVIDENCE:'+eid
            status='UNRESOLVED' if pid in held else 'SOURCE_SPAN_UNVERIFIED'
            if re.search('TABLE_REVIEW_REQUIRED|UNRESOLVED|FIGURE_REVIEW_REQUIRED',json.dumps(fact)):status='UNRESOLVED'
            source={'doc_id':eid,'paper_id':pid,'title':m['title'],'doi':m['doi'],'file_hash_sha256':digest,'source_pdf_path':m['source_pdf_path'],
                'page_number':page,'section':fact.get('section') or 'SOURCE_SPAN','original_text':quote,'text':quote,
                'source_status':'FORMAL' if m['formal'] else 'READ_COMPLETED / NOT_FORMAL','l2_status':status,
                'scientific_fact_usable':False,'l3_eligible':False,'source_text_hash':hashlib.sha256(quote.encode()).hexdigest(),
                'extraction_source':str(structured_path),'extraction_role':fact.get('role'),
                'model_interpretation_unverified':fact.get('claim'),'experimental_conditions':{},'graph_source':True,'warning':status}
            source['source_location']=fact.get('source_location') or {'pdf_page':page}
            source['model_proposed_conditions_unverified']=fact.get('reported_conditions') or []
            source['experiment_binding_status']=fact.get('binding_status') or 'UNRESOLVED_GROUP_ATTRIBUTION'
            sources[eid]=source
            if fact.get('_source_file'):
                source['extraction_source']=fact['_source_file'];source['page_cache_path']=str(directory/'source_bundle.json')
            node(ev,'Evidence',quote[:90],**source);edge(version,ev,'REPORTS',source)
            cid=node('CLAIM:'+eid,'ScientificClaim',quote[:100],paper_id=pid,claim_status='PAPER_SOURCE_REPORT_NOT_INDEPENDENTLY_CERTIFIED')
            edge(ev,cid,'SUPPORTS_SOURCE_REPORT',source);paper_rel.add(pid)
            # Preserve each explicit value separately; no page-level R or temperature pooling.
            for match in re.finditer(r'\bR\s*=\s*([−\-+]?\d+(?:\.\d+)?)|(?:anneal\w*|heat treat\w*|test\w*|fatigue test\w*)[^.;\n]{0,45}?\d+(?:\.\d+)?\s*(?:°\s*C|K|Hz|MPa)',quote,re.I):
                raw=match.group(0);kind='ConditionMention';key=node('CONDITION:'+ident(eid,match.start()),kind,raw,paper_id=pid,
                    raw_text=raw,binding_status='UNRESOLVED_GROUP_ATTRIBUTION',temperature_role='UNCONFIRMED',l2_status='UNVERIFIED')
                edge(ev,key,'MENTIONS_CONDITION',source)
            # Named states only when literally present; IDs are paper AND PDF scoped.
            literal_groups=[g for g in fact.get('reported_groups',[]) if isinstance(g,str) and g in quote]
            for raw in dict.fromkeys(re.findall(r'\b(?:as-built|as-HIPped|HIP-\d+|WR\d+|TFC[A]?|BM|LM|CS|LA)\b',quote,re.I)+literal_groups):
                group=node('GROUP:'+ident(pid,digest,raw.casefold()),'ExperimentGroup',raw,paper_id=pid,pdf_sha256=digest,
                    group_status='NAMED_STATE_MENTION_NOT_VERIFIED_EXPERIMENT',experiment_binding_verified=False)
                edge(paper,group,'HAS_GROUP_MENTION',source);edge(group,ev,'HAS_SOURCE_MENTION',source)
            for kind in ['Material','ManufacturingProcess','PostTreatment','FatigueRegime','FatigueOutcome','SurfaceState','Microstructure']:
                for canonical,raw in mentions(kind,quote):
                    key=node(kind.upper()+':'+ident(canonical),kind,canonical,alias_basis='EXACT_EXISTING_ONTOLOGY',original_names=[])
                    if raw not in nodes[key]['original_names']:nodes[key]['original_names'].append(raw)
                    edge(ev,key,'MENTIONS',source)
        rows[pid]['science_relations']=pid in paper_rel

def publish_relation_delta(b,paper_ids,*,new_members=False):
    """Append previously missing sourced relations using the existing builder.

    The prior production graph is streamed unchanged. Only requested missing
    papers are interpreted; shared entities and stable IDs are reused. No RAG,
    reader, certification or PDF data are rebuilt or rewritten.
    """
    from filelock import FileLock
    b=Path(b)
    with FileLock(str(home(b)/'update.lock'),timeout=0):
        base=active(b);assert base,'NO_ACTIVE_LITERATURE_GRAPH'
        snapshot=membership_snapshot(b);previous=io.read(base/'graph_manifest.json')
        rows,members,gaps,ext=source_members(b)
        before=set(previous['source_snapshot']['paper_ids'])
        after=set(snapshot['paper_ids'])
        requested=set(paper_ids)
        if new_members:
            assert before < after and after-before==requested,'UNEXPECTED_GRAPH_MEMBERSHIP_DELTA'
            unchanged=[m for m in members if m['paper_id'] in before]
            assert content_signature(b,unchanged)==previous['content_signature'],'EXISTING_GRAPH_SOURCES_CHANGED'
        else:
            assert after==before,'MEMBERSHIP_CHANGED_USE_NORMAL_INCREMENTAL'
        existing_related={r['paper_id'] for r in iterjl(base/'sources.jsonl')}
        targets=requested-existing_related
        selected=[m for m in members if m['paper_id'] in targets]
        nodes={};edges={};sources={};related=set();rejections=Counter()
        _append_members(b,selected,rows,nodes,edges,sources,related,rejections,gaps)
        if not sources and not new_members:return {'status':'UNCHANGED','directory':str(base),'requested':len(requested),'added_papers':0}
        sig=signature(b);dest=home(b)/'releases'/(sig+'-'+uuid.uuid4().hex[:6]);dest.mkdir(parents=True)
        node_types=Counter();edge_types=Counter();node_ids=set();edge_ids=set()
        def merged_nodes():
            for n in iterjl(base/'nodes.jsonl'):
                key=n['node_id'];delta=nodes.pop(key,None)
                if delta and delta.get('original_names'):
                    n['original_names']=list(dict.fromkeys(n.get('original_names',[])+delta['original_names']))
                assert key not in node_ids;node_ids.add(key);node_types[n['entity_type']]+=1;yield n
            for n in nodes.values():
                key=n['node_id'];assert key not in node_ids;node_ids.add(key);node_types[n['entity_type']]+=1;yield n
        atomic_write_jsonl(dest/'nodes.jsonl',merged_nodes())
        def merged_edges():
            from itertools import chain
            for e in chain(iterjl(base/'edges.jsonl'),edges.values()):
                key=ident(e['source_id'],e['target_id'],e['relation_type'],e.get('evidence_id') or '')
                if key in edge_ids:continue
                assert e['source_id'] in node_ids and e['target_id'] in node_ids
                edge_ids.add(key);edge_types[e['relation_type']]+=1;yield e
        atomic_write_jsonl(dest/'edges.jsonl',merged_edges())
        def merged_sources():
            for source in iterjl(base/'sources.jsonl'):
                assert source['doc_id'] not in sources
                yield source
            yield from sources.values()
        atomic_write_jsonl(dest/'sources.jsonl',merged_sources())
        import shutil
        for name in ['claims.jsonl','condition_bundles.jsonl']:shutil.copyfile(base/name,dest/name)
        all_related=existing_related|related
        for pid,row in rows.items():row.update(graph_paper=pid in snapshot['paper_ids'],science_relations=pid in all_related)
        atomic_write_jsonl(dest/'unified_rows.jsonl',rows.values())
        gaps=[g for g in gaps if g.get('reason') not in {'NO_EXISTING_PAGE_GROUNDED_FACTS','NO_SOURCE_ALIGNED_RELATIONS_IN_ACTIVE_GRAPH'} or g.get('paper_id') not in all_related]
        gaps += [{'paper_id':pid,'reason':'NO_SOURCE_ALIGNED_RELATIONS_IN_ACTIVE_GRAPH'} for pid in sorted(set(snapshot['paper_ids'])-all_related)]
        summary=coverage_summary(rows,members,gaps,ext,node_types,edge_types,all_related,rejections)
        atomic_write_json(dest/'graph_quality_report.json',{'quality':{'status':'PASS'},'scope':'SOURCE_BOUND_LITERATURE_NOT_SCIENTIFIC_CERTIFICATION','delta_papers':sorted(related)})
        atomic_write_json(dest/'graph_manifest.json',{'status':'PROTOTYPE_QUALITY_PASS','graph_version':POLICY+'-'+sig,'input_signature':sig,
            'source_corpus_version':str(io.active_release(b)),'source_snapshot':{k:v for k,v in snapshot.items() if k!='formal_rows'},
            'content_signature':content_signature(b,members),'delta_parent':str(base),'delta_papers':sorted(related),'summary':summary})
        assert membership_snapshot(b)['signature']==snapshot['signature'],'SOURCE_CHANGED_DURING_RELATION_DELTA'
        _activate_graph(b,dest,summary,base)
        return {'status':'RELATIONS_INCREMENTED','directory':str(dest),'added_papers':len(related),'added_sources':len(sources),'remaining_requested':sorted(requested-all_related)}


def build_candidate(b,extension_release):
    """Build an immutable graph for a validated RAG release without activating it."""
    from filelock import FileLock

    b=Path(b);release=_extension_release(b,extension_release)
    home(b).mkdir(parents=True,exist_ok=True)
    with FileLock(str(home(b)/'update.lock'),timeout=0):
        snapshot=membership_snapshot(b,release)
        sig=signature(b,release)
        rows,members,gaps,ext=source_members(b,release)
        if {m['paper_id'] for m in members}!=set(snapshot['paper_ids']):
            raise ValueError('LITERATURE_CANDIDATE_MEMBERSHIP_MISMATCH')
        nodes={};edges={};claims=[];bundles=[];sources={};paper_rel=set();rejections=Counter()
        _append_members(b,members,rows,nodes,edges,sources,paper_rel,rejections,gaps)
        summary=coverage_summary(rows,members,gaps,ext,Counter(n['entity_type'] for n in nodes.values()),
                                 Counter(e['relation_type'] for e in edges.values()),paper_rel,rejections)
        if membership_snapshot(b,release)['signature']!=snapshot['signature']:
            raise ValueError('LITERATURE_CANDIDATE_SOURCE_CHANGED')
        dest=home(b)/'releases'/(sig+'-'+uuid.uuid4().hex[:6]);dest.mkdir(parents=True)
        for name,values in [('nodes.jsonl',nodes.values()),('edges.jsonl',edges.values()),('claims.jsonl',claims),
                            ('condition_bundles.jsonl',bundles),('sources.jsonl',sources.values()),
                            ('unified_rows.jsonl',rows.values())]:
            atomic_write_jsonl(dest/name,values)
        atomic_write_json(dest/'graph_quality_report.json',{'quality':{'status':'PASS'},
            'scope':'SOURCE_BOUND_LITERATURE_NOT_SCIENTIFIC_CERTIFICATION','activation':False})
        atomic_write_json(dest/'graph_manifest.json',{'status':'PROTOTYPE_QUALITY_PASS',
            'graph_version':POLICY+'-'+sig,'input_signature':sig,'source_corpus_version':str(release),
            'source_snapshot':{k:v for k,v in snapshot.items() if k!='formal_rows'},
            'content_signature':content_signature(b,members),'summary':summary})
        if membership_snapshot(b,release)['signature']!=snapshot['signature']:
            raise ValueError('LITERATURE_CANDIDATE_SOURCE_CHANGED')
        return {'status':'BUILT_UNACTIVATED','directory':str(dest),'summary':summary}


def build_single_member_candidate(b,extension_release,added_paper_id):
    """Stream an unchanged active graph plus one verified new RAG member."""
    with publication_session(Path(b)):
        return _build_single_member_candidate_locked(b,extension_release,added_paper_id)


def _build_single_member_candidate_locked(b,extension_release,added_paper_id):
    from filelock import FileLock
    import shutil

    b=Path(b);release=_extension_release(b,extension_release)
    with FileLock(str(home(b)/'update.lock'),timeout=0):
        base=active(b)
        if not base:raise ValueError('NO_ACTIVE_LITERATURE_GRAPH')
        previous=io.read(base/'graph_manifest.json')
        old_release=io.active_release(b)
        old_inventory=io.read(old_release/'inventory.json')
        new_inventory=io.read(release/'inventory.json')
        before={m['version_id']:m for m in old_inventory['members']}
        after={m['version_id']:m for m in new_inventory['members']}
        added=[m for m in new_inventory['members'] if m['paper_id']==added_paper_id]
        if (len(before)!=len(old_inventory['members']) or len(after)!=len(new_inventory['members'])
                or len(added)!=1 or set(after)-set(before)!={added[0]['version_id']}
                or any(after.get(version)!=member for version,member in before.items())):
            raise ValueError('LITERATURE_CANDIDATE_EXISTING_MEMBERS_CHANGED')
        snapshot=membership_snapshot(b,release)
        old_ids=set(previous['source_snapshot']['paper_ids'])
        if (set(snapshot['paper_ids'])-old_ids!={added_paper_id}
                or not old_ids < set(snapshot['paper_ids'])
                or previous['source_snapshot']['extension_release']!=str(old_release)):
            raise ValueError('LITERATURE_CANDIDATE_UNEXPECTED_MEMBERSHIP')
        _,all_members,_,_=source_members(b,release)
        unchanged=[m for m in all_members if m['paper_id'] in old_ids]
        if (set(m['paper_id'] for m in unchanged)!=old_ids or
                content_signature(b,unchanged)!=previous['content_signature']):
            raise ValueError('LITERATURE_CANDIDATE_EXISTING_SOURCES_CHANGED')
        if {m['paper_id'] for m in all_members}!=set(snapshot['paper_ids']):
            raise ValueError('LITERATURE_CANDIDATE_SOURCE_MEMBERSHIP_CHANGED')
        from scripts.new_unread_reading_lane import source_review_complete
        new=added[0];pdf=resolve_pdf_path(new['source_pdf_path'],b)
        if (not pdf_valid(pdf,new['file_hash_sha256'])
                or not source_review_complete(Path(new['source_directory']),new['version_id'],new['page_count'])
                or any(io.sha(path)!=digest for path,digest in new['source_bindings'].items())):
            raise ValueError('LITERATURE_CANDIDATE_SOURCE_INVALID')
        rows={r['paper_id']:r for r in iterjl(base/'unified_rows.jsonl')}
        if added_paper_id in rows:raise ValueError('LITERATURE_CANDIDATE_ROW_ALREADY_EXISTS')
        row={'paper_id':added_paper_id,'title':new['title'],'doi':new['doi'],
             'versions':[{'sha256':new['version_id'],'path':str(pdf),'file_available':True,'identity_conflict':False}],
             'reading_status':'READ_COMPLETED','scope_status':'TITANIUM_ALLOY_SOURCE_VERIFIED',
             'formal':False,'rag_status':'READ_COMPLETED / NOT_FORMAL','graph_paper':False,'science_relations':False,
             'l2_status':'NOT_ASSERTED','deepread':[str(Path(new['source_directory'])/'deep_read_report.json')],
             'paper_cards':[str(Path(new['source_directory'])/'paper-card.md')],
             'modern_review_complete':True,'legacy_read_complete':False,'pdf_available':True,
             'scientific_source_ready':True,'reader_checkpoint_status':'NOT_RECORDED',
             'reader_last_result_status':'NOT_RECORDED','reader_last_result_reason':''}
        rows[added_paper_id]=row
        member=dict(new,formal=False,pdf_available=True,modern_review_complete=True,
                    legacy_read_complete=False,scientific_source_ready=True,source_pdf_path=str(pdf))
        gaps=list(previous['summary'].get('gaps',[]))
        nodes={};edges={};sources={};related=set()
        rejections=Counter(previous['summary'].get('rejected',{}))
        _append_members(b,[member],rows,nodes,edges,sources,related,rejections,gaps)
        sig=ident('single-member-candidate',io.sha(base/'graph_manifest.json'),
                  io.sha(release/'inventory.json'),added_paper_id,io.sha(Path(__file__)))
        dest=home(b)/'releases'/(sig+'-'+uuid.uuid4().hex[:6]);dest.mkdir(parents=True)
        node_types=Counter();edge_types=Counter();node_ids=set();edge_ids=set()
        def merged_nodes():
            for n in iterjl(base/'nodes.jsonl'):
                key=n['node_id'];delta=nodes.pop(key,None)
                if delta and delta.get('original_names'):
                    n['original_names']=list(dict.fromkeys(n.get('original_names',[])+delta['original_names']))
                if key in node_ids:raise ValueError('LITERATURE_DUPLICATE_NODE')
                node_ids.add(key);node_types[n['entity_type']]+=1;yield n
            for n in nodes.values():
                key=n['node_id']
                if key in node_ids:raise ValueError('LITERATURE_DUPLICATE_NODE')
                node_ids.add(key);node_types[n['entity_type']]+=1;yield n
        atomic_write_jsonl(dest/'nodes.jsonl',merged_nodes())
        def merged_edges():
            from itertools import chain
            for e in chain(iterjl(base/'edges.jsonl'),edges.values()):
                key=ident(e['source_id'],e['target_id'],e['relation_type'],e.get('evidence_id') or '')
                if key in edge_ids:continue
                if e['source_id'] not in node_ids or e['target_id'] not in node_ids:
                    raise ValueError('LITERATURE_EDGE_WITHOUT_NODE')
                edge_ids.add(key);edge_types[e['relation_type']]+=1;yield e
        atomic_write_jsonl(dest/'edges.jsonl',merged_edges())
        existing_related=set()
        def merged_sources():
            for source in iterjl(base/'sources.jsonl'):
                if source['doc_id'] in sources:raise ValueError('LITERATURE_SOURCE_COLLISION')
                existing_related.add(source['paper_id']);yield source
            yield from sources.values()
        atomic_write_jsonl(dest/'sources.jsonl',merged_sources())
        for name in ['claims.jsonl','condition_bundles.jsonl']:
            shutil.copyfile(base/name,dest/name)
        all_related=existing_related|related
        for pid,r in rows.items():
            r.update(graph_paper=pid in snapshot['paper_ids'],science_relations=pid in all_related)
        atomic_write_jsonl(dest/'unified_rows.jsonl',rows.values())
        gaps=[g for g in gaps if g.get('reason') not in {'NO_EXISTING_PAGE_GROUNDED_FACTS',
              'NO_SOURCE_ALIGNED_RELATIONS_IN_ACTIVE_GRAPH'} or g.get('paper_id') not in all_related]
        gaps += [{'paper_id':added_paper_id,'reason':'NO_SOURCE_ALIGNED_RELATIONS_IN_ACTIVE_GRAPH'}] if added_paper_id not in all_related else []
        members=[{'paper_id':pid,'formal':r['formal'],
                  'modern_review_complete':r.get('modern_review_complete',False),
                  'legacy_read_complete':r.get('legacy_read_complete',False),
                  'pdf_available':r.get('pdf_available',False)}
                 for pid,r in rows.items() if pid in snapshot['paper_ids']]
        summary=coverage_summary(rows,members,gaps,new_inventory,node_types,edge_types,all_related,rejections)
        atomic_write_json(dest/'graph_quality_report.json',{'quality':{'status':'PASS'},
            'scope':'SOURCE_BOUND_LITERATURE_NOT_SCIENTIFIC_CERTIFICATION',
            'activation':False,'delta_papers':[added_paper_id]})
        atomic_write_json(dest/'graph_manifest.json',{'status':'PROTOTYPE_QUALITY_PASS',
            'graph_version':POLICY+'-'+sig,'input_signature':sig,'source_corpus_version':str(release),
            'source_snapshot':{k:v for k,v in snapshot.items() if k!='formal_rows'},
            'content_signature':content_signature(b,all_members),
            'delta_parent':str(base),'delta_papers':[added_paper_id],'summary':summary})
        if membership_snapshot(b,release)['signature']!=snapshot['signature']:
            raise ValueError('LITERATURE_CANDIDATE_SOURCE_CHANGED')
        return {'status':'BUILT_UNACTIVATED','directory':str(dest),'summary':summary,
                'added_sources':len(sources)}


def update(b):
    from filelock import FileLock
    b=Path(b);home(b).mkdir(parents=True,exist_ok=True)
    old=active(b)
    if old:
        previous=io.read(old/'graph_manifest.json')
        previous_ids=set(previous.get('source_snapshot',{}).get('paper_ids',[]))
        current_ids=set(membership_snapshot(b)['paper_ids'])
        if previous_ids and previous_ids < current_ids:
            from src.web_pdf_uploads import tasks
            uploads={job.get('paper_id') for job in tasks(b) if job.get('reading_complete')}
            added=current_ids-previous_ids
            if added <= uploads:
                return publish_relation_delta(b,added,new_members=True)
    with FileLock(str(home(b)/'update.lock'),timeout=0):
        sig=signature(b);old=active(b)
        if old and io.read(old/'graph_manifest.json').get('input_signature')==sig:return {'status':'UNCHANGED','directory':str(old)}
        rows,members,gaps,ext=source_members(b)
        previous=io.read(old/'graph_manifest.json') if old else {}
        if previous.get('content_signature')==content_signature(b,members) and set(previous.get('source_snapshot',{}).get('paper_ids',[]))=={m['paper_id'] for m in members}:
            return publish_reused_graph(b,old,rows,members,gaps,ext,reuse_reason='LOCATION_OR_VIEW_METADATA_ONLY')
        nodes={};edges={};claims=[];bundles=[];sources={};paper_rel=set();rejections=Counter()
        _append_members(b,members,rows,nodes,edges,sources,paper_rel,rejections,gaps)
        dest=home(b)/'releases'/(sig+'-'+uuid.uuid4().hex[:6]);dest.mkdir(parents=True)
        for name,values in [('nodes.jsonl',nodes.values()),('edges.jsonl',edges.values()),('claims.jsonl',claims),('condition_bundles.jsonl',bundles),
            ('sources.jsonl',sources.values()),('unified_rows.jsonl',rows.values())]:atomic_write_jsonl(dest/name,values)
        summary=coverage_summary(rows,members,gaps,ext,Counter(n['entity_type'] for n in nodes.values()),Counter(n['relation_type'] for n in edges.values()),paper_rel,rejections)
        assert all(x['source_id'] in nodes and x['target_id'] in nodes for x in edges.values())
        atomic_write_json(dest/'graph_quality_report.json',{'quality':{'status':'PASS'},'scope':'SOURCE_BOUND_LITERATURE_NOT_SCIENTIFIC_CERTIFICATION'})
        atomic_write_json(dest/'graph_manifest.json',{'status':'PROTOTYPE_QUALITY_PASS','graph_version':POLICY+'-'+sig,
            'input_signature':sig,'source_corpus_version':str(io.active_release(b)),'source_snapshot':{k:v for k,v in membership_snapshot(b).items() if k!='formal_rows'},'content_signature':content_signature(b,members),'summary':summary})
        # One pointer switch, history permits rollback; no changes to certified graph config/files.
        _activate_graph(b,dest,summary,old)
        return {'status':'UPDATED','directory':str(dest),**{k:v for k,v in summary.items() if k!='gaps'}}
@lru_cache(maxsize=2)
def load(path):return GraphIndex(Path(path))
@lru_cache(maxsize=2)
def load_sources(path):return {r['doc_id']:r for r in readjl(Path(path)/'sources.jsonl')}
@pinned_read
def query(b,q='',paper_id='',limit=8,allow_unresolved=False):
    p=active(b)
    if not p:return []
    sources=load_sources(str(p));terms=re.findall(r'\w+',q.casefold());candidates=[]
    for s in sources.values():
        if paper_id and s['paper_id']!=paper_id:continue
        if not allow_unresolved and s['l2_status']=='UNRESOLVED':continue
        text=(s['title']+' '+s['doi']+' '+s['paper_id']+' '+s['original_text']).casefold()
        score=sum(t in text for t in set(terms))
        if terms and not score:continue
        candidates.append((score,s))
    candidates.sort(key=lambda x:(-x[0],x[1]['doc_id']))
    seen=set();out=[]
    for score,s in candidates:
        if s['paper_id'] in seen and not paper_id:continue
        path=resolve_pdf_path(s['source_pdf_path'],b)
        if not pdf_valid(path,s['file_hash_sha256']):continue
        seen.add(s['paper_id']);out.append(dict(s,source_pdf_path=str(path),graph_retrieval_score=score))
        if len(out)>=limit:break
    return out
