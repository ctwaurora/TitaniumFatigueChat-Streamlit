"""Literature scope adapter for the existing graph canvas and inspector."""
import time,json,re
from pathlib import Path
from src import read_completed_rag as io
from src.serving_generation import pinned_read
from .literature import active,load,load_sources,readjl,pdf_valid,membership_snapshot,signature as input_signature
from .ontology import mentions
def unified_rows(base_dir,directory):
    """Apply only identity equivalences already proven by the active RAG audit."""
    from src.pdf_storage import resolve_pdf_path
    normalize_title=lambda t:io.norm(io.title_text(t))
    rows={r['paper_id']:r for r in readjl(Path(directory)/'unified_rows.jsonl')}
    live=membership_snapshot(base_dir);formal={r['document_id']:r for r in live['formal_rows']}
    live_ids=set(live['paper_ids']);extension_ids=set(live['extension_ids'])
    audit=io.read(Path(live['extension_release'])/'inventory.json')
    for paper in [dict(r,paper_id=r['document_id'],version_id=r['sha256'],source_pdf_path=r['local_file_path']) for r in live['formal_rows']]+audit['members']:
        pid=paper['paper_id'];row=rows.setdefault(pid,{'paper_id':pid,'title':paper['title'],'doi':paper.get('doi',''),'versions':[],
            'reading_status':'PENDING_GRAPH_SYNC','scope_status':'PENDING_GRAPH_SYNC','graph_paper':False,'science_relations':False,'l2_status':'NOT_ASSERTED','deepread':[],'paper_cards':[]})
        if not any(v['sha256']==paper['version_id'] for v in row['versions']):row['versions'].append({'sha256':paper['version_id'],'path':paper['source_pdf_path'],'identity_conflict':False})
    for pid,row in rows.items():
        row['formal']=pid in formal
        row['rag_status']='FORMAL' if pid in formal else 'READ_COMPLETED / NOT_FORMAL' if pid in extension_ids else 'NOT_INDEXED'
        row['graph_sync_pending']=pid in live_ids and not row['graph_paper']
        for version in row['versions']:
            path=resolve_pdf_path(version.get('path',''),Path(base_dir))
            available=path.is_file() and (pid not in live_ids or pdf_valid(path,version['sha256']))
            version.update(path=str(path),file_available=available)
    # Historical Stage2 cards used an underscore; expose the original artifact
    # without copying it or treating its presence as a new review completion.
    corrections=io.read(Path(base_dir)/'data/system/formal_history_reconciliation.json').get('items',{})
    for pid,item in corrections.items():
        row=rows.get(pid)
        if not row or item['sha256'] not in {v['sha256'] for v in row['versions']}:continue
        original=Path(item['original_read_directory'])
        cards=[str(original/name) for name in ['paper-card.md','paper_card.md'] if (original/name).is_file()]
        row['paper_cards']=list(dict.fromkeys([p for p in row.get('paper_cards',[]) if Path(p).is_file()]+cards))
        if item.get('related') and item['read_method']=='LEGACY_STAGE2_FULL_PAGE_DEEPREAD' and row.get('legacy_read_complete'):
            row['reading_status']='LEGACY_DEEPREAD_COMPLETE'
            row['semantic_review_status']='LEGACY_ENRICHMENT_PARTIAL_FAILURE' if item.get('semantic_failed_batches') else 'LEGACY_ENRICHMENT_APPLIED' if item.get('semantic_enhancement_applied') else 'NOT_ENABLED'
    conflicts={x['sha256']:x['reason'] for x in audit['classification'] if x.get('reason')=='FORMAL_ID_COLLISION_REQUIRES_VERSION_IDENTITY_CHECK'}
    for row in rows.values():
        uncertain=[dict(v,ownership_status=conflicts[v['sha256']]) for v in row['versions'] if v['sha256'] in conflicts]
        if uncertain:
            row['unresolved_version_records']=uncertain
            row['versions']=[v for v in row['versions'] if v['sha256'] not in conflicts]
    overrides=io.read(Path(base_dir)/'data/read_completed_rag/source_identity_overrides.json')
    title_index={}
    for pid,r in rows.items():
        if r['rag_status']!='NOT_INDEXED':title_index.setdefault(normalize_title(r['title']),set()).add(pid)
    merged=[]
    catalog={r['sha256']:r for r in io.read(Path(base_dir)/'paper/library/CATALOG.json')['documents']}
    for item in audit['classification']:
        if item['category'] not in ['A','DUPLICATE'] or item['paper_id'] not in rows:continue
        row=rows[item['paper_id']]
        if row['rag_status']!='NOT_INDEXED':continue
        title=overrides.get(item['sha256'],{}).get('title') or item.get('title') or row['title']
        candidates=title_index.get(normalize_title(title),set())
        if not candidates and item['category']=='DUPLICATE':
            d=catalog.get(item['sha256'],{});proof=d.get('review_proof')
            if proof:
                bundle=io.read(resolve_pdf_path(proof,Path(base_dir)).parent/'source_bundle.json')
                if bundle.get('source_sha256')==item['sha256']:
                    import hashlib
                    fingerprint=hashlib.sha256(io.norm('\n'.join(p['text'] for p in bundle.get('pages',[]))).encode()).hexdigest()
                    candidates={m['paper_id'] for m in audit['members'] if m['text_fingerprint']==fingerprint}
        if not candidates and item['category']=='A':
            d=catalog.get(item['sha256'],{});proof=d.get('review_proof')
            if proof:
                bundle=io.read(resolve_pdf_path(proof,Path(base_dir)).parent/'source_bundle.json')
                if bundle.get('source_sha256')==item['sha256']:
                    front=normalize_title(' '.join(p['text'] for p in bundle.get('pages',[])[:3]))
                    candidates={pid for key,pids in title_index.items() if len(key)>30 and key in front for pid in pids if rows[pid]['formal']}
        if len(candidates)!=1:continue
        target=next(iter(candidates))
        if target==item['paper_id']:continue
        dst=rows[target]
        for v in row['versions']:
            if v['sha256'] not in {x['sha256'] for x in dst['versions']}:dst['versions'].append(v)
        dst.setdefault('identity_aliases',[]).append(item['paper_id'])
        merged.append({'alias':item['paper_id'],'canonical':target,'basis':item['reason']});del rows[item['paper_id']]
    return rows,merged

def coverage_versions(base_dir,manifest,rows):
    live=membership_snapshot(base_dir);wanted=set(live['paper_ids']);covered={pid for pid,row in rows.items() if row['graph_paper']}
    origin=manifest.get('source_snapshot',{});missing=sorted(wanted-covered);extra=sorted(covered-wanted)
    same_members=not missing and not extra and origin.get('signature')==live['signature']
    try:current_input=input_signature(base_dir) if same_members else None
    except OSError:current_input='INPUTS_UNAVAILABLE'
    aligned=same_members and manifest.get('input_signature')==current_input
    return {'production_papers':len(wanted),'current_production_snapshot':live['signature'],
        'graph_source_snapshot':origin.get('signature','LEGACY_SNAPSHOT_WITHOUT_BINDING'),'graph_version':manifest['graph_version'],
        'graph_input_signature':manifest.get('input_signature'),'current_input_signature':current_input,
        'coverage_sync_status':'SYNCHRONIZED' if aligned else 'PENDING_SYNC','pending_graph_papers':len(missing),
        'pending_graph_ids':missing,'stale_graph_ids':extra,'pending_metadata_sync':not aligned and not missing and not extra,
        'formal_members':len(live['formal_ids']),'extended_rag_papers':len(live['extension_ids']),'unified_rag_papers':len(wanted)}
def sync_current_summary(base_dir):
    from src.local_state_io import publication_session,publication_state
    base_dir=Path(base_dir)
    with publication_session(base_dir,write=True,timeout=-1):
        marker=base_dir/'.publication_state.json'
        state=io.read(marker) if marker.is_file() else {}
        if state.get('status') in {'BUILDING','RECOVERY_REQUIRED'}:
            raise RuntimeError('PUBLICATION_RECOVERY_REQUIRED')
        publication_state(base_dir,'BUILDING',kind='LITERATURE_SUMMARY',operation='SYNC_CURRENT_SUMMARY')
        result=_sync_current_summary_locked(base_dir)
        publication_state(base_dir,'COMMITTED',kind='LITERATURE_SUMMARY',operation='SYNC_CURRENT_SUMMARY')
        return result

def _sync_current_summary_locked(base_dir):
    from datetime import datetime,timezone,timedelta
    from src.local_state_io import atomic_write_json
    base_dir=Path(base_dir);path=base_dir/'data/system/unified_literature_summary.json'
    p=active(base_dir)
    if not p:return
    manifest=io.read(p/'graph_manifest.json');s=dict(manifest['summary'])
    rowmap,merged=unified_rows(base_dir,p);rows=list(rowmap.values())
    s.update(coverage_versions(base_dir,manifest,rowmap))
    s['independent_identities']=len(rows);s['display_identity_merges']=merged
    s['unresolved_version_bindings']=[{'registered_id':r['paper_id'],**v} for r in rows for v in r.get('unresolved_version_records',[])]
    s['registered_read_identities']=sum(r['reading_status'] in ['READ_COMPLETED','LEGACY_DEEPREAD_COMPLETE','已读'] for r in rows)
    s['read_completion_basis']={'legacy_full_page_deepread':sum(r['graph_paper'] and r['reading_status']=='LEGACY_DEEPREAD_COMPLETE' for r in rows),
        'modern_full_source_review':sum(r['graph_paper'] and r['reading_status']=='READ_COMPLETED' for r in rows),
        'legacy_is_not_new_full_source_semantic_review':True}
    s['accessible_registered_pdf_versions']=len({v['sha256'] for r in rows for v in r['versions']+r.get('unresolved_version_records',[]) if v['file_available']})
    s['current_as_of']=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=8))).isoformat()
    ext=io.read(io.active_release(base_dir)/'inventory.json')
    from collections import Counter
    s['deferred_reason_counts']=dict(Counter(r['reason'] for r in ext['classification'] if r['category']=='C'))
    s['deferred_records']=[r for r in ext['classification'] if r['category']=='C']
    frozen=io.read(base_dir/'experiments/route_a_frozen_20261030/freeze_manifest.json')
    s['frozen_experiment_reference']={k:frozen.get(k) for k in ['version','formal_papers','extended_papers','total_independent_papers']}
    s['frozen_experiment_reference']['as_of']='2026-10-30'
    qa=io.read(base_dir/'data/scientific_graph/literature/qa_validation.json')
    if qa:
        s['qa_validation']={'actual_usage':qa['diagnostics'].get('llm_usage'),
            'quality':qa['diagnostics'].get('read_completed_analysis_quality'),
            'graph_sources_used':[r['doc_id'] for r in qa['research_result'].get('read_completed_sources',[]) if r.get('graph_source')]}
    alignment=io.read(base_dir/'data/tasks/formal_history_32/coverage_alignment.json')
    if alignment.get('status')=='COMPLETED':
        s['coverage_alignment']={k:alignment[k] for k in ['status','id_sets_equal','rag_papers','library_production_papers','graph_papers','complete_semantic_read_papers','legacy_full_page_read_papers','source_relation_papers','production_snapshot','active_graph_version','repeat_no_new_reading','new_model_calls','new_L2','new_L3']}
        s['coverage_alignment']['applicable_to_current_snapshot']=alignment['production_snapshot']==s['current_production_snapshot'] and alignment['active_graph_version']==manifest['graph_version']
    atomic_write_json(path,s)
    existing=io.read(base_dir/'data/system/corpus_statistics.json')
    existing['unified_literature']={k:v for k,v in s.items() if k not in ['gaps','deferred_records']}
    atomic_write_json(base_dir/'data/system/corpus_statistics.json',existing)

def merge_current_summary(base_dir,fields,*,expected_graph_pointer_sha256,corpus_statistics_fields=None,
                          corpus_statistics_top_level_fields=None,expected_production_snapshot=None,
                          operation='LITERATURE_SUMMARY_UPDATE'):
    """Merge a derived audit result without overwriting a newer graph snapshot."""
    from src.local_state_io import atomic_write_json,publication_session,publication_state
    base_dir=Path(base_dir);pointer=base_dir/'data/scientific_graph/literature/active.json'
    summary_path=base_dir/'data/system/unified_literature_summary.json'
    marker=base_dir/'.publication_state.json'
    with publication_session(base_dir,write=True,timeout=-1):
        state=io.read(marker) if marker.is_file() else {}
        if state.get('status') in {'BUILDING','RECOVERY_REQUIRED'}:
            raise RuntimeError('PUBLICATION_RECOVERY_REQUIRED')
        if io.sha(pointer)!=expected_graph_pointer_sha256:
            raise RuntimeError('LITERATURE_GRAPH_CHANGED_DURING_SUMMARY_UPDATE')
        summary=io.read(summary_path)
        if expected_production_snapshot is not None and summary.get('current_production_snapshot')!=expected_production_snapshot:
            raise RuntimeError('LITERATURE_MEMBERSHIP_CHANGED_DURING_SUMMARY_UPDATE')
        summary.update(fields)
        stats=None
        if corpus_statistics_fields is not None or corpus_statistics_top_level_fields is not None:
            stats=io.read(base_dir/'data/system/corpus_statistics.json')
            if corpus_statistics_top_level_fields:
                stats.update(corpus_statistics_top_level_fields)
            if corpus_statistics_fields:
                stats.setdefault('unified_literature',{}).update(corpus_statistics_fields)
        publication_state(base_dir,'BUILDING',kind='LITERATURE_SUMMARY',operation=operation)
        atomic_write_json(summary_path,summary)
        if stats is not None:
            atomic_write_json(base_dir/'data/system/corpus_statistics.json',stats)
        publication_state(base_dir,'COMMITTED',kind='LITERATURE_SUMMARY',operation=operation)
        return summary

@pinned_read
def current_literature_counts(base_dir):
    """Current identity counts, without loading graph text or writing statistics."""
    base_dir=Path(base_dir);live=membership_snapshot(base_dir);directory=active(base_dir)
    if not directory:raise ValueError('LITERATURE_GRAPH_NOT_BUILT')
    manifest=io.read(directory/'graph_manifest.json')
    rows={r['paper_id']:r for r in readjl(directory/'unified_rows.jsonl')}
    from src.legacy_review_overlay import apply_to_papers
    apply_to_papers(rows, live['signature'])
    wanted=set(live['paper_ids']);covered={pid for pid,r in rows.items() if r['graph_paper']} & wanted
    relations={pid for pid,r in rows.items() if r['science_relations']} & covered
    from src import web_pdf_uploads as uploads
    jobs=uploads.tasks(base_dir)
    queue=io.read(io.root(base_dir)/'incremental_queue.json')
    heartbeat=io.read(io.root(base_dir)/'worker_heartbeat.json')
    reviewed=set(live['extension_ids']) | {pid for pid,r in rows.items()
        if pid in wanted and r.get('modern_review_complete') is True}
    admitted=set(wanted)
    processing=set()
    failed=set()
    held=set()
    for job in jobs:
        pid=job.get('paper_id')
        if not pid:continue
        state=job['status']
        index=queue.get(job['sha256'],{})
        if job.get('scope_proof'):
            admitted.add(pid)
        if job.get('reading_complete') and pid in admitted:reviewed.add(pid)
        if state=='HELD':
            held.add(pid)
        elif (state=='FAILED' or index.get('status')=='BLOCKED'
              or state=='INDEX_QUEUED' and (
                  pid in wanted and pid not in covered and heartbeat.get('literature_graph',{}).get('status')=='RETRY_GRAPH_ONLY'
                  or pid not in wanted and heartbeat.get('status')=='BLOCKED_NO_READING_RETRY')):
            failed.add(pid)
        elif state in uploads.RUNNABLE or state=='INDEX_QUEUED' and pid not in covered:
            processing.add(pid)
    historical={pid for pid,r in rows.items() if pid in wanted and r.get('legacy_read_complete')} - reviewed
    from src.library_page_overlay import candidate_members
    local={m['paper_id'] for m in candidate_members(live['signature'])} - wanted
    return {'unified_rag_papers':len(wanted|local),'formal_members':len(set(live['formal_ids'])),
        'extended_rag_papers':len(set(live['extension_ids'])-set(live['formal_ids'])),
        'library_papers':len(admitted|local),'deepseek_read_papers':len(reviewed|local),
        'legacy_full_page_read_papers':len(historical),
        'processing_papers':len(processing-failed),'failed_papers':len(failed),'held_papers':len(held),
        'graph_papers':len(covered|local),'source_relation_papers':len(relations|local),
        'pending_graph_papers':len(wanted-covered),'current_production_snapshot':live['signature'],
        'graph_version':manifest['graph_version'],'graph_source_snapshot':manifest.get('source_snapshot',{}).get('signature'),
        'graph_directory':str(directory)}


LIBRARY_METRICS = (
    ('文献总数', 'library_papers'), ('DeepSeek 完整审读', 'deepseek_read_papers'),
    ('历史全页阅读', 'legacy_full_page_read_papers'),
    ('RAG 可检索', 'unified_rag_papers'), ('知识图谱覆盖', 'graph_papers'),
    ('正在处理', 'processing_papers'), ('处理失败', 'failed_papers'),
)


def literature_coverage_caption(counts):
    return (f"统一知识库 {counts['library_papers']} 篇 · DeepSeek 完整审读 {counts['deepseek_read_papers']} 篇"
            f" · 历史全页阅读 {counts['legacy_full_page_read_papers']} 篇"
            f" · RAG 可检索 {counts['unified_rag_papers']} 篇 · 知识图谱覆盖 {counts['graph_papers']} 篇")


class LiteratureExplorer:
    def __init__(self,base_dir,*,graph=None,sources=None,directory=None):
        self.root=Path(base_dir);self.directory=Path(directory) if directory is not None else active(base_dir)
        if not self.directory:raise ValueError('LITERATURE_GRAPH_NOT_BUILT')
        self.graph=graph if graph is not None else load(str(self.directory))
        self.sources=sources if sources is not None else load_sources(str(self.directory))
        self.manifest=io.read(self.directory/'graph_manifest.json');self.version=self.manifest['graph_version']
        self.rows,self.identity_merges=unified_rows(base_dir,self.directory)
    def stats(self):
        s=dict(self.manifest['summary']);s.update(coverage_versions(self.root,self.manifest,self.rows))
        return dict(s,independent_identities=len(self.rows),display_identity_merges=len(self.identity_merges),graph_version=self.version,source_corpus_version=self.manifest['source_corpus_version'],
            papers=s['graph_papers'],node_types=list(s['node_types']),independent_l2_l3_verified_claims=0)
    def choices(self,kind):return sorted(n['canonical_name'] for n in self.graph.nodes.values() if n['entity_type']==kind)
    def subgraph(self,query='',*,view='literature',material='',process='',conditions=None,paper_id='',focus_ids=(),evidence_ids=None,node_types=(),max_nodes=100,max_edges=150):
        aliases={alias:pid for pid,row in self.rows.items() for alias in row.get('identity_aliases',[])}
        paper_id=aliases.get(paper_id,paper_id)
        query=aliases.get(query,query)
        start=time.perf_counter();seeds=set(focus_ids);needle=query.casefold().strip()
        if paper_id:seeds.add('PAPER:'+paper_id)
        if evidence_ids is not None:
            seeds.update('EVIDENCE:'+eid for eid in evidence_ids if eid in self.sources)
        elif not paper_id:
            for nid,n in self.graph.nodes.items():
                text=(str(n.get('canonical_name'))+' '+str(n.get('paper_id',''))+' '+str(n.get('doi',''))).casefold()
                if needle and needle in text:seeds.add(nid)
                if len(seeds)>=20:break
        if not seeds and not needle:seeds={k for k,n in self.graph.nodes.items() if n['entity_type']=='Paper'}
        selected=set(x for x in seeds if x in self.graph.nodes);chosen=[]
        # Bounded BFS from exact paper/evidence/material seeds; never render full graph.
        for hop in range(4):
            for e in self.graph.edges:
                if e['source_id'] not in selected and e['target_id'] not in selected:continue
                eid=e.get('evidence_id');s=self.sources.get(eid)
                if evidence_ids is not None and eid not in evidence_ids:continue
                if paper_id and s and s['paper_id']!=paper_id:continue
                if s and any(value and value not in [name for name,raw in mentions(kind,s['original_text'])]
                    and value.casefold() not in s['original_text'].casefold() for kind,value in [('Material',material),('ManufacturingProcess',process)]):continue
                if s and conditions:
                    q=s['original_text']
                    if 'R_ratio' in conditions and not re.search(r'\bR\s*=\s*'+re.escape(str(conditions['R_ratio']))+r'(?![\d.])',q):continue
                    # Never treat an unscoped/processing temperature as test temperature.
                    if 'temperature' in conditions and not re.search(r'(?<![\d.])'+re.escape(f"{conditions['temperature']:g}")+r'\s*(?:°|◦)?\s*C(?![A-Za-z])',q):continue
                endpoints={e['source_id'],e['target_id']}
                if len(selected|endpoints)>max_nodes:continue
                if len(chosen)>=max_edges:break
                if e not in chosen:chosen.append(e)
                selected|=endpoints
        selected=set(sorted(selected)[:max_nodes]);ns=[]
        for nid in sorted(selected):
            n=self.graph.nodes[nid]
            if node_types and n['entity_type'] not in node_types:continue
            ns.append({'data':{'id':nid,'label':n['canonical_name'][:140],'kind':n['entity_type'],'evidence_status':'CANDIDATE_NOT_VERIFIED'}})
        valid={n['data']['id'] for n in ns};es=[]
        for i,e in enumerate(chosen):
            if {e['source_id'],e['target_id']}<=valid:es.append({'data':{'id':'literature-edge-'+str(i),'source':e['source_id'],'target':e['target_id'],'label':e['relation_type'],'evidence_id':e.get('evidence_id'),'evidence_status':'CANDIDATE_NOT_VERIFIED'}})
        return {'nodes':ns,'edges':es,'view':'literature','version':self.version,'evidence_ids':sorted({e['data']['evidence_id'] for e in es if e['data']['evidence_id']}),
            'allowed_node_ids':[n['data']['id'] for n in ns],'truncated':len(selected)>=max_nodes,'query_ms':round((time.perf_counter()-start)*1000,2)}
    def details(self,nid,*,view='literature'):
        n=self.graph.nodes[nid];ids={e.get('evidence_id') for e in self.graph.edges if nid in [e['source_id'],e['target_id']]};sources=[]
        for eid in sorted(ids-{None})[:12]:
            s=self.sources[eid];sources.append({'evidence_id':eid,'paper_id':s['paper_id'],'title':s['title'],'doi':s['doi'],'page':s['page_number'],
                'section':s['section'],'pdf_sha256':s['file_hash_sha256'],'source_text_hash':s['source_text_hash'],'source_text':s['original_text'],
                'l2_status':s['l2_status'],'l3_eligible':False,'conditions':{'group_attribution':'UNRESOLVED_UNLESS_IN_SOURCE','source_role':s['extraction_role'],
                    'unverified_model_interpretation':s['model_interpretation_unverified']}})
        props=dict(n)
        if n['entity_type']=='Paper':props.update(self.rows[n['paper_id']])
        from src.pdf_storage import resolve_pdf_path
        for key in ['pdf_path','source_pdf_path']:
            if props.get(key):props[key]=str(resolve_pdf_path(props[key],self.root))
        return {'id':nid,'kind':n['entity_type'],'label':n['canonical_name'],'properties':props,'sources':sources}
    def pdf_source(self,pid,digest=None):
        row=self.rows[pid]
        nodes=getattr(self.graph,'nodes',{})
        versions=[{'path':n['pdf_path'],'sha256':n['pdf_sha256']} for n in nodes.values() if n['entity_type']=='ContentVersion' and n['paper_id']==pid]
        for v in versions or row['versions']:
            if digest and v['sha256']!=digest:continue
            from src.pdf_storage import verified_pdf_path
            try:return verified_pdf_path(v['path'],v['sha256'],self.root)
            except (ValueError,OSError):continue
        raise ValueError('PDF_VERSION_UNAVAILABLE')

@pinned_read
def render_unified_library(st,base_dir):
    from src.web_pdf_upload_page import render_uploads
    render_uploads(st, base_dir)
    try:e=LiteratureExplorer(base_dir, graph={}, sources={})
    except (ValueError,OSError,KeyError):st.info('统一文献来源视图尚未就绪');return
    s=current_literature_counts(base_dir);st.subheader('统一文献知识库')
    st.caption(' · '.join(f'{label} {s[key]:,}' for label,key in LIBRARY_METRICS))
    st.caption(f"生产快照 {s['current_production_snapshot']} · 待成图 {s['pending_graph_papers']} · 隔离待核验 {s['held_papers']}")
    st.caption('总数包含已索引及已确认领域身份的上传论文。DeepSeek 已读按完整语义审读记录计算。')
    legacy_count=sum(r['graph_paper'] and r['reading_status']=='LEGACY_DEEPREAD_COMPLETE' for r in e.rows.values())
    if legacy_count:st.caption(f'其中 {legacy_count} 篇依据旧版全页DeepRead完成记录；语义增强与Paper Card缺口单独保留，不代表新增完整语义审读。')
    q=st.text_input('统一搜索标题、DOI或稳定ID',key='unified_literature_query')
    scope=st.radio('列表范围',['当前RAG文献','全部登记记录（含隔离）'],horizontal=True,key='unified_literature_scope')
    rows=[r for r in e.rows.values() if (scope!='当前RAG文献' or r['rag_status']!='NOT_INDEXED') and (not q or q.casefold() in (r['title']+' '+r['doi']+' '+r['paper_id']+' '+' '.join(r.get('identity_aliases',[]))).casefold())]
    from src.ui_theme import style_status_table
    st.dataframe(style_status_table([{'文献ID':r['paper_id'],'标题':r['title'],'已读状态':r['reading_status'],'RAG可检索':r['rag_status']!='NOT_INDEXED',
        '语义审读状态':r.get('semantic_review_status','按原完成记录'),
        '阅读器记录':r.get('reader_checkpoint_status','按原完成记录'),
        '文献图谱':r['graph_paper'],'有来源关系':r['science_relations'],'范围':r['scope_status'],
        'PDF可用':any(v['file_available'] for v in r['versions']),'独立认证':r['l2_status']} for r in rows]),hide_index=True)
    if not rows:return
    pid=st.selectbox('选择文献查看原文、阅读成果和图谱',[r['paper_id'] for r in rows],format_func=lambda p:e.rows[p]['title'],key='unified_selected')
    r=e.rows[pid]
    st.json({key:r[key] for key in ('paper_id','title','doi','reading_status','scope_status','versions','l2_status')})
    try:
        p=e.pdf_source(pid);st.download_button('打开/下载工作PDF',p.read_bytes(),file_name=p.name,mime='application/pdf',key='unified_pdf')
    except ValueError:st.caption('PDF不可访问或版本未核实；未使用副本替代。')
    for label,paths in [('DeepRead',r['deepread']),('Paper Card',r['paper_cards'])]:
        for i,path in enumerate(dict.fromkeys(paths)):
            p=Path(path)
            if p.is_file():st.download_button(label,p.read_bytes(),file_name=p.name,key=f'unified_{label}_{pid}_{i}')
    if r['graph_paper']:
        if st.button('查看此论文的来源图谱'):
            st.session_state.update(page='knowledge_graph',kg_open_paper=True,kg_paper_filter=pid,kg_query=pid);st.rerun()
