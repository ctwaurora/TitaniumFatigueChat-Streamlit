"""Bounded, read-only display projection over the existing literature graph.

Aggregation IDs are visual objects, never scientific facts or stored entities.
Every projected relation keeps its original relation IDs and source evidence IDs.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from src import read_completed_rag as io
from src.pdf_storage import resolve_pdf_path
from .literature import active
from .literature_view import LiteratureExplorer

MAX_NODES=80
MAX_EDGES=150
MAX_SOURCES=80
_LOAD_LOCK=threading.RLock()
KIND_LABELS={'Paper':'文献','Material':'材料','ManufacturingProcess':'制造工艺','PostTreatment':'热处理／后处理',
 'SurfaceState':'表面状态','ExperimentGroup':'实验组提及','ConditionMention':'条件提及','ConditionBundle':'试验条件',
 'ScientificClaim':'论文原文报告','Evidence':'来源证据','SourceGroup':'来源证据','ReportGroup':'论文原文报告',
 'FatigueRegime':'疲劳类型','FatigueOutcome':'疲劳结果','Microstructure':'显微组织','ContentVersion':'PDF版本'}
RELATION_LABELS={'MENTIONS':'提及','MENTIONS_CONDITION':'提及条件','HAS_GROUP_MENTION':'提及组别',
 'HAS_SOURCE_MENTION':'包含来源提及','SUPPORTS_SOURCE_REPORT':'支持原文报告','REPORTS':'报告来源',
 'HAS_VERSION':'内容版本','DISPLAY_SOURCE':'来源定位（展示汇总）'}
R_PATTERN=re.compile(r'(?<![\w])R\s*[=:：]\s*([−–\-+]?\s*\d+(?:\.\d+)?)',re.I)

def stable(*parts):return hashlib.sha256('|'.join(map(str,parts)).encode()).hexdigest()[:24]
def edge_id(e):return 'REL:'+stable(e['source_id'],e['target_id'],e['relation_type'],e.get('evidence_id') or '')
def ratio_values(text):
    values=set()
    for raw in R_PATTERN.findall(text):
        try:values.add(f'{float(raw.replace("−","-").replace("–","-").replace(" ","")):g}')
        except ValueError:pass
    return sorted(values,key=float)


@lru_cache(maxsize=1)
def _adapter(root,directory,alias_stamp,registry_stamp):
    directory=Path(directory)
    manifest=io.read(directory/'graph_manifest.json');quality=io.read(directory/'graph_quality_report.json')
    if manifest.get('status') not in {'PROTOTYPE_QUALITY_PASS','FULL_ELIGIBLE_QUALITY_PASS'} or quality.get('quality',{}).get('status')!='PASS':
        raise ValueError('GRAPH_QUALITY_GATE_NOT_PASSED')
    # A read-only display projection, not another graph store/index. Stream the
    # current published files and omit duplicated raw text on canvas objects.
    # Full original text/provenance stays in sources and in the published files.
    def rows(name):
        with (directory/name).open(encoding='utf-8-sig') as stream:
            for line in stream:
                if line.strip():yield json.loads(line)
    nodes={}
    for n in rows('nodes.jsonl'):
        kind=n['entity_type'];label=n['canonical_name']
        nodes[n['node_id']]={'node_id':n['node_id'],'entity_type':kind,'canonical_name':label[:160] if kind in {'Evidence','ScientificClaim'} else label}
        nodes[n['node_id']].update({k:n[k] for k in ['paper_id','pdf_sha256','group_status','experiment_binding_verified','temperature_role','binding_status'] if k in n})
        if kind=='ContentVersion':nodes[n['node_id']].update({k:n[k] for k in ['paper_id','pdf_path','pdf_sha256']})
    edges=[];adjacency=defaultdict(set)
    for e in rows('edges.jsonl'):
        item={k:e.get(k) for k in ['source_id','target_id','relation_type','evidence_id']};edges.append(item)
        adjacency[item['source_id']].add(item['target_id']);adjacency[item['target_id']].add(item['source_id'])
    sources={s['doc_id']:{k:v for k,v in s.items() if k!='text'} for s in rows('sources.jsonl')}
    graph=SimpleNamespace(nodes=nodes,edges=edges,adjacency=adjacency)
    return WorkbenchAdapter(LiteratureExplorer(Path(root),graph=graph,sources=sources,directory=directory))

@lru_cache(maxsize=2)
def _condition_records(path,stamp):
    """Reuse only explicitly SHA-bound legacy records; missing SHA stays isolated."""
    result=defaultdict(list)
    if not Path(path).is_file():return result
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line in stream:
            row=json.loads(line);digest=row.get('source_hash');page=str(row.get('page_number') or '')
            if not digest or not page.isdigit() or not row.get('original_text'):continue
            key=(row.get('canonical_paper_id'),digest,int(page),io.norm(row['original_text']))
            result[key].append(row)
    return result


def get_adapter(root):
    root=Path(root);directory=active(root)
    if not directory:raise ValueError('当前没有已发布的文献图谱快照')
    stamp=lambda p:(p.stat().st_mtime_ns,p.stat().st_size) if p.is_file() else (0,0)
    # Streamlit may start a new script run while a component reports viewport
    # size. Do not initialise two copies of the existing in-memory graph.
    with _LOAD_LOCK:
        result=_adapter(str(root),str(directory),stamp(root/'data/system/pdf_path_aliases.json'),stamp(root/'data/system/active_formal_registry.jsonl'))
        if active(root)!=directory:raise ValueError('图谱版本在加载期间发生变化，请刷新后重新查询')
        return result


class WorkbenchAdapter:
    def __init__(self,explorer):
        self.explorer=explorer;self.root=explorer.root;self.version=explorer.version
        self.graph=explorer.graph;self.sources=explorer.sources
        self.papers={pid:r for pid,r in explorer.rows.items() if r['rag_status']!='NOT_INDEXED'}
        self.by_paper=defaultdict(list);self.by_evidence=defaultdict(list);self.ratios={};self.temperatures=defaultdict(dict)
        for eid,s in self.sources.items():
            if s['paper_id'] not in self.papers:continue
            self.by_paper[s['paper_id']].append(eid)
            vals=ratio_values(s['original_text'])
            if vals:self.ratios[eid]=vals
            conditions=s.get('experimental_conditions') or {}
            for kind,key,role in [('test_temperature','test_temperature','TEST'),('heat_treatment_temperature','heat_treatment_temperature','HEAT_TREATMENT')]:
                if conditions.get(key) is not None and (conditions.get('temperature_role')==role or kind=='heat_treatment_temperature'):
                    self.temperatures[kind].setdefault(str(conditions[key]),set()).add(eid)
            # Reuse explicitly typed existing machine proposals, never infer a
            # temperature's role from its numerical value or a neighbouring group.
            for c in s.get('model_proposed_conditions_unverified') or []:
                kind=c.get('kind');raw=c.get('raw_text','')
                if kind in {'test_temperature','heat_treatment_temperature'} and raw and raw in s['original_text']:
                    self.temperatures[kind].setdefault(raw,set()).add(eid)
        for e in self.graph.edges:
            if e.get('evidence_id') in self.sources:self.by_evidence[e['evidence_id']].append(e)
        self.source_science_weight={eid:sum(4 if e['relation_type']=='HAS_GROUP_MENTION' else 2 if e['relation_type']=='MENTIONS_CONDITION' else 0 for e in edges) for eid,edges in self.by_evidence.items()}
        registry={r['document_id']:r for r in io.read(self.root/'data/system/active_formal_dataset_manifest.json').get('papers',[])}
        formal={json.loads(line)['document_id']:json.loads(line) for line in (self.root/'data/system/active_formal_registry.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()}
        catalog={d['sha256']:d for d in io.read(self.root/'paper/library/CATALOG.json')['documents']}
        self.metadata={}
        for pid,row in self.papers.items():
            d=next((catalog[v['sha256']] for v in row['versions'] if v['sha256'] in catalog),{})
            record=formal.get(pid) or registry.get(pid) or d
            year=str(record.get('year') or record.get('publication_date') or '')
            match=re.search(r'\b(?:19|20)\d{2}\b',year)
            authors=record.get('authors') or ''
            if isinstance(authors,list):authors='、'.join(str(a.get('name') or a.get('family') or '') if isinstance(a,dict) else str(a) for a in authors)
            self.metadata[pid]={'year':match.group() if match else '', 'authors':str(authors) or '作者信息未核实'}
        self.entity_ids=defaultdict(list)
        for nid,n in self.graph.nodes.items():
            if n['entity_type'] in {'Material','ManufacturingProcess','PostTreatment','SurfaceState','FatigueRegime'}:
                self.entity_ids[(n['entity_type'],n['canonical_name'])].append(nid)

    def options(self):
        names=lambda kinds:sorted({name for (kind,name) in self.entity_ids if kind in kinds})
        return {'materials':names({'Material'}),'processes':names({'ManufacturingProcess','PostTreatment','SurfaceState'}),
          'fatigue':names({'FatigueRegime'}),'ratios':sorted({v for values in self.ratios.values() for v in values},key=float),
          'test_temperatures':sorted(self.temperatures['test_temperature']),
          'heat_temperatures':sorted(self.temperatures['heat_treatment_temperature']),
          'years':sorted({m['year'] for m in self.metadata.values() if m['year']},reverse=True)}

    def source_is_bound(self,eid):
        """Validate document, content version, page and quote; never certifies L2."""
        s=self.sources.get(eid,{})
        row=self.papers.get(s.get('paper_id'))
        if not row or not isinstance(s.get('page_number'),int) or s['page_number']<1:return False
        quote=s.get('original_text') or ''
        if not quote or hashlib.sha256(quote.encode()).hexdigest()!=s.get('source_text_hash'):return False
        if not any(v['sha256']==s.get('file_hash_sha256') and v.get('file_available') for v in row['versions']):return False
        for e in self.by_evidence.get(eid,[]):
            for nid in [e['source_id'],e['target_id']]:
                n=self.graph.nodes[nid];kind=n['entity_type']
                if kind=='Paper' and nid!='PAPER:'+s['paper_id']:return False
                if kind=='Evidence' and nid!='EVIDENCE:'+eid:return False
                if kind=='ScientificClaim' and n.get('paper_id')!=s['paper_id']:return False
                if kind=='ContentVersion' and (n.get('paper_id')!=s['paper_id'] or n.get('pdf_sha256')!=s['file_hash_sha256']):return False
                if kind=='ExperimentGroup' and (n.get('paper_id')!=s['paper_id'] or n.get('pdf_sha256')!=s['file_hash_sha256']):return False
        return True

    def query_graph(self,query='',*,material='',process='',conditions=None,paper_id='',evidence_ids=None,focus_ids=(),max_sources=18):
        """Read-only entity/source query; exact entities precede title matches.

        No RAG/model invocation. Each source package keeps its existing group
        and condition edges. Text co-occurrence never becomes a causal edge.
        """
        max_sources=max(1,min(MAX_SOURCES,int(max_sources)))
        aliases={a.casefold():pid for pid,r in self.papers.items() for a in r.get('identity_aliases',[])}
        paper_id=aliases.get(paper_id.casefold(),paper_id)
        q=re.sub(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)','',query[:300].strip(),flags=re.I).casefold()
        q=aliases.get(q,q).casefold()
        filters={'scope':'Formal与扩展','paper_id':paper_id,'material':material,'process':process}
        conditions=conditions or {}
        if conditions.get('R_ratio') is not None:filters['ratio']=f"{float(conditions['R_ratio']):g}"
        result=self.search('',filters)
        pool=set(result['pool']);exact_papers={pid for pid,r in self.papers.items() if q and q in {pid.casefold(),r.get('doi','').casefold(),r['title'].casefold()}}
        matching_entities=[nid for nid,n in self.graph.nodes.items() if n['entity_type'] in {'Material','ManufacturingProcess','PostTreatment','ExperimentGroup','ConditionMention','FatigueRegime','FatigueOutcome','SurfaceState'} and q and n['canonical_name'].casefold()==q]
        selected_papers=set(exact_papers)
        if paper_id:selected_papers={paper_id}
        if selected_papers:pool&={eid for pid in selected_papers for eid in self.by_paper.get(pid,[])}
        elif matching_entities:
            matched={eid for nid in matching_entities for eid in self._node_sources(nid)};pool&=matched
        elif q:
            selected_papers={pid for pid,r in self.papers.items() if q in (r['title']+' '+r.get('doi','')+' '+pid).casefold()}
            pool&={eid for eid in pool if q in self.sources[eid]['original_text'].casefold() or self.sources[eid]['paper_id'] in selected_papers}
        if evidence_ids is not None:pool&=set(evidence_ids)
        if 'temperature' in conditions:
            pattern=re.compile(r'(?<![\d.])'+re.escape(f"{float(conditions['temperature']):g}")+r'\s*(?:°|◦)?\s*C(?![A-Za-z])')
            pool={eid for eid in pool if pattern.search(self.sources[eid]['original_text'])}
        focused={eid for nid in focus_ids for eid in self._node_sources(nid)} & pool
        ordered=sorted(pool,key=lambda eid:(eid not in focused,not any(e['relation_type']=='MENTIONS_CONDITION' for e in self.by_evidence.get(eid,[])),-self.source_science_weight.get(eid,0),self.sources[eid]['paper_id'],self.sources[eid]['page_number'],eid))
        # Prefer connected, condition-rich sources; diversify without losing a
        # requested paper. Availability is checked against the exact SHA above.
        valid=[eid for eid in ordered if self.source_is_bound(eid)]
        loaded=[];per_paper=defaultdict(int)
        for eid in valid:
            pid=self.sources[eid]['paper_id']
            if len(loaded)>=max_sources:break
            if per_paper[pid]>=3 and not selected_papers and eid not in focused:continue
            loaded.append(eid);per_paper[pid]+=1
        papers=list(dict.fromkeys([self.sources[eid]['paper_id'] for eid in loaded]+sorted(selected_papers & self.papers.keys())))
        return {'query':query,'filters':filters,'pool':valid,'papers':papers,'initial_sources':loaded,
            'version':self.version,'matched_source_count':len(pool),'rejected_source_count':len(pool)-len(valid),
            'diagnostics':{'mode':'已发布图谱实体与原文来源查询','errors':[]}}

    def _node_sources(self,nid):
        if nid.startswith('EVIDENCE:'):return [nid[len('EVIDENCE:'):]] if nid[len('EVIDENCE:'):] in self.sources else []
        if nid.startswith('PAPER:'):return self.by_paper.get(nid[len('PAPER:'):],[])
        return [n[len('EVIDENCE:'):] for n in self.graph.adjacency.get(nid,()) if n.startswith('EVIDENCE:')]

    def condition_records(self,eid):
        s=self.sources[eid];path=self.root/'data/evidence/condition_evidence_records.jsonl'
        stamp=(path.stat().st_mtime_ns,path.stat().st_size) if path.is_file() else (0,0)
        key=(s['paper_id'],s['file_hash_sha256'],s['page_number'],io.norm(s['original_text']))
        return _condition_records(str(path),stamp).get(key,[])

    def entity_sources(self,value,kinds):
        result=set()
        for kind in kinds:
            for nid in self.entity_ids.get((kind,value),[]):
                result.update(n[len('EVIDENCE:'):] for n in self.graph.adjacency.get(nid,()) if n.startswith('EVIDENCE:'))
        return result

    def search(self,query,filters):
        """Reuse identity lookup and hybrid RAG; querying never invokes a model."""
        q=query.strip();needle=q.casefold();diagnostics={'mode':'稳定身份查询','errors':[]}
        eligible={pid for pid,row in self.papers.items() if filters.get('scope')!='仅Formal' or row['formal']}
        if filters.get('year'):eligible={p for p in eligible if self.metadata[p]['year']==filters['year']}
        if filters.get('paper_id'):eligible&={filters['paper_id']}
        identities=[pid for pid,row in self.papers.items() if needle and (needle==pid.casefold() or needle in (row['title']+' '+row['doi']).casefold())]
        exact=sorted(set(identities)&eligible)
        identity_query=bool(identities) or bool(re.fullmatch(r'PAPER_[A-Za-z0-9]+|(?:https?://doi.org/)?10\.\d{4,9}/\S+',q,re.I))
        ranked=[]
        if identity_query:
            ranked=exact
            if identities and not exact:diagnostics['identity_excluded_by_filters']=True
        elif q:
            from src.read_completed_context import retrieve_literature_sources
            result=retrieve_literature_sources(q,base_dir=self.root,top_k=12)
            ranked=list(dict.fromkeys(s['paper_id'] for s in result['results'] if s['paper_id'] in eligible))
            diagnostics={'mode':'现有BM25／向量混合检索 + 原文锚点','errors':result.get('errors',[])}
        else:ranked=sorted(eligible)
        # A structured filter can legitimately match documents outside the
        # hybrid top-k. This is a source query, not a relaxed Formal gate.
        structured=any(filters.get(k) for k in ['material','process','fatigue','ratio','test_temperature','heat_temperature'])
        candidates=eligible if structured and not q else set(ranked)
        pool={eid for pid in candidates for eid in self.by_paper.get(pid,[])}
        for field,kinds in [('material',{'Material'}),('process',{'ManufacturingProcess','PostTreatment','SurfaceState'}),('fatigue',{'FatigueRegime'})]:
            if filters.get(field):pool&=self.entity_sources(filters[field],kinds)
        if filters.get('ratio'):pool={eid for eid in pool if filters['ratio'] in self.ratios.get(eid,[])}
        for field,kind in [('test_temperature','test_temperature'),('heat_temperature','heat_treatment_temperature')]:
            if filters.get(field):pool&=self.temperatures[kind].get(filters[field],set())
        matched_papers={self.sources[eid]['paper_id'] for eid in pool}
        # Keep reliable Paper nodes even if they do not yet have matching sources.
        papers=[pid for pid in ranked if pid in eligible and (not structured or pid in matched_papers)]
        papers+=sorted(matched_papers-set(papers))
        rank={pid:i for i,pid in enumerate(papers)}
        terms={w for w in re.findall(r'\w+',needle) if len(w)>2}
        score=lambda eid:sum(t in self.sources[eid]['original_text'].casefold() for t in terms)
        ordered=sorted(pool,key=lambda eid:(rank.get(self.sources[eid]['paper_id'],100000),-score(eid),-self.source_science_weight.get(eid,0),self.sources[eid]['page_number'],eid))
        # Diversify the first screen across papers instead of one paper's 2000 spans.
        groups=defaultdict(list)
        for eid in ordered:groups[self.sources[eid]['paper_id']].append(eid)
        first=[]
        for round_ in range(3):
            first.extend(groups[pid][round_] for pid in papers[:6] if len(groups[pid])>round_)
        return {'query':q,'filters':dict(filters),'papers':papers,'pool':ordered,'initial_sources':first[:18],
                'version':self.version,'diagnostics':diagnostics,'matched_source_count':len(pool)}

    def source_card(self,eid):
        source=self.sources[eid];pid=source['paper_id'];row=self.papers[pid]
        entities=defaultdict(set);groups=[]
        for edge in self.by_evidence.get(eid,[]):
            for nid in [edge['source_id'],edge['target_id']]:
                n=self.graph.nodes[nid];kind=n['entity_type']
                if kind in {'Material','ManufacturingProcess','PostTreatment','SurfaceState','FatigueRegime'}:entities[kind].add(n['canonical_name'])
                if kind=='ExperimentGroup' and n['canonical_name'] not in groups:groups.append(n['canonical_name'])
        conditions={'R提及':self.ratios.get(eid,[]),'试验温度':[],'热处理温度':[],'实验组提及':groups}
        for label,kind in [('试验温度','test_temperature'),('热处理温度','heat_treatment_temperature')]:
            conditions[label]=[value for value,ids in self.temperatures[kind].items() if eid in ids]
        return {'evidence_id':eid,'paper_id':pid,'title':source['title'],**self.metadata[pid],
            'doi':source.get('doi',''),'pdf_sha256':source['file_hash_sha256'],'pdf_page':source['page_number'],
            'quote':source['original_text'],'source_status':'Formal' if row['formal'] else 'READ_COMPLETED / NOT_FORMAL',
            'l2_status':source['l2_status'],'reading_status':row['reading_status'],'entities':{k:sorted(v) for k,v in entities.items()},'conditions':conditions,
            'source_available':any(v.get('file_available',False) and v['sha256']==source['file_hash_sha256'] for v in row['versions']),
            'paper_cards':row.get('paper_cards',[]),'deepread':row.get('deepread',[])}

    def expand(self,result,display,selected_id,loaded,unfolded):
        """Only one-hop existing neighbours, inside this query's source pool."""
        item=display.get('objects',{}).get(selected_id)
        if not item:return list(loaded),list(unfolded),0
        pool=set(result['pool']);candidates=set(item.get('evidence_ids',[]))
        for nid in item.get('underlying_ids',[]):
            candidates.update(x[len('EVIDENCE:'):] for x in self.graph.adjacency.get(nid,()) if x.startswith('EVIDENCE:'))
        candidates&=pool
        if item.get('kind') in {'SourceGroup','ReportGroup','Evidence','ScientificClaim'}:
            next_ids=[eid for eid in result['pool'] if eid in candidates and eid not in unfolded][:4]
            return list(dict.fromkeys([*loaded,*next_ids]))[:MAX_SOURCES],list(dict.fromkeys([*unfolded,*next_ids]))[:MAX_SOURCES],len(candidates-set(unfolded))-len(next_ids)
        next_ids=[eid for eid in result['pool'] if eid in candidates and eid not in loaded][:6]
        return list(dict.fromkeys([*loaded,*next_ids]))[:MAX_SOURCES],list(unfolded),max(0,len(candidates-set(loaded))-len(next_ids))

    def project(self,result,loaded,unfolded=(),*,node_types=(),relation_types=(),max_nodes=MAX_NODES,max_edges=MAX_EDGES):
        max_nodes=max(1,min(MAX_NODES,int(max_nodes)));max_edges=max(0,min(MAX_EDGES,int(max_edges)))
        source_ids=[eid for eid in dict.fromkeys(loaded) if eid in set(result['pool'])][:MAX_SOURCES]
        unfolded=set(unfolded);nodes={};edges={};objects={};visible_kinds=set(KIND_LABELS)-{'ContentVersion'}
        def node(nid,kind,label,underlying=(),eids=(),**extra):
            item=nodes.setdefault(nid,{'data':{'id':nid,'kind':kind,'label':str(label),'evidence_status':'机器抽取／未独立认证',**extra}})
            obj=objects.setdefault(nid,{'id':nid,'kind':kind,'label':str(label),'underlying_ids':set(),'evidence_ids':set()})
            obj['underlying_ids'].update(underlying);obj['evidence_ids'].update(eids)
            return nid
        def projected(nid,eid):
            n=self.graph.nodes[nid];kind=n['entity_type'];s=self.sources[eid]
            if kind=='ContentVersion':return node('PAPER:'+s['paper_id'],'Paper',s['title'],['PAPER:'+s['paper_id'],nid],[eid])
            if kind not in visible_kinds:return None
            if kind=='Evidence' and eid not in unfolded:
                key='DISPLAY:SOURCE:'+stable(s['paper_id'],s['file_hash_sha256'],s['page_number'])
                return node(key,'SourceGroup',f'来源 · PDF p.{s["page_number"]}',[nid],[eid],aggregate=True)
            if kind=='ScientificClaim' and eid not in unfolded:
                role=s.get('extraction_role') or '原文'
                key='DISPLAY:REPORT:'+stable(s['paper_id'],s['file_hash_sha256'],role)
                return node(key,'ReportGroup','论文原文报告',[nid],[eid],aggregate=True)
            return node(nid,kind,n.get('canonical_name','未报告'),[nid],[eid])
        def edge(left,right,kind,eid,original=None):
            if not left or not right or left==right:return
            key='DISPLAY:REL:'+stable(left,right,kind)
            e=edges.setdefault(key,{'data':{'id':key,'source':left,'target':right,'label':RELATION_LABELS.get(kind,kind),
                'relation_type':kind,'evidence_status':'机器抽取／未独立认证','evidence_ids':[]}})
            if eid not in e['data']['evidence_ids']:e['data']['evidence_ids'].append(eid)
            obj=objects.setdefault(key,{'id':key,'kind':'Relation','label':e['data']['label'],'relation_type':kind,
                'underlying_ids':set(),'evidence_ids':set(),'source':left,'target':right})
            obj['evidence_ids'].add(eid)
            if original:obj['underlying_ids'].add(edge_id(original))
        for pid in result['papers'][:6]:node('PAPER:'+pid,'Paper',self.papers[pid]['title'],['PAPER:'+pid])
        for eid in source_ids:
            s=self.sources[eid];paper=node('PAPER:'+s['paper_id'],'Paper',s['title'],['PAPER:'+s['paper_id']],[eid])
            projected('EVIDENCE:'+eid,eid)
            for raw in self.by_evidence.get(eid,[]):
                if relation_types and raw['relation_type'] not in relation_types:continue
                left=projected(raw['source_id'],eid);right=projected(raw['target_id'],eid)
                edge(left,right,raw['relation_type'],eid,raw)
        for nid,n in nodes.items():
            obj=objects[nid]
            if n['data'].get('aggregate'):
                n['data']['label']+=f' · {len(obj["evidence_ids"])}条'
                n['data']['evidence_count']=len(obj['evidence_ids'])
            n['data']['full_label']=n['data']['label']
            n['data']['unresolved']=any(self.sources[eid]['l2_status']=='UNRESOLVED' for eid in obj['evidence_ids'])
        candidates=[n for n in nodes.values() if not node_types or n['data']['kind'] in node_types]
        type_allowed={n['data']['id'] for n in candidates}
        total_edges=sum(e['data']['source'] in type_allowed and e['data']['target'] in type_allowed for e in edges.values())
        # Reserve both endpoints with each real edge. Paper-title seed count
        # must never consume the canvas budget before sourced relations.
        valid=set();shown_edges=[]
        for e in edges.values():
            endpoints={e['data']['source'],e['data']['target']}
            if not endpoints<=type_allowed:continue
            if len(valid|endpoints)>max_nodes or len(shown_edges)>=max_edges:continue
            valid|=endpoints;shown_edges.append(e)
        for n in candidates:
            if len(valid)>=max_nodes:break
            if n['data']['kind']=='Paper':valid.add(n['data']['id'])
        shown=[n for n in candidates if n['data']['id'] in valid]
        used={eid for e in shown_edges for eid in e['data']['evidence_ids']}
        return {'nodes':shown,'edges':shown_edges,'objects':{k:{**v,'underlying_ids':sorted(v['underlying_ids']),
                'evidence_ids':sorted(v['evidence_ids'])} for k,v in objects.items() if k in valid or k in {e['data']['id'] for e in shown_edges}},
          'evidence_ids':sorted(used),'allowed_node_ids':sorted(valid),'view':'literature','version':self.version,
          'total_candidate_nodes':len(candidates),'omitted_nodes':max(0,len(candidates)-len(shown)),
          'omitted_edges':max(0,total_edges-len(shown_edges)),'source_candidate_edges':len(edges),'node_type_filtered_edges':len(edges)-total_edges,
          'unloaded_sources':max(0,len(result['pool'])-len(source_ids)), 'loaded_source_count':len(source_ids),
          'node_limit':max_nodes,'edge_limit':max_edges,'projection':'DISPLAY_AGGREGATION_NOT_NEW_SCIENTIFIC_RELATIONS'}
