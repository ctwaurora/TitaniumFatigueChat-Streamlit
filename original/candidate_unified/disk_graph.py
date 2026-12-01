"""Read-only access to the published graph, reusing its source and projection guards."""
from collections.abc import Mapping
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import threading
from types import SimpleNamespace

from src.scientific_graph.workbench_adapter import WorkbenchAdapter, MAX_SOURCES
from src.scientific_graph.literature import active
from src.scientific_graph.ontology import ALIASES


class Lookup(Mapping):
    def __init__(self, getter):
        self.getter = getter
    def __getitem__(self, key):
        value = self.getter(key)
        if value is None:
            raise KeyError(key)
        return value
    def __iter__(self):
        raise TypeError("Unbounded graph iteration is disabled")
    def __len__(self):
        raise TypeError("Use the published manifest for graph counts")


class DiskGraph(WorkbenchAdapter):
    def __init__(self, root, directory, index, sha):
        self.root, self.directory, self.index = Path(root), Path(directory), Path(index)
        self._thread = threading.local()
        if self.db.execute("SELECT sha,version FROM meta").fetchone() != (sha,1):
            raise ValueError("Graph index version mismatch")
        manifest=json.loads((self.directory/"graph_manifest.json").read_text(encoding="utf8"))
        quality=json.loads((self.directory/"graph_quality_report.json").read_text(encoding="utf8"))
        if manifest["status"] not in ("FULL_ELIGIBLE_QUALITY_PASS","PROTOTYPE_QUALITY_PASS") or quality["quality"]["status"]!="PASS":
            raise ValueError("Graph quality check failed")
        self.version=manifest["graph_version"]
        self.snapshot=manifest["source_snapshot"]["signature"]
        with (self.directory/"unified_rows.jsonl").open(encoding="utf-8-sig") as stream:
            self.papers={r["paper_id"]:r for line in stream for r in [json.loads(line)] if r["graph_paper"]}
        from src.legacy_review_overlay import apply_to_papers
        apply_to_papers(self.papers, manifest.get('source_snapshot', {}).get('signature'))
        self.sources=Lookup(lru_cache(maxsize=256)(lambda eid:self.record("source","sources.jsonl",eid)))
        self.graph=SimpleNamespace(nodes=Lookup(lru_cache(maxsize=2048)(lambda nid:self.record("node","nodes.jsonl",nid))),
            adjacency=Lookup(lambda nid:self.column("SELECT b FROM edge WHERE a=? UNION SELECT a FROM edge WHERE b=?",nid,nid)))
        self.by_evidence=Lookup(lru_cache(maxsize=256)(lambda eid:[dict(source_id=a,target_id=b,relation_type=rel,evidence_id=eid) for a,b,rel in self.db.execute("SELECT a,b,rel FROM edge WHERE eid=?",(eid,))]))
        self.ratios=Lookup(lambda eid:self.column("SELECT value FROM ratio WHERE id=?",eid))
        self.by_paper=Lookup(lambda pid:self.column("SELECT id FROM source WHERE paper=?",pid))
        self.explorer=self

    @property
    def db(self):
        if not hasattr(self._thread,"db"):
            self._thread.db=sqlite3.connect(self.index.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
            self._thread.db.execute("PRAGMA cache_size=-4096")
            from src.mentor_rights import enabled, policy
            if enabled():
                grants = {pid for pid, row in policy().items() if row.get('cloud_full_text') is True}
                self._thread.db.create_function('mentor_searchable', 1, lambda pid: pid in grants)
        return self._thread.db

    def column(self,sql,*args):
        return [row[0] for row in self.db.execute(sql,args)]

    def record(self,table,name,key):
        row=self.db.execute("SELECT off FROM "+table+" WHERE id=?",(key,)).fetchone()
        if row:
            with (self.directory/name).open("rb") as f:
                f.seek(row[0]);result=json.loads(f.readline())
            if result["node_id" if table=="node" else "doc_id"]!=key:
                raise ValueError("Published offset binding mismatch")
            from src.mentor_rights import enabled, permits
            if table == 'node' and enabled() and result['entity_type'] != 'Paper':
                kind = result['entity_type']
                allowed = permits(result.get('paper_id'),result.get('pdf_sha256'))
                label = kind if kind in {'Evidence', 'ScientificClaim'} or (
                    kind in {'ExperimentGroup','ConditionMention'} and not allowed) else result['canonical_name']
                return {'node_id': key, 'entity_type': kind, 'canonical_name': label,
                        'paper_id': result.get('paper_id'), 'pdf_sha256': result.get('pdf_sha256')}
            return result

    def choices(self,kind):
        return sorted({self.graph.nodes[n]["canonical_name"] for n in self.column("SELECT id FROM node WHERE kind=?",kind)})

    def options(self):
        return {"materials":self.choices("Material"),"processes":sorted(set(sum((self.choices(k) for k in ("ManufacturingProcess","PostTreatment","SurfaceState")),[]))),
                "ratios":self.column("SELECT DISTINCT value FROM ratio"),"test_temperatures":self.column("SELECT DISTINCT value FROM temp WHERE kind='test_temperature'")}

    def overview_sources(self):
        from src.mentor_rights import enabled

        access_sql = ' AND mentor_searchable(s.paper)' if enabled() else ''
        overview=[]
        for kind in ("Material","ManufacturingProcess","PostTreatment","Microstructure","SurfaceState",
                     "FatigueRegime","ExperimentGroup","ConditionMention","FatigueOutcome"):
            found=0
            for nid, in self.db.execute("SELECT id FROM node WHERE kind=? ORDER BY rowid",(kind,)):
                ids=self.column("SELECT s.id FROM source s WHERE s.ok=1"+access_sql+
                    " AND s.id IN (SELECT eid FROM edge WHERE a=? UNION SELECT eid FROM edge WHERE b=?) ORDER BY s.cond DESC,s.id LIMIT 16",nid,nid)
                eid=next((i for i in ids if i not in overview),None)
                if eid:overview.append(eid);found+=1
                if found==2:break
        defects=[]
        for pattern in (r"\b(?:pores?|porosity|porosities)\b",r"\b(?:lack[- ]of[- ]fusion|lof)\b",r"\bdefects?\b"):
            match=re.compile(pattern).search
            for eid,words in self.db.execute("SELECT s.id,s.words FROM source s WHERE s.ok=1"+access_sql+" ORDER BY s.rowid"):
                if eid not in defects and match(words):defects.append(eid);break
        return overview,defects

    def query_graph(self,query="",*,material="",process="",conditions=None,paper_id="",evidence_ids=None,focus_ids=(),max_sources=18,relation=""):
        from candidate_unified.graph_presentation import canonical_query
        from src.mentor_rights import enabled

        q=re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)","",query.strip().casefold())
        aliases={a.casefold():p for p,r in self.papers.items() for a in r.get("identity_aliases",())}
        q=aliases.get(q,q).casefold()
        paper_id=aliases.get(paper_id.casefold(),paper_id)
        exact={p for p,r in self.papers.items() if q and q in (p.casefold(),r["title"].casefold(),(r.get("doi") or "").casefold())}
        clauses=[];args=[]
        def add(sql,*vals):
            clauses.append(sql);args.extend(vals)
        def entity(label,kinds):
            return self.column("SELECT id FROM node WHERE label=? AND kind IN ("+",".join("?" for k in kinds)+")",label.casefold(),*kinds)
        def entities(ids):
            # Use a JSON parameter to support arbitrarily many distinct group IDs.
            add("s.id IN (SELECT eid FROM edge WHERE a IN (SELECT value FROM json_each(?)) UNION SELECT eid FROM edge WHERE b IN (SELECT value FROM json_each(?)))",json.dumps(ids),json.dumps(ids))
        kinds=("Material","ManufacturingProcess","PostTreatment","SurfaceState","ExperimentGroup","FatigueRegime","ConditionMention","FatigueOutcome","Microstructure")
        canon=canonical_query(q)
        canon=next((k for vs in ALIASES.values() for k,names in vs.items()
                    if canon and canon in {n.casefold() for n in names}),canon)
        stable_match=self.column("SELECT id FROM node WHERE id=?",q.upper().split(':',1)[0]+':'+q.split(':',1)[1]) if ':' in q else []
        matched=stable_match or (entity(canon,kinds) if q else [])
        selected={paper_id} if paper_id else exact
        if selected:add("s.paper IN (SELECT value FROM json_each(?))",json.dumps(list(selected)))
        elif matched:entities(matched)
        elif q:
            titles=[p for p,r in self.papers.items() if q in (p+" "+r["title"]+" "+(r.get("doi") or "")).casefold()]
            from candidate_unified.graph_query_terms import source_query_terms
            terms = source_query_terms(canon)
            word_sql = " OR ".join("instr(s.words,?)" for _ in terms)
            if enabled():
                word_sql = "(mentor_searchable(s.paper) AND (" + word_sql + "))"
            add("("+word_sql+" OR s.paper IN (SELECT value FROM json_each(?)))",*terms,json.dumps(titles))
        if material:entities(entity(material,("Material",)))
        if process:entities(entity(process,("ManufacturingProcess","PostTreatment","SurfaceState")))
        if evidence_ids is not None:add("s.id IN (SELECT value FROM json_each(?))",json.dumps(list(evidence_ids)))
        if relation:add("s.id IN (SELECT eid FROM edge WHERE rel=?)",relation)
        c=conditions or {}
        if "R_ratio" in c:add("s.id IN (SELECT id FROM ratio WHERE value=?)",str(format(float(c["R_ratio"]),"g")))
        if "temperature" in c:
            regex=re.compile(r"(?<![\d.])"+re.escape(format(float(c["temperature"]),"g"))+r"\s*(?:°|◦)?\s*c(?![a-z])")
            self.db.create_function("match_temp",1,lambda t:bool(regex.search(t)))
            add("match_temp(s.words)")
        focused=list({eid for nid in focus_ids for eid in self._node_sources(nid)})
        preferred_policy = "mentor_searchable(s.paper) DESC," if enabled() else ""
        sql=("SELECT s.id,s.paper,s.ok FROM source s"+(" WHERE "+" AND ".join(clauses) if clauses else "")
             +" ORDER BY s.id IN (SELECT value FROM json_each(?)) DESC,"+preferred_policy+"s.cond DESC,s.w DESC,s.paper,s.page,s.id")
        pool=[];initial=[];seen={};papers=[];reject=0
        for eid,p,ok in self.db.execute(sql,(*args,json.dumps(focused))):
            if not ok:reject+=1;continue
            pool.append(eid)
            if len(initial)<min(max_sources,MAX_SOURCES) and (selected or eid in focused or seen.get(p,0)<3):
                initial.append(eid);seen[p]=seen.get(p,0)+1
                if p not in papers:papers.append(p)
        return {"pool":pool,"initial_sources":initial,"papers":list(dict.fromkeys([*sorted(selected & self.papers.keys()),*papers])),
                "matched_entities":matched,"rejected_source_count":reject,"version":self.version}

    def source_card(self,eid):
        from src.evidence_state import authoritative_state
        from candidate_unified.method_mentions import loading_mentions, ratio_mentions
        source=self.sources[eid];pid=source["paper_id"];paper=self.papers[pid];entities={};groups=[]
        for edge in self.by_evidence[eid]:
            for key in ("source_id","target_id"):
                n=self.graph.nodes[edge[key]];k=n["entity_type"];v=n["canonical_name"]
                if k in ("Material","ManufacturingProcess","PostTreatment","SurfaceState","FatigueRegime"):entities.setdefault(k,set()).add(v)
                if k=="ExperimentGroup" and v not in groups:groups.append(v)
        conditions={"R数值原文提及（类型未必明确）":self.ratios[eid],
                    "R类型化原文提及（未归属实验组）":ratio_mentions(source["original_text"]),
                    "加载方法原文提及（未归属实验组）":loading_mentions(source["original_text"]),
                    "实验组提及":groups}
        for key,kind in (("试验温度","test_temperature"),("热处理温度","heat_treatment_temperature")):
            conditions[key]=self.column("SELECT DISTINCT value FROM temp WHERE id=? AND kind=?",eid,kind)
        return dict(paper_id=pid,title=source["title"],doi=source.get("doi"),pdf_page=source["page_number"],pdf_sha256=source["file_hash_sha256"],quote=source["original_text"],l2_status=source["l2_status"],evidence_state=authoritative_state(source),source_status="Formal" if paper["formal"] else "READ_COMPLETED / NOT_FORMAL",entities={k:sorted(v) for k,v in entities.items()},conditions=conditions)


@lru_cache(maxsize=1)
def _shared(root,directory,index,sha):
    return DiskGraph(root,directory,index,sha)


def get_adapter(base_dir):
    root=Path(base_dir)
    import os
    from src.mentor_rights import enabled as mentor_enabled
    from candidate_unified.paired_mount import mounted_manifest
    m=mounted_manifest(root)
    directory=root/m["graph_directory"] if m else active(root)
    sha=hashlib.sha256((directory/"graph_manifest.json").read_bytes()).hexdigest()
    published_runtime = m or mentor_enabled() or bool(os.environ.get('TFC_PAGE_OVERLAY'))
    index=(root/"candidate_unified/runtime" if published_runtime else Path(__file__).parent/"runtime")/(sha+".sqlite")
    return _shared(root,directory,index,sha)

