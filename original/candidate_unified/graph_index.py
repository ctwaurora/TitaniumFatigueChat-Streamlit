"""Build a version-bound SQLite access index over the published JSONL streams."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from src.scientific_graph.workbench_adapter import ratio_values


def rows(path):
    with path.open("rb") as reader:
        while True:
            offset = reader.tell()
            line = reader.readline()
            if not line:
                return
            if line.strip():
                yield offset, json.loads(line)


def build_index(graph, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        work = Path(tmp.name)
    db = sqlite3.connect(work)
    try:
        db.executescript("""
            PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-24576;
            CREATE TABLE node(id TEXT PRIMARY KEY,kind TEXT,label TEXT,off INTEGER);
            CREATE TABLE edge(a TEXT,b TEXT,rel TEXT,eid TEXT);
            CREATE TABLE source(id TEXT PRIMARY KEY,paper TEXT,page INTEGER,off INTEGER,words TEXT,ok INTEGER,w INTEGER DEFAULT 0,cond INTEGER DEFAULT 0);
            CREATE TABLE ratio(id TEXT,value TEXT);
            CREATE TABLE temp(id TEXT,kind TEXT,value TEXT);
            CREATE TABLE meta(sha TEXT,version INTEGER);
        """)
        manifest=json.loads((graph/"graph_manifest.json").read_text(encoding="utf8"))
        versions={r["paper_id"]:{v["sha256"] for v in r["versions"] if v["file_available"]} for _,r in rows(graph/"unified_rows.jsonl") if r["graph_paper"]}
        db.execute("CREATE TABLE binding(id TEXT PRIMARY KEY,paper TEXT,sha TEXT)")
        for off,n in rows(graph/"nodes.jsonl"):
            db.execute("INSERT INTO node VALUES(?,?,?,?)",(n["node_id"],n["entity_type"],n["canonical_name"].casefold() if n["entity_type"] not in ("Evidence","ScientificClaim") else "",off))
            if n["entity_type"] in ("ScientificClaim","ExperimentGroup","ContentVersion"):
                db.execute("INSERT INTO binding VALUES(?,?,?)",(n["node_id"],n.get("paper_id"),n.get("pdf_sha256")))
        db.executemany("INSERT INTO edge VALUES(?,?,?,?)",((r["source_id"],r["target_id"],r["relation_type"],r.get("evidence_id")) for _,r in rows(graph/"edges.jsonl")))
        db.execute("CREATE TABLE provenance(id TEXT PRIMARY KEY,sha TEXT)")
        for off,s in rows(graph/"sources.jsonl"):
            eid=s["doc_id"];quote=s["original_text"];sha=s["file_hash_sha256"];p=s["paper_id"];page=s["page_number"]
            ok=isinstance(page,int) and page>0 and bool(quote) and sha in versions.get(p,()) and hashlib.sha256(quote.encode()).hexdigest()==s["source_text_hash"]
            db.execute("INSERT INTO source(id,paper,page,off,words,ok) VALUES(?,?,?,?,?,?)",(eid,p,page,off,quote.casefold(),int(ok)))
            db.execute("INSERT INTO provenance VALUES(?,?)",(eid,sha))
            db.executemany("INSERT INTO ratio VALUES(?,?)",((eid,v) for v in ratio_values(quote)))
            conditions=s.get("experimental_conditions") or {}
            for field,role in (("test_temperature","TEST"),("heat_treatment_temperature","HEAT_TREATMENT")):
                if conditions.get(field) is not None and (conditions.get("temperature_role")==role or role=="HEAT_TREATMENT"):
                    db.execute("INSERT INTO temp VALUES(?,?,?)",(eid,field,str(conditions[field])))
            for c in s.get("model_proposed_conditions_unverified") or []:
                if c.get("kind") in ("test_temperature","heat_treatment_temperature") and c.get("raw_text") and c["raw_text"] in quote:
                    db.execute("INSERT INTO temp VALUES(?,?,?)",(eid,c["kind"],c["raw_text"]))
        db.executescript("""
          CREATE INDEX ea ON edge(a); CREATE INDEX eb ON edge(b); CREATE INDEX ee ON edge(eid);
          CREATE INDEX nl ON node(kind,label); CREATE INDEX sp ON source(paper); CREATE INDEX rv ON ratio(value,id); CREATE INDEX ri ON ratio(id); CREATE INDEX ti ON temp(id);
          CREATE TEMP TABLE invalid AS SELECT DISTINCT s.id FROM source s JOIN provenance p ON p.id=s.id JOIN edge e ON e.eid=s.id JOIN node n ON n.id IN(e.a,e.b) LEFT JOIN binding x ON x.id=n.id
          WHERE (n.kind='Paper' AND n.id!='PAPER:'||s.paper) OR (n.kind='Evidence' AND n.id!='EVIDENCE:'||s.id)
          OR (n.kind IN ('ScientificClaim','ExperimentGroup','ContentVersion') AND x.paper IS NOT s.paper)
          OR (n.kind IN ('ExperimentGroup','ContentVersion') AND x.sha IS NOT p.sha);
          UPDATE source SET ok=0 WHERE id IN (SELECT id FROM invalid);
          UPDATE source SET w=(SELECT coalesce(sum(CASE rel WHEN 'HAS_GROUP_MENTION' THEN 4 WHEN 'MENTIONS_CONDITION' THEN 2 ELSE 0 END),0) FROM edge WHERE eid=source.id),cond=EXISTS(SELECT 1 FROM edge WHERE eid=source.id AND rel='MENTIONS_CONDITION');
          DROP TABLE provenance; DROP TABLE binding;
        """)
        for table,key in (("node","nodes"),("edge","edges")):
            if db.execute("SELECT count(*) FROM "+table).fetchone()[0]!=manifest["summary"][key]:
                raise ValueError("Graph count mismatch: "+table)
        db.execute("INSERT INTO meta VALUES(?,1)",(hashlib.sha256((graph/"graph_manifest.json").read_bytes()).hexdigest(),))
        db.commit();db.close();os.replace(work,output)
    finally:
        db.close();work.unlink(missing_ok=True)
