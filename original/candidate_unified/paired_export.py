"""Export the existing Formal + extension + graph as a paired private staging archive."""
import hashlib
import json
from pathlib import Path
import os
import tempfile
import zipfile

from src.serving_generation import pin_request


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):h.update(block)
    return h.hexdigest()


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def export_pair(root,output):
    root=root.resolve()
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with pin_request(root) as pair:
        g,r=pair.graph,pair.extension
        gm=load(g/"graph_manifest.json")
        formal=set(load(root/"data/rag/manifest.json")["paper_ids"])
        extension=set(load(r/"data/rag/manifest.json")["paper_ids"])
        if formal & extension or formal|extension!=set(gm["source_snapshot"]["paper_ids"]):
            raise ValueError("Published RAG/graph identity mismatch")
        summary=load(root/"data/system/unified_literature_summary.json")
        if summary["graph_version"]!=gm["graph_version"] or summary["production_papers"]!=len(formal|extension):
            raise ValueError("Mixed serving generations")
        members=[]
        with (g/"unified_rows.jsonl").open(encoding="utf-8-sig") as f:
            for line in f:
                row=json.loads(line)
                if not row["graph_paper"]:continue
                members.append(dict(paper_id=row["paper_id"],partition="formal" if row["paper_id"] in formal else "extension",
                    title=row["title"],doi=row["doi"],reading_status=row["reading_status"],
                    source_pdf_versions=[v["sha256"] for v in row["versions"]],pdf_access="SOURCE_LINK_ONLY",
                    source_url="https://doi.org/"+row["doi"] if row.get("doi") else None))
        if {p["paper_id"] for p in members}!=formal|extension or len(members)!=len(formal|extension):
            raise ValueError("Published row mismatch")
        files=[]
        for folder in (g,r,root/"data/rag"):
            files.extend((p.relative_to(root).as_posix(),p) for p in sorted(folder.rglob("*")) if p.is_file())
        for name in ("data/system/unified_literature_summary.json","data/system/active_formal_registry.jsonl","data/system/pdf_path_aliases.json","data/system/active_formal_dataset_manifest.json","data/evidence/condition_evidence_records.jsonl"):
            p=root/name
            if p.is_file():files.append((name,p))
        index=root/"candidate_unified/runtime"/(sha(g/"graph_manifest.json")+".sqlite")
        files.append(("candidate_unified/runtime/"+index.name,index))
        metadata={"schema":"tfc-paired-graph-rag-1","stage":"PRIVATE_LOCAL_STAGING","paper_count":len(members),"formal":len(formal),"extension":len(extension),
            "counts":{"nodes":summary["nodes"],"edges":summary["edges"]},"graph_version":gm["graph_version"],"graph_directory":g.relative_to(root).as_posix(),
            "extension_directory":r.relative_to(root).as_posix(),"source_generation":sha(root/"data/system/serving_generation.json"),"pdf_files":0,
            "rights_status":"Per-version distribution grants for full-page RAG and graph source payloads have not been established",
            "files":{}}
        with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as tmp:part=Path(tmp.name)
        try:
            with zipfile.ZipFile(part,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
                for name,p in files:
                    h=hashlib.sha256()
                    with p.open("rb") as src,z.open(name,"w",force_zip64=True) as dst:
                        for block in iter(lambda:src.read(2**20),b""):h.update(block);dst.write(block)
                    metadata["files"][name]={"sha256":h.hexdigest(),"bytes":p.stat().st_size}
                data=json.dumps(members,ensure_ascii=False,sort_keys=True).encode()
                metadata["files"]["members.json"]={"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}
                z.writestr("members.json",data)
                z.writestr("manifest.json",json.dumps(metadata,indent=2))
            with zipfile.ZipFile(part) as z:
                for name,entry in metadata["files"].items():
                    h=hashlib.sha256()
                    with z.open(name) as f:
                        for block in iter(lambda:f.read(2**20),b""):h.update(block)
                    if h.hexdigest()!=entry["sha256"]:raise ValueError("Archive verification failed")
            os.replace(part,output)
        finally:part.unlink(missing_ok=True)
        return {**metadata,"archive_sha256":sha(output),"archive_bytes":output.stat().st_size}
