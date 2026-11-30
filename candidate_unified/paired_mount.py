"""Validate an immutable paired ZIP and mount it outside the application checkout."""
from contextlib import closing
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import tempfile
import zipfile

from filelock import FileLock


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):h.update(block)
    return h.hexdigest()


def safe_name(name):
    path=PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name or path.as_posix()!=name:
        raise ValueError("Invalid member name")
    return path


def mount(archive,expected,cache):
    if len(expected)!=64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Invalid archive identity")
    cache.mkdir(parents=True,exist_ok=True)
    target=cache/expected
    with FileLock(str(cache/(expected+".lock")),timeout=300):
        if (target/".verified").is_file() and (target/".verified").read_text()==expected:return target
        if target.exists():raise ValueError("Incomplete pre-existing mount")
        if digest(archive)!=expected:raise ValueError("Archive checksum mismatch")
        stage=Path(tempfile.mkdtemp(dir=cache))
        try:
            with zipfile.ZipFile(archive) as z:
                size=sum(i.file_size for i in z.infolist())
                if size>12*1024**3 or len(z.infolist())>5000 or z.getinfo("manifest.json").file_size>4*1024**2:
                    raise ValueError("Unexpected archive size")
                m=json.loads(z.read("manifest.json"))
                if m.get("schema")!="tfc-paired-graph-rag-1" or m.get("paper_count")!=1136:
                    raise ValueError("Missing unified release contract")
                files=m["files"]
                if set(z.namelist())!=set(files)|{"manifest.json"} or len(z.namelist())!=len(files)+1:
                    raise ValueError("Archive membership mismatch")
                for name,entry in files.items():
                    p=stage/safe_name(name)
                    if z.getinfo(name).file_size!=entry["bytes"]:raise ValueError("Member size mismatch")
                    p.parent.mkdir(parents=True,exist_ok=True)
                    h=hashlib.sha256()
                    with z.open(name) as src,p.open("xb") as dst:
                        for block in iter(lambda:src.read(2**20),b""):h.update(block);dst.write(block)
                    if h.hexdigest()!=entry["sha256"]:raise ValueError("Member digest mismatch")
                (stage/"manifest.json").write_bytes(z.read("manifest.json"))
            read=lambda name:json.loads((stage/name).read_text(encoding="utf-8-sig"))
            g=safe_name(m["graph_directory"]);r=safe_name(m["extension_directory"])
            gm=read(g/"graph_manifest.json");formal=set(read("data/rag/manifest.json")["paper_ids"]);ext=set(read(r/"data/rag/manifest.json")["paper_ids"]);members=read("members.json")
            if (len(formal),len(ext),len(members))!=(407,729,1136) or formal & ext or formal|ext!={v["paper_id"] for v in members} or formal|ext!=set(gm["source_snapshot"]["paper_ids"]):
                raise ValueError("Mounted membership mismatch")
            graph_sha=digest(stage/g/"graph_manifest.json")
            index=stage/"candidate_unified/runtime"/(graph_sha+".sqlite")
            with closing(sqlite3.connect(index.as_uri()+"?mode=ro",uri=True)) as db:
                if db.execute("SELECT sha FROM meta").fetchone()!=(graph_sha,):raise ValueError("Graph index provenance mismatch")
                for table,key in (("node","nodes"),("edge","edges")):
                    if db.execute("SELECT count(*) FROM "+table).fetchone()[0]!=gm["summary"][key]:raise ValueError("Graph index count mismatch")
            (stage/".verified").write_text(expected);stage.rename(target)
        finally:
            if stage.exists():shutil.rmtree(stage)
    return target


def mounted_manifest(root):
    """Deployment-only mount marker, absent in the production checkout."""
    if not (root/".verified").is_file():
        return None
    return json.loads((root/"manifest.json").read_text(encoding="utf8"))


def require_remote_release(root):
    manifest = mounted_manifest(root)
    if (not manifest or manifest.get("stage") != "PRIVATE_CLOUD_RELEASE"
            or manifest.get("rights_status") != "CLEARED"):
        raise ValueError("Local staging archive has no remote distribution clearance")
    return root


def fetch_mount(url, expected, token, cache):
    """Use GitHub credentials only on the API host; never forward them to asset redirects."""
    import re
    from urllib.parse import urlsplit
    import requests

    if not re.fullmatch(r"https://api\.github\.com/repos/ctwaurora/TitaniumFatigueChat-Private-RAG/releases/assets/[0-9]+",url):
        raise ValueError("Unexpected private release repository")
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Invalid expected hash")
    cache.mkdir(parents=True,exist_ok=True)
    with FileLock(str(cache/(expected+".fetch.lock")),timeout=300):
        target=cache/expected
        if (target/".verified").is_file() and (target/".verified").read_text()==expected:
            return require_remote_release(target)
        session=requests.Session()
        response=session.get(url,headers={"Accept":"application/octet-stream","Authorization":"Bearer "+token},stream=True,allow_redirects=False,timeout=(8,60))
        try:
            if response.is_redirect:
                loc=response.headers["Location"];host=urlsplit(loc)
                if host.scheme!="https" or not (host.hostname or "").endswith(".githubusercontent.com"):
                    raise ValueError("Unexpected GitHub asset host")
                response.close()
                response=session.get(loc,stream=True,allow_redirects=False,timeout=(8,90))
            if response.status_code!=200:raise ValueError("Private asset HTTP "+str(response.status_code))
            with tempfile.NamedTemporaryFile(dir=cache,delete=False) as f:
                archive=Path(f.name)
            try:
                with archive.open("wb") as f:
                    for block in response.iter_content(2**20):
                        if f.tell()+len(block)>2*1024**3:raise ValueError("Unexpected compressed size")
                        f.write(block)
                return require_remote_release(mount(archive,expected,cache))
            finally:archive.unlink(missing_ok=True)
        finally:
            response.close();session.close()
