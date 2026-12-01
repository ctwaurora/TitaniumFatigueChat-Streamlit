"""Read the immutable Community Cloud snapshot with bounded resources."""
from contextlib import closing
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import zipfile

from filelock import FileLock

from candidate_unified.compliant_cloud_store import fetch_asset, digest

SOURCE_COMMIT='6c2db9b864d6905bce20c7fd623596113f2456f0'

WORD=re.compile(r'[a-zA-Z][a-zA-Z0-9+-]{1,}|[\u3400-\u9fff]{2,}')
ID=re.compile(r'(?:PAPER_|PENDING_|INCOMING_|SHA256_)[a-zA-Z0-9_-]+')
PAGE=re.compile(r'(?:PDF\s*(?:p\.?|物理第)?\s*|物理第\s*)(\d+)',re.I)


def mount(index_url,index_sha,token):
    for value,label in ((index_url,'index URL'),(index_sha,'index digest'),(token,'token')):
        if not value.strip():
            raise ValueError(f'No RELEASE {label} configured')
    cache=Path(tempfile.gettempdir())/'tfc-community-cloud'
    index_path=fetch_asset(index_url,index_sha,token,cache/(index_sha+'.json'),limit=2*1024**2)
    index=json.loads(index_path.read_text(encoding='utf8'))
    if index['schema']!=1:
        raise ValueError('Unexpected cloud asset index version')
    asset=index['core']
    archive=fetch_asset(asset['url'],asset['sha256'],token,cache/(asset['sha256']+'.zip'),
                        expected_size=asset['bytes'])
    destination=cache/asset['sha256']
    destination.mkdir(exist_ok=True)
    with FileLock(str(destination/'mount.lock'),timeout=240):
        db=destination/'corpus.sqlite3'
        manifest=destination/'core.json'
        ready=destination/'ready'
        verified=(ready.is_file() and ready.read_text(encoding='ascii')==asset['sha256']
                  and db.is_file() and manifest.is_file()
                  and digest(db)==json.loads(manifest.read_text(encoding='utf8'))['core_sha256'])
        if not verified:
            with zipfile.ZipFile(archive) as packaged:
                if set(packaged.namelist())!={'corpus.sqlite3','core.json'} or len(packaged.namelist())!=2:
                    raise ValueError('Unexpected core archive members')
                for name in packaged.namelist():
                    member=packaged.getinfo(name)
                    if member.file_size>900*1024**2:
                        raise ValueError('Unexpected dataset size')
                    with packaged.open(member) as source,(destination/name).open('wb') as out:
                        shutil.copyfileobj(source,out,1024*1024)
            if digest(db)!=json.loads(manifest.read_text(encoding='utf8'))['core_sha256']:
                raise ValueError('Core data hash mismatch')
            ready.write_text(asset['sha256'],encoding='ascii')
    return Store(db,json.loads(manifest.read_text(encoding='utf8')),index['pdf'],token,cache)


class Store:
    def __init__(self,path,manifest,assets,token='',cache=None):
        self.path=Path(path)
        if manifest['schema']!=1 or manifest['accepted_commit']!=SOURCE_COMMIT:
            raise ValueError('Unrecognized scientific snapshot')
        self.manifest=manifest
        self.cache=cache or self.path.parent
        self.token=token
        self.pdf_index={pid:(item,entry) for item in assets for pid,entry in item['members'].items()}
        with self.connect() as db:
            self.papers={p:dict(json.loads(raw),paper_id=p) for p,raw in db.execute('SELECT id,payload FROM papers')}
        for k, expected in [('papers',len(self.papers)),('paper_pdf',len(self.pdf_index))]:
            if manifest['counts'][k]!=expected:
                raise ValueError('Dataset manifest count mismatch: '+k)
        if set(self.pdf_index)!={p for p,r in self.papers.items() if r['cloud_pdf']}:
            raise ValueError('PDF policy / manifest mismatch')

    def connect(self):
        db=sqlite3.connect(self.path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
        db.row_factory=sqlite3.Row
        db.execute('PRAGMA cache_size=-3072')
        return closing(db)

    def search(self,question,layer='page',limit=8):
        from src.research_topics import expand_topic_query
        subjects={m.group().casefold() for m in ID.finditer(question)}
        q=question.casefold()
        targets={pid for pid,p in self.papers.items() if pid.casefold() in subjects
                 or (p.get('doi') and p['doi'].casefold() in q)
                 or (len(p['title'])>25 and p['title'].casefold() in q)}
        eligible={p for p in targets if self.papers[p]['cloud_full_text']}
        wanted=PAGE.search(question)
        if targets and not eligible:
            return []
        literals=list(dict.fromkeys(w.casefold() for w in WORD.findall(expand_topic_query(question))
                                     if w.casefold() not in {'what','which','the','are','were','with','from','of','for','and','pdf'}))[:22]
        selection=' AND p.pid IN (SELECT value FROM json_each(?))' if eligible else ''
        with self.connect() as db:
            if wanted and eligible:
                return [dict(r) for r in db.execute('SELECT * FROM pages p WHERE p.layer=? AND p.page=?'+selection+' LIMIT ?',
                                                  (layer,int(wanted[1]),json.dumps(sorted(eligible)),limit))]
            found=[]
            if literals:
                expr=' OR '.join('"'+x+'"' for x in literals)
                arguments=[expr,layer]+([json.dumps(sorted(eligible))] if eligible else [])+[max(limit*4,16)]
                found=db.execute('SELECT p.* FROM terms JOIN pages p ON p.rowid=terms.rowid WHERE terms MATCH ?'
                                 ' AND p.layer=?'+selection+' ORDER BY bm25(terms,3,1) LIMIT ?',arguments).fetchall()
            if not found and eligible:
                found=db.execute('SELECT * FROM pages p WHERE p.layer=?'+selection+' ORDER BY p.page LIMIT ?',
                                 (layer,json.dumps(sorted(eligible)),limit)).fetchall()
            seen=set()
            hits=[]
            for r in found:
                key=(r['pid'],r['page'])
                if key in seen:
                    continue
                seen.add(key)
                hits.append(dict(r))
                if len(hits)==limit:
                    break
            return hits

    def graph(self,question,limit=45):
        q=question.strip()
        with self.connect() as db:
            paper=next((p for p,row in self.papers.items() if q.casefold() in
                       {p.casefold(),str(row['doi']).casefold(),row['title'].casefold()}),None)
            if paper:
                ids=[r[0] for r in db.execute('SELECT id FROM nodes WHERE pid=? AND kind=? LIMIT 10',(paper,'Paper'))]
                links=db.execute('SELECT * FROM links WHERE pid=? ORDER BY page,kind LIMIT ?',(paper,limit)).fetchall()
            else:
                ids=[r[0] for r in db.execute('SELECT id FROM nodes WHERE label LIKE ? '
                    'AND kind NOT IN (\'Evidence\',\'ScientificClaim\') LIMIT 12',('%'+q+'%',))]
                encoded=json.dumps(ids)
                links=db.execute('SELECT * FROM links WHERE a IN (SELECT value FROM json_each(?)) '
                    'OR b IN (SELECT value FROM json_each(?)) LIMIT ?',(encoded,encoded,limit)).fetchall()
            ids.extend(n for r in links for n in (r['a'],r['b']))
            nodes=db.execute('SELECT * FROM nodes WHERE id IN (SELECT value FROM json_each(?))',(json.dumps(ids),)).fetchall()
        visible={r['id'] for r in nodes}
        return [dict(r) for r in nodes],[dict(r) for r in links if r['a'] in visible and r['b'] in visible]

    def pdf_path(self,pid):
        if not self.papers[pid]['cloud_pdf']:
            raise PermissionError('PDF not cleared')
        spec,entry=self.pdf_index[pid]
        expected=entry['sha']
        if expected!=self.papers[pid]['pdf_sha256'] or not re.fullmatch('[a-f0-9]{64}',expected):
            raise ValueError('PDF policy version mismatch')
        if entry['bytes']>96*1024**2:
            raise ValueError('PDF too large for cloud preview')
        result=self.cache/'pdf'/f'{expected}.pdf'
        result.parent.mkdir(parents=True,exist_ok=True)
        with FileLock(str(result)+'.lock',timeout=180):
            if result.is_file() and result.stat().st_size==entry['bytes'] and digest(result)==expected:
                return result
            local=self.cache/spec['file']
            if self.token:
                local=fetch_asset(spec['url'],spec['sha256'],self.token,
                                  self.cache/(spec['sha256']+'.zip'),expected_size=spec['bytes'])
            with zipfile.ZipFile(local) as archive:
                member=archive.getinfo(pid+'.pdf')
                if member.file_size!=entry['bytes']:
                    raise ValueError('PDF ZIP length mismatch')
                partial=result.with_suffix('.part')
                try:
                    with archive.open(member) as source,partial.open('wb') as target:
                        shutil.copyfileobj(source,target,1024*1024)
                    if digest(partial)!=expected:
                        raise ValueError('PDF digest mismatch')
                    partial.replace(result)
                finally:
                    if partial.exists():
                        partial.unlink()
        return result
