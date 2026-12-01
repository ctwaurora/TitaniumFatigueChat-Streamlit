"""Authenticated, hash-pinned transport for the original application's data."""
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from urllib.parse import urlsplit
import zipfile

from filelock import FileLock
import requests

API='https://api.github.com/repos/ctwaurora/TitaniumFatigueChat-Private-RAG/releases/assets/'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def fetch(spec,token,cache):
    expected=spec['sha256'];size=spec['bytes'];url=spec['url']
    if not url.startswith(API) or not url[len(API):].isdigit():raise ValueError('PRIVATE_ASSET_ORIGIN')
    if len(expected)!=64 or not 0<size<=512*2**20:raise ValueError('PRIVATE_ASSET_MANIFEST')
    result=cache/expected
    cache.mkdir(parents=True,exist_ok=True)
    with FileLock(str(result)+'.lock',timeout=600):
        if result.is_file() and result.stat().st_size==size and digest(result)==expected:return result
        with requests.Session() as s:
            s.trust_env=False
            response=s.get(url,headers={'Authorization':'Bearer '+token,'Accept':'application/octet-stream',
                'X-GitHub-Api-Version':'2022-11-28'},stream=True,allow_redirects=False,timeout=(15,120))
            if response.is_redirect:
                location=response.headers['Location'];parts=urlsplit(location)
                response.close()
                if parts.scheme!='https' or parts.username or parts.port not in (None,443) or parts.hostname not in {'release-assets.githubusercontent.com','objects.githubusercontent.com'}:
                    raise ValueError('PRIVATE_ASSET_REDIRECT')
                response=s.get(location,stream=True,allow_redirects=False,timeout=(15,120))
            with closing(response):
                if response.status_code!=200:raise RuntimeError('PRIVATE_ASSET_HTTP_'+str(response.status_code))
                partial=result.with_suffix('.part');h=hashlib.sha256();total=0
                with partial.open('wb') as out:
                    for block in response.iter_content(2**20):
                        total+=len(block)
                        if total>size:raise ValueError('PRIVATE_ASSET_TOO_LONG')
                        h.update(block);out.write(block)
                if total!=size or h.hexdigest()!=expected:raise ValueError('PRIVATE_ASSET_HASH')
                partial.replace(result)
    return result


class Parts(io.RawIOBase):
    def __init__(self,parts):self.parts=iter(parts);self.current=None
    def readable(self):return True
    def readinto(self,b):
        while True:
            if self.current is None:
                try:self.current=next(self.parts).open('rb')
                except StopIteration:return 0
            count=self.current.readinto(b)
            if count:return count
            self.current.close();self.current=None
    def close(self):
        if self.current:self.current.close()
        super().close()


def mount(index_spec,token,cache=None):
    cache=Path(cache or Path(tempfile.gettempdir())/'tfc-original-cloud')
    index=json.loads(fetch(index_spec,token,cache).read_text(encoding='utf8'))
    if index['schema']!='tfc-original-assets-1':raise ValueError('SNAPSHOT_SCHEMA')
    destination=cache/index['manifest_sha256'];destination.mkdir(exist_ok=True)
    with FileLock(str(destination)+'.lock',timeout=1200):
        ready=destination/'READY'
        if not ready.is_file():
            paths=[fetch(part,token,cache) for part in index['parts']]
            with io.BufferedReader(Parts(paths)) as stream,tarfile.open(fileobj=stream,mode='r|gz') as package:
                seen=set()
                for member in package:
                    relative=PurePosixPath(member.name)
                    if not member.isfile() or relative.is_absolute() or '..' in relative.parts or '\\' in member.name or member.name in seen:
                        raise ValueError('UNSAFE_ARCHIVE_MEMBER')
                    target=destination.joinpath(*relative.parts)
                    if not target.resolve().is_relative_to(destination.resolve()):raise ValueError('ARCHIVE_PATH_ESCAPE')
                    seen.add(member.name);target.parent.mkdir(parents=True,exist_ok=True)
                    with package.extractfile(member) as source,target.open('wb') as out:shutil.copyfileobj(source,out,2**20)
            manifest=destination/'cloud-manifest.json'
            if digest(manifest)!=index['manifest_sha256']:raise ValueError('SNAPSHOT_MANIFEST_HASH')
            actual=json.loads(manifest.read_text(encoding='utf8'))
            if seen!=set(actual['files'])|{'cloud-manifest.json'}:raise ValueError('SNAPSHOT_MEMBERSHIP')
            for relative,spec in actual['files'].items():
                p=destination/relative
                if p.stat().st_size!=spec['bytes'] or digest(p)!=spec['sha256']:raise ValueError('SNAPSHOT_FILE_HASH: '+relative)
            ready.write_text(index['manifest_sha256'],encoding='ascii')
        elif ready.read_text(encoding='ascii')!=index['manifest_sha256']:
            raise ValueError('SNAPSHOT_READY_IDENTITY')
    return destination,PDFs(index['pdf'],token,cache,destination)


class PDFs:
    def __init__(self,assets,token,cache,root):
        self.token,self.cache=token,cache
        policy=json.loads((root/'cloud/rights.json').read_text(encoding='utf8'))
        eligible={r['paper_id']:r['pdf_sha256'] for r in policy['documents'] if r['cloud_pdf']}
        self.by_sha={}
        for spec in assets:
            for pid,entry in spec['members'].items():
                if eligible.get(pid)!=entry['sha']:raise ValueError('PDF_POLICY_VERSION')
                self.by_sha[entry['sha']]=(pid,spec,entry)
        if set(eligible.values())!=set(self.by_sha):raise ValueError('PDF_MEMBERSHIP')

    def path(self,sha):
        pid,spec,entry=self.by_sha[sha];result=self.cache/'pdf'/(sha+'.pdf')
        result.parent.mkdir(exist_ok=True)
        with FileLock(str(result)+'.lock',timeout=300):
            if result.is_file() and result.stat().st_size==entry['bytes'] and digest(result)==sha:return result
            archive=fetch(spec,self.token,self.cache)
            with zipfile.ZipFile(archive) as z:
                member=z.getinfo(pid+'.pdf')
                if member.file_size!=entry['bytes']:raise ValueError('PDF_SIZE')
                with z.open(member) as source,result.open('wb') as out:shutil.copyfileobj(source,out,2**20)
            if digest(result)!=sha:raise ValueError('PDF_HASH')
        return result
