"""Deployment wiring for the byte-identical accepted mentor application.

The original source is under original/. This module changes paths, immutable
storage and lazy PDF transport. It does not replace pages or scientific skills.
"""
from contextlib import contextmanager
from functools import lru_cache
import ast
import base64
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading

CODE = Path(__file__).resolve().parent / 'original'
ROOT = None
MANIFEST = None
PDF = None
_installed = False
_lock = threading.RLock()


def relocate(value):
    if isinstance(value, str):
        normalized = value.replace('\\', '/')
        mounted = str(ROOT).replace('\\', '/').rstrip('/')
        if normalized.casefold() == mounted.casefold() or normalized.casefold().startswith(mounted.casefold() + '/'):
            return value
        origin = MANIFEST['source_root'].replace('\\', '/').rstrip('/')
        if normalized.casefold().startswith(origin.casefold() + '/'):
            return str(ROOT / normalized[len(origin)+1:])
        return value
    if isinstance(value, dict): return {k:relocate(v) for k,v in value.items()}
    if isinstance(value, list): return [relocate(v) for v in value]
    return value


@contextmanager
def immutable_session(base_dir, *, write=False, timeout=None):
    if write: raise PermissionError('PUBLISHED_SNAPSHOT_IS_IMMUTABLE')
    if not Path(base_dir).resolve().is_relative_to(ROOT):
        raise ValueError('UNEXPECTED_SNAPSHOT_ROOT')
    with _lock: yield


def _source_root_expression(node, filename):
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='Path' and len(node.args)==1 and isinstance(node.args[0],ast.Name) and node.args[0].id=='__file__': return filename
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='resolve' and not node.args:
        value=_source_root_expression(node.func.value,filename);return value.resolve() if value else None
    if isinstance(node,ast.Attribute) and node.attr=='parent':
        value=_source_root_expression(node.value,filename);return value.parent if value else None
    if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Attribute) and node.value.attr=='parents' and isinstance(node.slice,ast.Constant):
        value=_source_root_expression(node.value.value,filename);return value.parents[node.slice.value] if value else None
    return None


class Paths(ast.NodeTransformer):
    def __init__(self,name,filename):self.name,self.filename=name,filename
    def visit_Assign(self,node):
        names={t.id for t in node.targets if isinstance(t,ast.Name)}
        if names & {'BASE_DIR','ROOT','PROJECT_ROOT'} and _source_root_expression(node.value,self.filename)==CODE:
            node.value=ast.copy_location(ast.Call(func=ast.Name(id='Path',ctx=ast.Load()),args=[ast.Constant(str(ROOT))],keywords=[]),node.value)
        elif self.name in ('candidate_unified.rag_postings','rag_postings') and names=={'cache'}:
            node.value=ast.copy_location(ast.Call(func=ast.Name(id='Path',ctx=ast.Load()),args=[ast.Constant(str(ROOT/'candidate_unified/runtime'))],keywords=[]),node.value)
        return self.generic_visit(node)
    def visit_Call(self,node):
        if self.name=='__tfc_ui__' and isinstance(node.func,ast.Attribute) and node.func.attr=='insert' and ast.unparse(node.func.value)=='sys.path' and len(node.args)==2 and ast.unparse(node.args[1])=='str(BASE_DIR)':
            node.args[1]=ast.Constant(str(CODE))
        return self.generic_visit(node)
    def visit_Constant(self,node):
        if os.environ.get('TFC_COMMUNITY_CLOUD')=='1' and self.name in ('__tfc_ui__','candidate_unified.session_pdf','session_pdf') and isinstance(node.value,str):
            value=node.value.replace('href="/_tfc/','href="/~/+/_tfc/').replace('href="/?workspace=','href="/~/+/?workspace=')
            if self.name in ('candidate_unified.session_pdf','session_pdf') and value.startswith('/_tfc/'):
                value='/~/+'+value
            node.value=value
        return node


def compile_original(name,path):
    tree=Paths(name,path).visit(ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path)))
    ast.fix_missing_locations(tree)
    return compile(tree,str(path),'exec')


def adapt(name,m):
    if name=='src.local_state_io':m.publication_session=immutable_session
    elif name=='candidate_unified.web_session' and os.environ.get('TFC_COMMUNITY_CLOUD')=='1':
        # Cloud scopes proxied Set-Cookie paths under /~/+/. __Host- cookies
        # require Path=/ and are therefore rejected by the browser. Keep
        # Secure, HttpOnly, SameSite=Strict and no Domain from the original.
        m.COOKIE='__Secure-tfc-cloud-session'
        m.FORM_COOKIE='__Secure-tfc-cloud-form'
        original_boundary=m.SessionBoundary
        class CloudSessionBoundary(original_boundary):
            async def __call__(self,scope,receive,send):
                trace=scope['type']=='http' and scope.get('path','').startswith('/_tfc/')
                if trace:
                    print('TFC_AUTH_REQUEST',scope.get('method'),scope.get('path'),
                        'cookie_names',sorted(m.HTTPConnection(scope).cookies),
                        'header_names',sorted(k.decode('latin1') for k,v in scope['headers']),flush=True)
                # Community Cloud still probes the pre-1.57 health URL.
                # Route it to Streamlit's real readiness check; keep every
                # application and PDF route behind the original session gate.
                if scope['type']=='http' and scope.get('path')=='/healthz':
                    scope={**scope,'path':'/_stcore/health','raw_path':b'/_stcore/health'}
                async def cloud_send(message):
                    if message['type']=='http.response.start':
                        if trace: print('TFC_AUTH_RESPONSE',message['status'],flush=True)
                        headers=[]
                        for key,value in message['headers']:
                            if key.lower()==b'location' and value.startswith(b'/') and not value.startswith((b'//',b'/~/+/')):
                                value=b'/~/+'+value
                            headers.append((key,value))
                        message={**message,'headers':headers}
                    await send(message)
                try:
                    return await super().__call__(scope,receive,cloud_send)
                except Exception:
                    import traceback
                    traceback.print_exc()
                    raise
        m.SessionBoundary=CloudSessionBoundary
        original_valid_form=m._valid_form
        def cloud_valid_form(connection,values):
            public='https://titaniumfatiguechat-full.streamlit.app'
            origin=connection.headers.get('origin','')
            saved=connection.cookies.get(m.FORM_COOKIE,'')
            sent=values.get('csrf','')
            print('TFC_FORM_CHECK',{'origin':origin,'host':connection.headers.get('host',''),
                'cookie_present':bool(saved),'token_equal':bool(saved and m.hmac.compare_digest(saved,sent))},flush=True)
            if origin==public:
                # The Cloud reverse proxy replaces Host with its upstream.
                # Accept only this configured public origin, and still run
                # the original double-submit token check unchanged.
                headers=[(k,v) for k,v in connection.scope['headers'] if k.lower()!=b'host']
                headers.append((b'host',b'titaniumfatiguechat-full.streamlit.app'))
                connection=m.HTTPConnection({**connection.scope,'headers':headers})
            return original_valid_form(connection,values)
        m._valid_form=cloud_valid_form
        html_response=m._html
        def cloud_html(body,status=200):
            body=body.replace('action="/_tfc/','action="/~/+/_tfc/').replace('href="/"','href="/~/+/"')
            # The Cloud shell hides its iframe until the normal Streamlit
            # GUEST_READY handshake. Keep the original login HTML and send
            # only that readiness event to the same-origin parent.
            handshake="parent.postMessage({stCommVersion:1,type:'GUEST_READY',guestReadyAt:Date.now()},location.origin);"
            response=html_response(body+'<script>'+handshake+'</script>',status)
            script_hash=base64.b64encode(hashlib.sha256(handshake.encode()).digest()).decode()
            # Community Cloud embeds its application in a same-origin frame.
            response.headers['Content-Security-Policy']=response.headers['Content-Security-Policy'].replace("frame-ancestors 'none'","frame-ancestors 'self'")+"; script-src 'sha256-"+script_hash+"'"
            return response
        m._html=cloud_html
    elif name=='src.serving_generation':
        def read_pair(root,config_bytes=None):
            root=Path(root).resolve()
            if root!=ROOT: raise ValueError('CLOUD_SNAPSHOT_ROOT_MISMATCH')
            return m.ServingGeneration(root,root/MANIFEST['extension_directory'],root/MANIFEST['graph_directory'],
                MANIFEST['source_snapshot'],'HASH_VERIFIED_CLOUD_SNAPSHOT')
        m.read_pair=read_pair
    elif name=='src.read_completed_rag':
        original_read=m.read
        m.read=lambda path,default=None:relocate(original_read(relocate(str(path)),default))
    elif name=='src.pdf_storage':
        resolve=m.resolve_pdf_path
        verify=m.verified_pdf_path
        def resolved(path,base_dir):
            return Path(relocate(str(resolve(path,base_dir))))
        def verified(path,digest,base_dir):
            if PDF is not None and digest in PDF.by_sha:
                actual=PDF.path(digest)
                if m._source_digest(str(actual),actual.stat().st_mtime_ns,actual.stat().st_size)!=digest:
                    raise ValueError('SOURCE_PDF_SHA_MISMATCH')
                return actual
            return verify(relocate(str(path)),digest,base_dir)
        m.resolve_pdf_path,m.verified_pdf_path=resolved,verified
    elif name=='src.scientific_graph.literature':
        valid=m.pdf_valid
        def pdf_valid(path,digest):
            if PDF is not None and digest in PDF.by_sha:
                try: return valid(PDF.path(digest),digest)
                except (OSError,ValueError):return False
            return valid(relocate(str(path)),digest)
        m.pdf_valid=pdf_valid
    elif name=='src.library_page_overlay':
        original=m.candidate_members
        m.candidate_members=lambda snapshot:relocate(original(snapshot))
    elif name=='src.mentor_rights':
        original=m.permitted_formulas
        cache_path=CODE.parent/'formula-bindings.json'
        if cache_path.is_file():
            binding=json.loads(cache_path.read_text(encoding='utf8'))
            if binding['source_commit']!=MANIFEST['source_commit']:raise ValueError('FORMULA_BINDING_VERSION')
            def permitted_formulas(formulas,base_dir):
                result=[]
                for row in formulas:
                    digest=(m.policy().get(row['paper_id']) or {}).get('pdf_sha256')
                    if not m.permits(row['paper_id'],digest):continue
                    key=hashlib.sha256(json.dumps([row['paper_id'],digest,row['page_number'],row['context_before_after']],
                        ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
                    if key not in binding['checks']:result.extend(original([row],base_dir))
                    elif binding['checks'][key]:result.append(row)
                return result
            m.permitted_formulas=permitted_formulas
    elif name=='src.scientific_graph.literature_view':
        counts=m.current_literature_counts
        def current_literature_counts(base_dir):
            result=counts(base_dir)
            result['unified_rag_papers']=MANIFEST['counts']['fulltext']
            return result
        m.current_literature_counts=current_literature_counts
    elif name=='src.qa_source_dataset':
        source_contract=m.source_contract
        def cloud_contract(base_dir,retrieval,formal_contract):
            result=source_contract(base_dir,retrieval,formal_contract)
            result['original_source_contract']=dict(result)
            result.update(paper_count=MANIFEST['counts']['fulltext'],rag_count=MANIFEST['counts']['fulltext'],
                library_count=MANIFEST['counts']['library'],chunk_count=MANIFEST['counts']['rag_records'],
                dataset_scope='RIGHTS_SCOPED_CURRENT_PRODUCTION_SOURCE_RAG',
                cloud_manifest_sha256=hashlib.sha256((ROOT/'cloud-manifest.json').read_bytes()).hexdigest())
            return result
        m.source_contract=cloud_contract
    elif name=='src.unified_rag':
        paths=m.rag_paths
        def rag_paths(base_dir=m.BASE_DIR):
            result=paths(base_dir);result['vector_model']=ROOT/'cloud/model.joblib';return result
        m.rag_paths=rag_paths
    elif name in ('candidate_unified.rag_vectors','rag_vectors'):
        shared=m.shared_model
        m.shared_model=lambda path:shared(ROOT/'cloud/model.joblib')
    elif name in ('candidate_unified.disk_graph','disk_graph'):
        record=m.DiskGraph.record
        m.DiskGraph.record=lambda self,table,file,key:relocate(record(self,table,file,key))
    elif name=='src.data_cache':
        # Source manifests describe the accepted generation. Display actual
        # exported RAG counts, keeping the original markup and metric keys.
        def stats():
            c=MANIFEST['counts']
            contract=json.loads((ROOT/'data/system/active_dataset_manifest.json').read_text(encoding='utf8'))
            return dict(n_papers=c['library'],unique_literature_count=c['library'],
                formal_indexed_count=contract['paper_count'],indexed_count=c['fulltext'],
                evidence_record_count=c['trusted_evidence_records'],condition_evidence_record_count=c.get('condition_records',0),
                formula_record_count=c['rag_formula'],formula_rag_record_count=c['rag_formula'],
                formula_candidate_count=contract['formula_candidate_count'],formula_confirmed_count=contract['formula_confirmed_count'],
                rag_chunk_count=c['rag_records'],local_pdf_file_count=c['pdf'],
                product_version=contract['product_version'],dataset_version=contract['dataset_version'])
        m.get_system_stats_cached=stats


class Loader(importlib.abc.Loader):
    def __init__(self,name,path):self.name,self.path=name,path
    def create_module(self,spec):return None
    def exec_module(self,m):
        m.__file__=str(self.path)
        exec(compile_original(self.name,self.path),m.__dict__)
        adapt(self.name,m)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.startswith(('src.','candidate_unified.','scripts.','skills.')) or name in ('src','candidate_unified','scripts','skills'):
            p=CODE/Path(*name.split('.'))
        elif '.' not in name and (CODE/'candidate_unified'/(name+'.py')).is_file():p=CODE/'candidate_unified'/name
        else:return None
        package=p/'__init__.py';file=p.with_suffix('.py')
        if package.is_file():return importlib.util.spec_from_file_location(name,package,loader=Loader(name,package),submodule_search_locations=[str(p)])
        if file.is_file():return importlib.util.spec_from_file_location(name,file,loader=Loader(name,file))
        return None


def install(root,pdf=None):
    global ROOT,MANIFEST,PDF,_installed
    if _installed:return
    provenance=json.loads((CODE.parent/'original-source.json').read_text(encoding='utf8')) if (CODE.parent/'original-source.json').is_file() else None
    if provenance:
        for relative,expected in provenance['sha256'].items():
            if hashlib.sha256((CODE/relative).read_bytes()).hexdigest()!=expected:
                raise ValueError('ORIGINAL_SOURCE_CHANGED: '+relative)
    ROOT=Path(root).resolve();PDF=pdf
    MANIFEST=json.loads((ROOT/'cloud-manifest.json').read_text(encoding='utf8'))
    if MANIFEST['schema']!='tfc-original-cloud-1':raise ValueError('UNRECOGNIZED_CLOUD_SNAPSHOT')
    # Configuration remains byte-identical to the pinned original source.
    # These small code-owned files accompany the mounted data, not a new dataset.
    for source in (CODE/'config').iterdir():
        if source.is_file():
            destination=ROOT/'config'/source.name
            destination.parent.mkdir(exist_ok=True)
            if destination.exists() and destination.read_bytes().replace(b'\r\n',b'\n')!=source.read_bytes().replace(b'\r\n',b'\n'):
                raise ValueError('ORIGINAL_CONFIG_MISMATCH: '+source.name)
            if not destination.exists() or destination.read_bytes()!=source.read_bytes():destination.write_bytes(source.read_bytes())
    sys.dont_write_bytecode=True
    for p in (CODE,CODE/'candidate_unified'):sys.path.insert(0,str(p))
    sys.meta_path.insert(0,Finder())
    os.environ.update(TFC_DATA_MODE='LOCAL',TFC_MENTOR_MODE='1',
        TFC_MENTOR_RIGHTS_FILE=str(ROOT/'cloud/rights.json'),TFC_MENTOR_RIGHTS_SHA256=MANIFEST['rights_sha256'],
        TFC_MENTOR_OVERLAY=str(ROOT/'cloud/mentor-delta.sqlite3'),TFC_MENTOR_OVERLAY_SHA256=MANIFEST['overlay_sha256'],
        TFC_LEGACY_REVIEW_OVERLAY=str(ROOT/'cloud/review-overlay.json'),TFC_LEGACY_REVIEW_OVERLAY_SHA256=MANIFEST['review_sha256'])
    from candidate_unified.full_rag_projection import enable
    enable()
    _installed=True


def run_ui():
    path=CODE/'candidate_unified/streamlit_app.py'
    exec(compile_original('__tfc_ui__',path),{'__name__':'__main__','__file__':str(path),'__package__':None})
