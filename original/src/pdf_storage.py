"""Physical PDF locations, independent of reading/acceptance qualifications."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from functools import lru_cache


def consolidated(base_dir: Path) -> bool:
    return (Path(base_dir) / 'data/system/pdf_storage_layout.json').is_file()


def pdf_roots(base_dir: Path) -> tuple[Path, ...]:
    base_dir = Path(base_dir)
    if consolidated(base_dir):
        layout=json.loads((base_dir/'data/system/pdf_storage_layout.json').read_text(encoding='utf-8-sig'))
        return tuple(resolve_pdf_path(p,base_dir) for p in layout.get('pdf_roots',['paper/已读','paper/未读']))
    return (base_dir / 'paper/pdfs',)


def intake_dir(base_dir: Path) -> Path:
    if consolidated(base_dir):
        layout=json.loads((Path(base_dir)/'data/system/pdf_storage_layout.json').read_text(encoding='utf-8-sig'))
        return resolve_pdf_path(layout.get('intake',layout.get('pdf_roots',['paper/已读','paper/未读'])[-1]),base_dir)
    return pdf_roots(base_dir)[-1]


def read_dir(base_dir: Path) -> Path:
    """The single working completed-PDF location, from the existing layout."""
    layout_path=Path(base_dir)/'data/system/pdf_storage_layout.json'
    if layout_path.is_file():
        layout=json.loads(layout_path.read_text(encoding='utf-8-sig'))
        return resolve_pdf_path(layout.get('read',layout.get('pdf_roots',['paper/已读'])[0]),base_dir)
    return Path(base_dir)/'paper/已读'


@lru_cache(maxsize=8)
def _aliases(path: str, mtime: int) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8')).get('paths', {})


def resolve_pdf_path(path: str | Path, base_dir: Path) -> Path:
    """Resolve exact historical aliases only; never guess by basename or DOI."""
    value = str(path)
    alias_file = Path(base_dir) / 'data/system/pdf_path_aliases.json'
    if alias_file.is_file():
        aliases = _aliases(str(alias_file), alias_file.stat().st_mtime_ns)
        for _ in range(8):
            replacement = aliases.get(value.replace('\\', '/').rstrip('/').casefold())
            if not replacement or replacement == value:
                break
            value = replacement
    result = Path(value)
    return result if result.is_absolute() else Path(base_dir) / result


@lru_cache(maxsize=8)
def _sha_locations(path: str, mtime: int) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8-sig')).get('canonical_sha_paths', {})


@lru_cache(maxsize=2048)
def _source_digest(path: str, mtime: int, size: int) -> str:
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def verified_pdf_path(path: str | Path, digest: str, base_dir: Path) -> Path:
    """Open only a library PDF or an exact registered SHA-bound relocation.

    External locations are individual canonical bindings, never a blanket
    permission to browse another drive. No file is copied or moved here.
    """
    root=Path(base_dir).resolve();p=resolve_pdf_path(path,root).resolve()
    allowed=p.is_relative_to(root/'paper')
    aliases=root/'data/system/pdf_path_aliases.json'
    if not allowed and aliases.is_file():
        location=_sha_locations(str(aliases),aliases.stat().st_mtime_ns).get(digest)
        allowed=bool(location) and resolve_pdf_path(location,root).resolve()==p
    if not allowed or not p.is_file():raise ValueError('PDF_VERSION_UNAVAILABLE')
    s=p.stat()
    if _source_digest(str(p),s.st_mtime_ns,s.st_size)!=digest:raise ValueError('SOURCE_PDF_SHA_MISMATCH')
    return p


def formal_pdf_paths(base_dir: Path) -> list[Path]:
    """Formal membership comes from Registry, not the enclosing reading folder."""
    if not consolidated(base_dir):
        return sorted((Path(base_dir) / 'paper/pdfs').glob('*.pdf'))
    registry = Path(base_dir) / 'data/system/active_formal_registry.jsonl'
    if registry.is_file():
        return [p
                for line in registry.read_text(encoding='utf-8-sig').splitlines() if line.strip()
                for r in [json.loads(line)]
                for p in [resolve_pdf_path(r.get('local_file_path') or r.get('canonical_path'), base_dir)]
                if p.is_file()]
    return sorted((Path(base_dir) / 'paper/pdfs').glob('*.pdf'))


@lru_cache(maxsize=8)
def _automatic_candidates(path: str, mtime: int) -> frozenset[str]:
    catalog = json.loads(Path(path).read_text(encoding='utf-8'))
    return frozenset(str(f['path']).replace('\\', '/').casefold()
                     for d in catalog.get('documents', [])
                     if d.get('status') == 'DOWNLOADED_UNREAD'
                     and d.get('reading_state') == '未读'
                     for f in d.get('files', []))


def automatic_queue_allowed(path: Path, base_dir: Path) -> bool:
    """Moving an unknown/manual/rejected file to unread never enqueues it."""
    if not consolidated(base_dir):
        return True
    catalog = Path(base_dir) / 'paper/library/CATALOG.json'
    if not catalog.is_file():
        return False
    allowed = _automatic_candidates(str(catalog), catalog.stat().st_mtime_ns)
    p = path.resolve()
    return str(p).replace('\\', '/').casefold() in allowed or p.relative_to(Path(base_dir).resolve()).as_posix().casefold() in allowed


def canonical_pdf_path(base_dir: Path, digest: str, *, title: str = '',
                       document_id: str = '', authors=None, year: str = '') -> Path:
    """One existing path per SHA; unregistered input defaults to the unread area."""
    if not consolidated(base_dir):
        return intake_dir(base_dir) / ('PDF_' + digest[:20].upper() + '.pdf')
    alias_file=Path(base_dir)/'data/system/pdf_path_aliases.json'
    if alias_file.is_file():
        locations=json.loads(alias_file.read_text(encoding='utf-8'))
        archived=locations.get('provenance_sha_paths',{}).get(digest)
        if archived:
            source=resolve_pdf_path(archived,base_dir)
            if (not source.resolve().is_relative_to(Path(base_dir).resolve())or not source.is_file()
                    or hashlib.sha256(source.read_bytes()).hexdigest()!=digest):
                raise ValueError('DUPLICATE_PROVENANCE_SOURCE_NOT_VERIFIABLE')
            return source
        current=locations.get('canonical_sha_paths',{}).get(digest)
        if current:
            source=resolve_pdf_path(current,base_dir)
            if source.is_file():
                s=source.stat()
                if _source_digest(str(source),s.st_mtime_ns,s.st_size)!=digest:raise ValueError('CANONICAL_SOURCE_SHA_CHANGED')
                return source
    for root in pdf_roots(base_dir):
        # New names include a SHA suffix, so the usual lookup avoids opening PDFs.
        for candidate in root.glob('*' + digest[:10] + '*.pdf'):
            if hashlib.sha256(candidate.read_bytes()).hexdigest() == digest:
                return candidate
    catalog = Path(base_dir) / 'paper/library/CATALOG.json'
    if catalog.is_file():
        for row in json.loads(catalog.read_text(encoding='utf-8')).get('documents', []):
            if row.get('sha256') != digest:
                continue
            for item in row.get('files', []):
                p = resolve_pdf_path(item['path'], base_dir)
                if p.parent in pdf_roots(base_dir) and p.is_file():
                    return p
    author = (authors[0] if isinstance(authors, list) and authors else authors) or '作者未知'
    if isinstance(author, dict):
        author = author.get('name') or author.get('family') or '作者未知'
    def safe(s, limit):
        return re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', str(s)).strip(' .')[:limit] or '未知'
    name = f"{safe(year or '年份未知', 12)}_{safe(author, 25)}_{safe(title, 100)}__{safe(document_id or 'SHA_'+digest[:16], 45)}__{digest[:10]}.pdf"
    return intake_dir(base_dir) / name


def store_acquired_pdf(base_dir: Path, payload: bytes, row: dict) -> Path:
    """Store an already validated acquisition, not another audit PDF copy."""
    digest = hashlib.sha256(payload).hexdigest()
    alias_file=Path(base_dir)/'data/system/pdf_path_aliases.json'
    if alias_file.is_file():
        retired=json.loads(alias_file.read_text(encoding='utf-8')).get('retired_duplicate_sources',{}).get(digest)
        if retired:
            raise ValueError('KNOWN_CONTENT_DUPLICATE_REUSE_PRIMARY:'+str(retired.get('primary_sha256')))
    target = canonical_pdf_path(base_dir, digest, title=row.get('canonical_title') or row.get('title') or '',
                               document_id=row.get('candidate_id') or row.get('document_id') or '',
                               authors=row.get('authors'), year=str(row.get('year') or ''))
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise RuntimeError('CANONICAL_PDF_COLLISION')
    else:
        import os
        import tempfile
        fd, name = tempfile.mkstemp(prefix='.pdf-', suffix='.part', dir=target.parent)
        try:
            with os.fdopen(fd, 'wb') as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.rename(name, target)  # Windows refuses an existing target.
            except FileExistsError:
                if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                    raise RuntimeError('CONCURRENT_CANONICAL_PDF_COLLISION')
        finally:
            if os.path.exists(name):
                os.unlink(name)
    return target


def find_recycled_pdf(path: Path, digest: str) -> dict | None:
    """Find this exact user's recycled content, never infer success from absence."""
    import os,struct,subprocess
    if os.name != 'nt':raise OSError('WINDOWS_RECYCLE_BIN_REQUIRED')
    sid=subprocess.check_output(['powershell','-NoProfile','-NonInteractive','-Command',
        '[Security.Principal.WindowsIdentity]::GetCurrent().User.Value'],
        text=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=15).strip()
    if not re.fullmatch(r'S-1-[0-9-]+',sid):raise OSError('RECYCLE_OWNER_UNCONFIRMED')
    folder=Path(path.anchor)/'$Recycle.Bin'/sid
    if not folder.is_dir():raise OSError('RECYCLE_BIN_UNAVAILABLE')
    for metadata in sorted(folder.glob('$I*'),key=lambda p:p.stat().st_mtime_ns,reverse=True):
        try:
            raw=metadata.read_bytes();version=struct.unpack_from('<Q',raw)[0]
            offset=28 if version==2 else 24
            original=raw[offset:].decode('utf-16-le').rstrip('\0')
            if str(Path(original)).casefold()!=str(path).casefold():continue
            content=metadata.with_name('$R'+metadata.name[2:])
            if content.is_file() and hashlib.sha256(content.read_bytes()).hexdigest()==digest:
                return {'original_path':str(path),'recycle_metadata':str(metadata),
                        'recycled_path':str(content),'sha256':digest,'method':'IFileOperation_RECYCLEONDELETE'}
        except (OSError,ValueError,struct.error,UnicodeError):continue
    return None


def recycle_unread_pdf(path: Path, digest: str, base_dir: Path, *, allow_reviewed_detachment: bool = False,
                       reason: str = 'SOURCE_CONFIRMED_OUTSIDE_AUTHORIZED_TOPIC_SCOPE') -> dict:
    """Recycle-only native operation; no permanent-delete fallback or folder delete."""
    import ctypes,os,uuid
    from ctypes import wintypes as w
    from src.formal_pdf_protection import authorize_destructive_action
    path=Path(path).absolute();root=Path(base_dir).resolve()
    allowed={root/'paper/未读'}
    if allow_reviewed_detachment:
        from src.titanium_only_scope import enabled,decision
        disposition=decision(root,digest)
        if not enabled(root)or not disposition or disposition.get('decision')!='UNRELATED':
            raise OSError('SOURCE_CONFIRMED_TITANIUM_EXCLUSION_REQUIRED')
        allowed.add(root/'paper/已读')
    if os.name!='nt' or path.parent not in allowed or path.suffix.lower()!='.pdf':
        raise OSError('ONLY_CANONICAL_UNREAD_WINDOWS_PDF_MAY_BE_RECYCLED')
    for parent in (path,*path.parents):
        if getattr(parent.lstat(),'st_file_attributes',0)&0x400:raise OSError('REPARSE_POINT_PROTECTED')
        if parent==root:break
    if path.stat().st_nlink!=1 or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise OSError('PDF_LINK_OR_CONTENT_CHANGED')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateFileW.argtypes=[w.LPCWSTR,w.DWORD,w.DWORD,ctypes.c_void_p,w.DWORD,w.DWORD,w.HANDLE]
    kernel.CreateFileW.restype=w.HANDLE;kernel.CloseHandle.argtypes=[w.HANDLE]
    handle=kernel.CreateFileW(str(path),0x80000000,0,None,3,0x00200000,None)
    if handle==w.HANDLE(-1).value:raise OSError('PDF_IN_USE_OR_EXCLUSIVE_ACCESS_UNAVAILABLE')
    kernel.CloseHandle(handle)
    authorize_destructive_action(path,base_dir=root,action='RECYCLE',
        reason=reason,operator='EXISTING_READER')
    # Confirm an accessible per-user bin before submitting any deletion operation.
    find_recycled_pdf(path,digest)
    ole=ctypes.OleDLL('ole32');shell=ctypes.WinDLL('shell32')
    class GUID(ctypes.Structure):_fields_=[('raw',ctypes.c_ubyte*16)]
    def guid(value):return GUID((ctypes.c_ubyte*16).from_buffer_copy(uuid.UUID(value).bytes_le))
    def check(hr):
        if hr<0:raise OSError('RECYCLE_ONLY_OPERATION_FAILED:'+hex(hr&0xffffffff))
    def invoke(obj,index,*args,types=()):
        table=ctypes.cast(obj,ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(w.LONG,ctypes.c_void_p,*types)(table[index])(obj,*args)
    ole.CoInitializeEx.argtypes=[ctypes.c_void_p,w.DWORD];ole.CoInitializeEx.restype=w.LONG
    ole.CoCreateInstance.argtypes=[ctypes.POINTER(GUID),ctypes.c_void_p,w.DWORD,ctypes.POINTER(GUID),ctypes.POINTER(ctypes.c_void_p)]
    ole.CoCreateInstance.restype=w.LONG
    shell.SHCreateItemFromParsingName.argtypes=[w.LPCWSTR,ctypes.c_void_p,ctypes.POINTER(GUID),ctypes.POINTER(ctypes.c_void_p)]
    shell.SHCreateItemFromParsingName.restype=w.LONG
    check(ole.CoInitializeEx(None,2));operation=ctypes.c_void_p();item=ctypes.c_void_p()
    try:
        check(ole.CoCreateInstance(ctypes.byref(guid('3ad05575-8857-4850-9277-11b85bdb8e09')),None,1,
            ctypes.byref(guid('947aab5f-0a5c-4c13-b4d6-4bf7836fc9f8')),ctypes.byref(operation)))
        # Microsoft IFileOperation flags: require recycling, undo, and fail on error.
        # https://learn.microsoft.com/en-us/windows/win32/api/shobjidl_core/nf-shobjidl_core-ifileoperation-setoperationflags
        flags=0x00080000|0x20000000|0x00100000|0x0400|0x0010|0x0004
        check(invoke(operation,5,flags,types=(w.DWORD,)))
        check(shell.SHCreateItemFromParsingName(str(path),None,
            ctypes.byref(guid('43826d1e-e718-42ee-bc55-a1e261c37bfe')),ctypes.byref(item)))
        check(invoke(operation,18,item,None,types=(ctypes.c_void_p,ctypes.c_void_p)))
        check(invoke(operation,21));aborted=w.BOOL()
        check(invoke(operation,22,ctypes.byref(aborted),types=(ctypes.POINTER(w.BOOL),)))
        if aborted.value or path.exists():raise OSError('RECYCLE_OPERATION_ABORTED_OR_FILE_RETAINED')
    finally:
        if item:invoke(item,2)
        if operation:invoke(operation,2)
        ole.CoUninitialize()
    receipt=find_recycled_pdf(path,digest)
    if not receipt:raise RuntimeError('RECYCLE_CONTENT_CONFIRMATION_REQUIRED')
    return receipt
