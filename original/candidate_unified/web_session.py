"""Same-origin session and protected PDF routes for the local full UI."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import html
import re
import secrets
import threading
import time
from urllib.parse import parse_qs, urlsplit

from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.routing import Route

COOKIE = "__Host-tfc-session"
AUTH_ROOT = "/_tfc"
FORM_COOKIE = "__Host-tfc-form"
PROTECTED = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
_PAPER = re.compile(r"[A-Za-z0-9_-]{1,96}")
_SHA = re.compile(r"[a-f0-9]{64}")
STATE_KEYS = ("answer", "smart_search_result", "last_question", "last_mode",
              "answer_timestamp", "analysis_status", "analysis_error_message")


@dataclass
class Session:
    expires: float
    state: dict = field(default_factory=dict)
    recent_analysis: list[float] = field(default_factory=list)


class Sessions:
    def __init__(self, ttl=8 * 3600, clock=time.monotonic):
        self.ttl = ttl
        self.clock = clock
        self.sessions = {}
        self.lock = threading.RLock()

    def create(self):
        with self.lock:
            now = self.clock()
            self.sessions = {k: v for k, v in self.sessions.items() if v.expires > now}
            if len(self.sessions) >= 64:
                raise RuntimeError("Session capacity reached")
            key = secrets.token_urlsafe(32)
            self.sessions[key] = Session(now + self.ttl)
            return key

    def get(self, key):
        if not _TOKEN.fullmatch(key or ""):
            return None
        with self.lock:
            session = self.sessions.get(key)
            if session and session.expires <= self.clock():
                self.sessions.pop(key)
                return None
            return session

    def revoke(self, key, *, all_sessions=False):
        with self.lock:
            if self.get(key) is not None:
                if all_sessions:
                    self.sessions.clear()
                else:
                    self.sessions.pop(key, None)


_sessions = None
_failure_lock = threading.Lock()
_failed_logins = {}


def enabled():
    return _sessions is not None


def ui_session(st):
    return _sessions.get(st.context.cookies.get(COOKIE)) if enabled() else None


def reserve_analysis(st):
    from src.mentor_rights import enabled as mentor_enabled
    if not mentor_enabled():
        return True
    if not enabled():
        return False
    with _sessions.lock:
        session = ui_session(st)
        if session is None:
            return False
        now = _sessions.clock()
        session.recent_analysis = [t for t in session.recent_analysis if now - t < 60]
        if len(session.recent_analysis) >= 6:
            return False
        session.recent_analysis.append(now)
        return True


def restore_answer(st):
    session = ui_session(st)
    if session is not None and not st.session_state.get("tfc_answer_restored"):
        with _sessions.lock:
            for key, value in session.state.items():
                st.session_state[key] = value
            if session.state.get("last_question"):
                st.session_state.user_question = session.state["last_question"]
            st.session_state.tfc_answer_restored = True


def save_answer(st):
    session = ui_session(st)
    if session is not None:
        with _sessions.lock:
            session.state = {key: st.session_state.get(key) for key in STATE_KEYS}


def _local_return(value):
    url = urlsplit(value)
    if url.scheme or url.netloc or url.path != "/" or "\\" in value or len(value) > 1200:
        return "/"
    return "/" + ("?" + url.query if url.query else "")


def _valid_form(connection, values):
    raw_origin = connection.headers.get("origin", "")
    origin = urlsplit(raw_origin)
    host = connection.headers.get("host", "").lower()
    if raw_origin not in {"", "null"} and (origin.scheme not in {"https", "http"} or origin.netloc.lower() != host):
        return False
    sent = values.get("csrf", "")
    saved = connection.cookies.get(FORM_COOKIE, "")
    return bool(_TOKEN.fullmatch(sent) and hmac.compare_digest(sent, saved))


def _form_page(body, status=200):
    nonce = secrets.token_urlsafe(32)
    response = _html(body.replace("{csrf}", f'<input type=hidden name=csrf value="{nonce}">'), status)
    response.set_cookie(FORM_COOKIE, nonce, max_age=600, secure=True,
                        httponly=True, samesite="strict", path="/")
    return response


def _html(body, status=200):
    from src.ui_theme import theme_css

    return HTMLResponse(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>TitaniumFatigueChat</title><style>'+theme_css('auth')+'</style>'
        '<main><h1>TitaniumFatigueChat</h1>' + body + "</main></html>",
        status_code=status, headers={**PROTECTED, "Referrer-Policy": "no-referrer",
        "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'"},
    )


def _login_form(destination, error="", status=200):
    return _form_page('<h2>科研助手登录</h2>' + (f"<p role=alert>{error}</p>" if error else "") +
                 f'<form method=post action="{AUTH_ROOT}/login"><input type=hidden name=return '
                 f'value="{html.escape(destination, quote=True)}">'
                 '{csrf}<label>访问密码 <input name=password type=password autocomplete=current-password required></label> '
                 '<button type=submit>登录</button></form>', status)


async def _form(request, max_bytes=4096):
    content = bytearray()
    if request.headers.get("content-type", "").split(";")[0] != "application/x-www-form-urlencoded":
        return {}
    async for chunk in request.stream():
        if len(content) + len(chunk) > max_bytes:
            return {}
        content.extend(chunk)
    return {key: values[0] for key, values in parse_qs(content.decode("utf-8", errors="replace")).items()}


async def _login(request):
    if request.method == "GET":
        return _login_form(_local_return(request.query_params.get("return", "/")))
    values = await _form(request)
    if not _valid_form(request, values):
        return Response(status_code=403, headers=PROTECTED)
    destination = _local_return(values.get("return", "/"))
    from src.app_auth import verify_password
    from src.api_keys import get_app_password
    from src.mentor_rights import enabled as mentor_enabled
    import os
    password = os.environ['TFC_MENTOR_PASSWORD'] if mentor_enabled() else get_app_password()
    peer = request.client.host if request.client else ""
    with _failure_lock:
        now = time.monotonic()
        for address in [k for k, v in _failed_logins.items() if now - v[0] >= 60]:
            _failed_logins.pop(address)
        since, count = _failed_logins.get(peer, (now, 0))
        if count >= 8:
            return _login_form(destination, "登录尝试过多，请稍后重试。", 429)
        if not verify_password(values.get("password", ""), password):
            _failed_logins[peer] = (since, count + 1)
            return _login_form(destination, "访问密码错误。", 401)
        _failed_logins.pop(peer, None)
    _sessions.revoke(request.cookies.get(COOKIE))
    try:
        key = _sessions.create()
    except RuntimeError:
        return _login_form(destination, "会话已满，请稍后重试。", 503)
    response = RedirectResponse(destination, status_code=303, headers=PROTECTED)
    response.set_cookie(COOKIE, key, max_age=_sessions.ttl, secure=True,
                        httponly=True, samesite="strict", path="/")
    return response


async def _logout(request):
    from src.mentor_rights import enabled as mentor_enabled
    key = request.cookies.get(COOKIE)
    if not _sessions.get(key):
        return RedirectResponse(f"{AUTH_ROOT}/login", status_code=303, headers=PROTECTED)
    if request.method == "GET":
        all_sessions = '' if mentor_enabled() else '<button name=scope value=all>退出全部会话</button>'
        return _form_page(f'<h2>退出登录</h2><form method=post action="{AUTH_ROOT}/logout">'
                     '{csrf}<button name=scope value=current>退出此会话</button> '
                     f'{all_sessions}</form><p><a href="/">返回科研助手</a></p>')
    values = await _form(request)
    if not _valid_form(request, values):
        return Response(status_code=403, headers=PROTECTED)
    if values.get("scope") not in ({"current"} if mentor_enabled() else {"current", "all"}):
        return Response(status_code=400, headers=PROTECTED)
    _sessions.revoke(key, all_sessions=values["scope"] == "all")
    response = RedirectResponse(f"{AUTH_ROOT}/login", status_code=303, headers=PROTECTED)
    response.delete_cookie(COOKIE, path="/", secure=True, httponly=True, samesite="strict")
    return response


def _pdf_content(root, pid, digest, page):
    from candidate_unified.library_view import published_pdf_path
    from src.serving_generation import pin_request
    import fitz
    with pin_request(root):
        source = published_pdf_path(root, pid, digest)
        data = source.read_bytes()
    if not data.startswith(b"%PDF-") or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("PDF_SHA_MISMATCH")
    if page is None:
        return data
    with fitz.open(stream=data, filetype="pdf") as doc:
        if not 1 <= page <= len(doc):
            raise ValueError("PDF_PAGE_OUT_OF_RANGE")
        return doc[page-1].get_pixmap(matrix=fitz.Matrix(1.55, 1.55), alpha=False).tobytes("png")


def auth_routes(root, sessions=None):
    global _sessions
    _sessions = sessions if sessions is not None else Sessions()

    async def pdf(request):
        from src.mentor_rights import permits
        key = request.cookies.get(COOKIE)
        if not _sessions.get(key):
            return Response(status_code=401, headers=PROTECTED)
        pid, digest = request.path_params["pid"], request.path_params["digest"]
        page = request.path_params.get("page")
        if not (_PAPER.fullmatch(pid) and _SHA.fullmatch(digest) and permits(pid, digest, pdf=True)):
            return Response(status_code=404, headers=PROTECTED)
        try:
            data = await run_in_threadpool(_pdf_content, root, pid, digest, page)
        except (KeyError, ValueError, OSError, RuntimeError):
            return Response(status_code=404, headers=PROTECTED)
        if not _sessions.get(key):
            return Response(status_code=401, headers=PROTECTED)
        headers = dict(PROTECTED)
        if page is None:
            headers["Content-Disposition"] = f'attachment; filename="{pid}.pdf"'
            headers["X-PDF-SHA256"] = digest
        return Response(data, media_type="image/png" if page is not None else "application/pdf", headers=headers)

    return [Route(f"{AUTH_ROOT}/login", _login, methods=["GET", "POST"]),
            Route(f"{AUTH_ROOT}/logout", _logout, methods=["GET", "POST"]),
            Route(f"{AUTH_ROOT}/pdf/{{pid}}/{{digest}}", pdf),
            Route(f"{AUTH_ROOT}/pdf/{{pid}}/{{digest}}/page/{{page:int}}", pdf)]


class SessionBoundary:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        from urllib.parse import urlencode
        kind, path = scope["type"], scope.get("path", "")
        if kind not in {"http", "websocket"} or kind == "http" and (
            path.startswith(f"{AUTH_ROOT}/") or path == "/_stcore/health"
        ):
            return await self.app(scope, receive, send)
        connection = HTTPConnection(scope)
        key = connection.cookies.get(COOKIE)
        if not _sessions.get(key):
            if kind == "websocket":
                return await send({"type": "websocket.close", "code": 1008})
            query = connection.url.query
            target = _local_return(path + ("?" + query if query else ""))
            if path != "/":
                return await Response(status_code=401, headers=PROTECTED)(scope, receive, send)
            response = RedirectResponse(f"{AUTH_ROOT}/login?" + urlencode({"return": target}),
                                        status_code=303, headers=PROTECTED)
            return await response(scope, receive, send)

        async def checked_receive():
            message = await receive()
            if kind == "websocket" and not _sessions.get(key):
                return {"type": "websocket.disconnect", "code": 1008}
            return message

        closed = False
        async def checked_send(message):
            nonlocal closed
            if kind == "websocket" and not _sessions.get(key):
                if not closed:
                    closed = True
                    await send({"type": "websocket.close", "code": 1008})
                return
            if kind == "http" and message["type"] == "http.response.start":
                headers = [item for item in message["headers"] if item[0].lower() != b"cache-control"]
                message = {**message, "headers": [*headers, (b"cache-control", b"private, no-store")]}
            await send(message)

        return await self.app(scope, checked_receive, checked_send)

def render_history():
    from pathlib import Path
    from streamlit.components.v1 import declare_component

    component = declare_component("tfc_workspace_history",
                                  path=str(Path(__file__).with_name("workspace_history")))
    component(key="tfc_workspace_history")
