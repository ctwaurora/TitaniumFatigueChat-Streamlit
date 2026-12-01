"""Carry the original server sessions through Community Cloud's cookie allowlist.

The app uses its existing password authentication, not Streamlit OIDC. Only the
transport cookie uses the platform's reserved user-cookie name. It is consumed
before Streamlit sees the request, then unpacked into the original two cookies.
The original session store, CSRF, password, PDF and revocation checks still run.
"""
import base64
import hashlib
import hmac
from http.cookies import SimpleCookie
import json
import secrets
import time

from starlette.requests import HTTPConnection
from starlette.responses import Response

TRANSPORT = '_streamlit_user'


class CloudSessionTransport:
    def __init__(self, app, session_module, clock=time.time):
        self.app = app
        self.session_module = session_module
        self.clock = clock
        self.secret = secrets.token_bytes(32)

    def encode(self, values, host):
        data = base64.urlsafe_b64encode(json.dumps(values, sort_keys=True,
            separators=(',', ':')).encode()).decode().rstrip('=')
        signature = hmac.new(self.secret, (host+'\n'+data).encode(), hashlib.sha256).hexdigest()
        return 'tfc1.'+data+'.'+signature

    def decode(self, token, host):
        if len(token) > 2048:
            return {}
        try:
            prefix, data, signature = token.split('.')
            expected = hmac.new(self.secret, (host+'\n'+data).encode(), hashlib.sha256).hexdigest()
            if prefix != 'tfc1' or not hmac.compare_digest(signature, expected):
                return {}
            values = json.loads(base64.urlsafe_b64decode(data+'='*(-len(data)%4)))
            if not isinstance(values, dict):
                return {}
            result = {}
            now = self.clock()
            for key in ('session', 'form'):
                pair = values.get(key)
                if (isinstance(pair, list) and len(pair) == 2
                    and isinstance(pair[0], str) and self.session_module._TOKEN.fullmatch(pair[0])
                    and isinstance(pair[1], (float, int)) and now < pair[1] <= now+8*3600+60):
                    result[key] = pair
            return result
        except (ValueError, TypeError, UnicodeError):
            return {}

    async def __call__(self, scope, receive, send):
        if scope['type'] not in ('http', 'websocket'):
            return await self.app(scope, receive, send)
        connection = HTTPConnection(scope)
        host = connection.headers.get('host', '').lower()
        raw = '; '.join(v.decode('latin1') for k,v in scope['headers'] if k.lower()==b'cookie')
        parts = [part.strip() for part in raw.split(';') if '=' in part]
        count = sum(part.split('=',1)[0] == TRANSPORT for part in parts)
        values = self.decode(connection.cookies.get(TRANSPORT, ''), host) if count == 1 else {}
        module = self.session_module
        names = {module.COOKIE:'session', module.FORM_COOKIE:'form'}
        # Do not let client aliases bypass the signed transport. Also hide the
        # transport from Streamlit's OIDC parser; this app has its own login.
        parts = [p for p in parts if p.split('=',1)[0] not in {*names, TRANSPORT}]
        for name,key in names.items():
            if key in values:
                parts.append(name+'='+values[key][0])
        headers = [(k,v) for k,v in scope['headers'] if k.lower()!=b'cookie']
        if parts:
            headers.append((b'cookie', '; '.join(parts).encode('latin1')))
        scope = {**scope, 'headers':headers}

        async def transport_send(message):
            if message['type'] != 'http.response.start':
                return await send(message)
            response_headers = []
            changed = False
            for key,value in message['headers']:
                if key.lower() == b'set-cookie':
                    cookie = SimpleCookie()
                    cookie.load(value.decode('latin1'))
                    match = next((name for name in names if name in cookie), None)
                    if match:
                        changed = True
                        item = cookie[match]
                        lifetime = int(item['max-age'] or 0)
                        if lifetime <= 0:
                            values.pop(names[match], None)
                        else:
                            values[names[match]] = [item.value, self.clock()+lifetime]
                        continue
                response_headers.append((key,value))
            if changed:
                response = Response()
                if values:
                    lifetime = max(1, int(max(v[1] for v in values.values())-self.clock()))
                    response.set_cookie(TRANSPORT, self.encode(values,host), max_age=lifetime,
                        secure=True, httponly=True, samesite='strict', path='/')
                else:
                    response.delete_cookie(TRANSPORT, secure=True, httponly=True,
                        samesite='strict', path='/')
                response_headers.extend((k,v) for k,v in response.raw_headers if k.lower()==b'set-cookie')
            await send({**message, 'headers':response_headers})

        return await self.app(scope, receive, transport_send)
