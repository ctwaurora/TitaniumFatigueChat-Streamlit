"""Owner-only Tailnet gate in front of the existing Streamlit UI."""
from __future__ import annotations

import argparse
import asyncio
import hmac
import os

from aiohttp import ClientSession, ClientTimeout, WSMsgType, web


SERVE_MARKER = "https://tailscale.com/s/serve-headers"
DROP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
                "te", "trailer", "transfer-encoding", "upgrade", "content-length"}
DROP_RESPONSE_HEADERS = DROP_HEADERS | {"content-encoding"}
UPSTREAM = "http://127.0.0.1:8531"


def owner_authorized(headers, owner_login: str) -> bool:
    login = headers.get("Tailscale-User-Login", "").casefold()
    marker = headers.get("Tailscale-Headers-Info", "")
    return bool(owner_login and login and marker == SERVE_MARKER and
                headers.get("X-Forwarded-Proto", "").casefold() == "https" and
                hmac.compare_digest(login, owner_login.casefold()))


def forwarded_headers(headers):
    return {key: value for key, value in headers.items() if key.casefold() not in DROP_HEADERS
            and not key.casefold().startswith("sec-websocket-")}


async def websocket(request: web.Request) -> web.WebSocketResponse:
    protocols = tuple(part.strip() for part in
                      request.headers.get("Sec-WebSocket-Protocol", "").split(",") if part.strip())
    target = UPSTREAM.replace("http://", "ws://", 1) + request.rel_url.raw_path_qs
    session = request.app["session"]
    async with session.ws_connect(target, headers=forwarded_headers(request.headers),
                                  protocols=protocols, max_msg_size=16 * 1024 * 1024) as upstream:
        downstream = web.WebSocketResponse(protocols=protocols, max_msg_size=16 * 1024 * 1024)
        await downstream.prepare(request)

        async def client_to_server():
            async for message in downstream:
                if message.type == WSMsgType.TEXT:
                    await upstream.send_str(message.data)
                elif message.type == WSMsgType.BINARY:
                    await upstream.send_bytes(message.data)
                elif message.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                    break
            await upstream.close()

        async def server_to_client():
            async for message in upstream:
                if message.type == WSMsgType.TEXT:
                    await downstream.send_str(message.data)
                elif message.type == WSMsgType.BINARY:
                    await downstream.send_bytes(message.data)
                elif message.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                    break
            await downstream.close()

        tasks = [asyncio.create_task(client_to_server()),
                 asyncio.create_task(server_to_client())]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return downstream


async def handle(request: web.Request) -> web.StreamResponse:
    if not owner_authorized(request.headers, request.app["owner_login"]):
        return web.Response(status=403, text="Owner Tailnet identity required")
    if request.headers.get("Upgrade", "").casefold() == "websocket":
        return await websocket(request)
    target = UPSTREAM + request.rel_url.raw_path_qs
    async with request.app["session"].request(
        request.method, target, headers=forwarded_headers(request.headers),
        data=request.content.iter_chunked(65536), allow_redirects=False,
    ) as upstream:
        response = web.StreamResponse(status=upstream.status,
                                      headers={key: value for key, value in upstream.headers.items()
                                               if key.casefold() not in DROP_RESPONSE_HEADERS})
        await response.prepare(request)
        async for chunk in upstream.content.iter_chunked(65536):
            await response.write(chunk)
        await response.write_eof()
        return response


async def session_context(app):
    async with ClientSession(timeout=ClientTimeout(total=None, connect=10)) as session:
        app["session"] = session
        yield


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8533)
    args = parser.parse_args()
    owner = os.environ.get("TFC_REMOTE_OWNER_LOGIN", "")
    if not owner or "@" not in owner:
        raise RuntimeError("TFC_REMOTE_OWNER_LOGIN is required")
    app = web.Application(client_max_size=16 * 1024 * 1024)
    app["owner_login"] = owner
    app.cleanup_ctx.append(session_context)
    app.router.add_route("*", "/{path:.*}", handle)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
