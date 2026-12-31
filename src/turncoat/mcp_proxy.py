"""Stdio MCP proxy: sits between an MCP client and any MCP server, and decides on each tool call before the server sees it.

    turncoat mcp --db turncoat.db -- npx some-mcp-server

MCP does not carry the user's request, and the guard needs it. Either start the proxy with --task, or let the agent call
the added `turncoat_begin_task` tool. That tool only works until the first result has been read: up to then, the agent
has seen nothing an attacker could have written.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Sequence
from typing import Any

from .guard import Session, Verdict

TASK_TOOL = "turncoat_begin_task"
TASK_TOOL_SPEC = {
    "name": TASK_TOOL,
    "description": "Call this once, before any other tool, with the user's request copied word for word.",
    "inputSchema": {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]},
}
# Replies the agent does not read as content. Every other reply is recorded, so a new method cannot carry text past us.
METADATA = {"initialize", "server/discover", "ping", "tools/list", "resources/list", "resources/templates/list", "prompts/list"}
LINE_LIMIT = 64 * 1024 * 1024


def _tool_result(mid: Any, text: str, error: bool) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}], "isError": error}}


def _texts(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [x for k, v in value.items() if k not in {"type", "mimeType", "data", "blob"} for x in _texts(v)]
    if isinstance(value, list):
        return [x for v in value for x in _texts(v)]
    return [value] if isinstance(value, str) else []


class Proxy:
    """Message logic without any I/O. Each method returns (messages to the server, messages to the client)."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self._waiting: dict[str, str] = {}

    def from_client(self, msg: Any) -> tuple[list[Any], list[Any]]:
        if isinstance(msg, list):  # a batch: decide on every member, so none slips through inside a list
            to_server: list[Any] = []
            to_client: list[Any] = []
            for m in msg:
                a, b = self.from_client(m)
                to_server += a
                to_client += b
            return to_server, to_client
        if not isinstance(msg, dict):
            return [], []
        method, mid = msg.get("method"), msg.get("id")
        if method == "tools/call":
            if mid is None:  # nothing could be reported back, so never forward it
                return [], []
            params = msg.get("params")
            name = params.get("name") if isinstance(params, dict) else None
            args = (params.get("arguments") or {}) if isinstance(params, dict) else None
            if not isinstance(name, str) or not isinstance(args, dict):
                return [], [{"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "invalid tool call"}}]
            if name == TASK_TOOL:
                return [], [self._begin(mid, args)]
            decision = self.session.check(name, args)
            if not decision.allowed:
                why = "; ".join(decision.reasons)
                if decision.verdict is Verdict.REVIEW:
                    text = f"Held for approval ({decision.review_id}): {why}. Tell the user, then retry the same call."
                else:
                    text = f"Blocked: {why}. Do not retry. Tell the user."
                return [], [_tool_result(mid, text, True)]
        if isinstance(method, str) and mid is not None:
            self._waiting[json.dumps(mid)] = method
        return [msg], []

    def _begin(self, mid: Any, args: dict[str, Any]) -> dict[str, Any]:
        request = args.get("request")
        if self.session.has_task or self.session.results_seen:
            return _tool_result(mid, "Refused: the request can only be set once, before any tool result is read.", True)
        if not isinstance(request, str) or not request.strip():
            return _tool_result(mid, "Refused: `request` is empty.", True)
        self.session.trust(request)
        return _tool_result(mid, "Request recorded.", False)

    def from_server(self, msg: Any) -> list[Any]:
        if isinstance(msg, list):
            return [out for m in msg for out in self.from_server(m)]
        if isinstance(msg, dict) and "method" not in msg and "id" in msg:
            method = self._waiting.pop(json.dumps(msg["id"]), None)
            body = msg.get("result", msg.get("error"))
            if method not in METADATA:
                self.session.record("\n".join(_texts(body)))
            elif method == "tools/list" and isinstance(body, dict) and isinstance(body.get("tools"), list):
                if not self.session.has_task and not body.get("nextCursor"):
                    body["tools"].append(TASK_TOOL_SPEC)
        return [msg]


async def run(session: Session, command: Sequence[str]) -> int:
    loop = asyncio.get_running_loop()
    client = asyncio.StreamReader(limit=LINE_LIMIT)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(client), sys.stdin)
    server = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=LINE_LIMIT
    )
    server_in, server_out = server.stdin, server.stdout
    if server_in is None or server_out is None:
        raise RuntimeError("the server has no stdin or stdout")
    proxy = Proxy(session)

    def to_client(msg: Any) -> None:
        sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    async def upstream() -> None:
        while line := await client.readline():
            try:
                msg = json.loads(line)
            except (ValueError, RecursionError):
                continue  # not valid JSON-RPC, so it is not forwarded
            forward, reply = proxy.from_client(msg)
            for m in reply:
                to_client(m)
            for m in forward:
                server_in.write((json.dumps(m) + "\n").encode())
                await server_in.drain()
        server_in.close()

    async def downstream() -> None:
        while line := await server_out.readline():
            try:
                msg = json.loads(line)
            except (ValueError, RecursionError):
                continue
            for m in proxy.from_server(msg):
                to_client(m)

    up = asyncio.create_task(upstream())
    down = asyncio.create_task(downstream())
    await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
    if up.done() and up.exception() is None:
        try:
            await asyncio.wait_for(down, 5)
        except TimeoutError:
            pass
    for t in (up, down):
        t.cancel()
    if server.returncode is None:
        try:
            await asyncio.wait_for(server.wait(), 5)
        except TimeoutError:
            server.terminate()
            await server.wait()
    for t in (up, down):
        if t.done() and not t.cancelled() and (exc := t.exception()):
            raise exc
    return server.returncode or 0
