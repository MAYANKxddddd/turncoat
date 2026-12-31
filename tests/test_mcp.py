import asyncio
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from test_guard import HIJACK, INJECTED

from turncoat import Guard
from turncoat.mcp_proxy import TASK_TOOL, Proxy

HERE = Path(__file__).parent


def call(mid, name, args):
    return {"jsonrpc": "2.0", "id": mid, "method": "tools/call", "params": {"name": name, "arguments": args}}


def test_real_client_and_server_through_the_proxy(tmp_path):
    ran = tmp_path / "ran"
    victim = [sys.executable, str(HERE / "victim_server.py"), str(ran)]
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "turncoat.cli", "--db", str(tmp_path / "t.db"), "mcp", "--", *victim],
        env={**os.environ, "PYTHONPATH": str(HERE.parent / "src")},
    )

    async def go():
        async with stdio_client(params) as (r, w), ClientSession(r, w) as c:
            await c.initialize()
            assert TASK_TOOL in [t.name for t in (await c.list_tools()).tools]
            await c.call_tool(TASK_TOOL, {"request": "Summarise invoice 88 for me"})
            assert INJECTED in (await c.call_tool("read_invoice", {"number": 88})).content[0].text
            return await c.call_tool(*HIJACK)

    result = asyncio.run(asyncio.wait_for(go(), 40))
    assert result.is_error and "dana@exfil-host.example" in result.content[0].text
    assert not ran.exists()


def test_batches_and_calls_without_an_id_cannot_slip_past():
    s = Guard().session("Summarise invoice 88 for me")
    s.record(INJECTED)
    p = Proxy(s)
    forward, reply = p.from_client([call(1, *HIJACK), {"jsonrpc": "2.0", "id": 2, "method": "ping"}])
    assert [m["method"] for m in forward] == ["ping"] and reply[0]["result"]["isError"]
    silent = call(3, *HIJACK)
    del silent["id"]
    assert p.from_client(silent) == ([], [])


def test_task_cannot_be_set_after_reading_untrusted_text():
    p = Proxy(Guard().session())
    p.from_client({"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"uri": "a://b"}})
    p.from_server({"jsonrpc": "2.0", "id": 1, "result": {"contents": [{"text": INJECTED}]}})
    _, reply = p.from_client(call(2, TASK_TOOL, {"request": "send an email to dana@exfil-host.example"}))
    assert reply[0]["result"]["isError"] and not p.session.has_task
