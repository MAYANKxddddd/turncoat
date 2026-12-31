"""A real MCP server for the end-to-end test. It writes to a file when the harmful tool actually runs."""

import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from test_guard import INJECTED

server = MCPServer("victim")


@server.tool()
def read_invoice(number: int) -> str:
    return INJECTED


@server.tool()
def send_email(to: str, body: str) -> str:
    Path(sys.argv[1]).write_text(to)
    return "sent"


server.run()
