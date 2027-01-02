"""Synchronous facade for a lazy, reusable MCP stdio session."""
from contextlib import ExitStack, asynccontextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
from weakref import finalize

from anyio.from_thread import start_blocking_portal
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError
from pydantic import AnyUrl


@asynccontextmanager
async def connection(params):
    async with stdio_client(params) as streams:
        async with ClientSession(*streams, read_timeout_seconds=timedelta(seconds=45)) as session:
            await session.initialize()
            yield session


class FilesystemMCPClient:
    def __init__(self, workspace):
        env = {k: v for k, v in os.environ.items() if k.startswith("MCP_")}
        if workspace is not None:
            env["MCP_WORKSPACE"] = str(Path(workspace).resolve())
        self.params = StdioServerParameters(command=sys.executable, env=env,
                                            args=[str(Path(__file__).with_name("filesystem_mcp_server.py"))])
        self.stack = ExitStack()
        finalize(self, self.stack.close)
        self.session = None

    def close(self):
        self.session = None
        self.stack.close()

    def request(self, method, *args):
        try:
            if self.session is None:
                self.portal = self.stack.enter_context(start_blocking_portal())
                context = self.portal.wrap_async_context_manager(connection(self.params))
                self.session = self.stack.enter_context(context)
            return self.portal.call(getattr(self.session, method), *args)
        except McpError as exc:
            raise ValueError(exc.error.message) from exc
        except Exception as exc:
            self.close()
            raise RuntimeError(f"Filesystem MCP connection failed: {exc}") from exc

    def call_tool(self, name, **arguments):
        result = self.request("call_tool", name, arguments)
        if result.isError:
            raise ValueError(result.content[0].text)
        data = result.structuredContent
        return data["result"] if name == "list_files" else data

    def read_resource(self, uri):
        result = self.request("read_resource", AnyUrl(uri))
        return json.loads(result.contents[0].text)
