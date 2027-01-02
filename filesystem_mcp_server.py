"""Local JSON-RPC filesystem server. stdout belongs to MCP."""
import asyncio
import json
import sys

import anyio
from pathlib import Path
from time import monotonic
from typing import Any, Literal
from urllib.parse import unquote

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ResourceError
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import McpError
from mcp.types import ErrorData, INVALID_PARAMS
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from fs_tools import FileTools, READABLE, MAX_FILE_BYTES


async def rpc_lines(stdin, stdout):
    """Handle envelopes the SDK would otherwise discard or classify as invalid params."""
    methods = {"initialize", "ping", "tools/list", "tools/call", "resources/list",
               "resources/templates/list", "resources/read"}
    async for line in stdin:
        request_id = None
        try:
            msg = json.loads(line)
        except (ValueError, UnicodeError):
            code, message = -32700, "Parse error"
        else:
            if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
                code, message = -32600, "Invalid Request"
            elif "method" not in msg and ("result" in msg or "error" in msg):
                yield line
                continue
            elif not isinstance(msg.get("method"), str) or (
                "id" in msg and type(msg["id"]) not in (int, str)
            ):
                code, message = -32600, "Invalid Request"
            elif "id" not in msg or msg["method"] in methods:
                yield line
                continue
            else:
                request_id = msg["id"]
                code, message = -32601, "Method not found"
        response = {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}
        await stdout.write(json.dumps(response) + "\n")
        await stdout.flush()


class FilesystemServer(FastMCP):
    async def run_stdio_async(self):
        stdin = anyio.wrap_file(sys.stdin.buffer)
        stdout = anyio.wrap_file(sys.stdout)
        async with stdio_server(stdin=rpc_lines(stdin, stdout), stdout=stdout) as streams:
            server = self._mcp_server
            await server.run(*streams, server.create_initialization_options())

    async def read_resource(self, uri):
        try:
            return await super().read_resource(uri)
        except (ResourceError, ValueError) as exc:
            message = str(exc)
            missing = any(text in message for text in
                          ("Unknown resource", "File not found", "Directory not found"))
            raise McpError(ErrorData(code=-32002 if missing else INVALID_PARAMS,
                                     message=message)) from exc


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MCP_", env_file=".env", extra="ignore")
    workspace: Path = Path(__file__).resolve().parent
    max_batch_size: int = Field(20, ge=1, le=100)
    max_workers: int = Field(4, ge=1, le=16)
    watch_interval: float = Field(0.25, ge=0.05, le=5)


def create_server(settings: Settings):
    server = FilesystemServer("filesystem", log_level="WARNING")
    files = FileTools(settings.workspace)
    workers = asyncio.Semaphore(settings.max_workers)

    def validate(path: str):
        relative = Path(path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Use a relative path inside the workspace")
        current = files.workspace
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                raise ValueError("Symlinks are not allowed in workspace paths")

    def checked(value):
        status = value[0] if isinstance(value, list) and value else value
        if isinstance(status, dict) and status.get("success") is False:
            raise ValueError(status["error"])
        return value

    @server.tool()
    def list_files(directory: str, extension: str | None = None) -> list[dict]:
        """List workspace files with metadata, optionally filtered by extension."""
        validate(directory)
        return checked(files.list_files(directory, extension))

    @server.tool()
    def read_file(filepath: str) -> dict[str, Any]:
        """Extract text and metadata from a workspace document."""
        validate(filepath)
        return checked(files.read_file(filepath))

    @server.tool()
    def search_in_file(filepath: str, keyword: str) -> dict[str, Any]:
        """Find literal, case-insensitive matches with surrounding text."""
        validate(filepath)
        return checked(files.search_in_file(filepath, keyword))

    @server.tool()
    def write_file(filepath: str, content: str) -> dict[str, Any]:
        """Create a new TXT or Markdown file without overwriting."""
        validate(filepath)
        return checked(files.write_file(filepath, content))

    def snapshot(directory):
        return {row["filepath"]: row for row in list_files(directory)
                if Path(row["name"]).suffix.lower() in READABLE}

    # Each stdio process serves one client. Retain the last observed names between calls.
    seen = {}
    watch_lock = asyncio.Lock()

    @server.tool()
    async def watch_directory(directory: str = "resumes", timeout: float = 5) -> dict[str, Any]:
        """Return new documents since the previous poll, waiting up to 30 seconds."""
        if not 0 <= timeout <= 30:
            raise ValueError("Timeout must be between 0 and 30 seconds")
        if watch_lock.locked():
            raise ValueError("A watch is already active")
        async with watch_lock:
            key = str(Path(directory))
            deadline = monotonic() + timeout
            while True:
                current = await asyncio.to_thread(snapshot, directory)
                added = current.keys() - seen.get(key, current.keys())
                seen[key] = set(current)
                remaining = deadline - monotonic()
                if added or remaining <= 0:
                    return {"new_files": [current[k] for k in sorted(added)], "count": len(added)}
                await asyncio.sleep(min(settings.watch_interval, remaining))

    @server.tool()
    async def batch_process(filepaths: list[str], operation: Literal["read", "search"] = "read",
                            keyword: str | None = None) -> dict[str, Any]:
        """Read or search a bounded list of documents, preserving order and individual errors."""
        if not 1 <= len(filepaths) <= settings.max_batch_size:
            raise ValueError(f"Supply 1 to {settings.max_batch_size} files")
        if operation == "search" and not (keyword or "").strip():
            raise ValueError("Supply a search keyword")

        async def process(path):
            async with workers:
                try:
                    if operation == "read":
                        return await asyncio.to_thread(read_file, path)
                    return await asyncio.to_thread(search_in_file, path, keyword)
                except (OSError, ValueError) as exc:
                    return {"filepath": path, "success": False, "error": str(exc)}

        results = await asyncio.gather(*(process(p) for p in filepaths))
        if len(json.dumps(results).encode()) > MAX_FILE_BYTES:
            raise ValueError("Batch result exceeds 5 MB. Request fewer files.")
        success = sum(row["success"] for row in results)
        return {"results": results, "successful": success, "failed": len(results) - success}

    def document(folder, filename):
        name = unquote(filename)
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError("Expected a single filename")
        return f"{folder}/{name}"

    @server.resource("filesystem://resumes", mime_type="application/json")
    def catalog() -> str:
        """List available resume documents."""
        return json.dumps(list(snapshot("resumes").values()))

    @server.resource("filesystem://outputs", mime_type="application/json")
    def outputs() -> str:
        """List saved reports."""
        return json.dumps(list_files("output"))

    @server.resource("filesystem://resume/{filename}", mime_type="application/json")
    def resume(filename: str) -> str:
        """Read resume text and metadata."""
        return json.dumps(read_file(document("resumes", filename)))

    @server.resource("filesystem://report/{filename}", mime_type="application/json")
    def report(filename: str) -> str:
        """Read a saved report."""
        return json.dumps(read_file(document("output", filename)))

    @server.resource("filesystem://search/{filename}/{keyword}", mime_type="application/json")
    def matches(filename: str, keyword: str) -> str:
        """Read literal search results for a resume."""
        return json.dumps(search_in_file(document("resumes", filename), unquote(keyword)))

    return server


if __name__ == "__main__":
    create_server(Settings()).run(transport="stdio")
