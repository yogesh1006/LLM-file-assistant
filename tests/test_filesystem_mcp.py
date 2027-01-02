"""Protocol and graph tests against actual stdio subprocesses, without API keys."""
import json
from threading import Timer

import pytest

from filesystem_mcp_client import FilesystemMCPClient
from matching_agent import MatchingAgent
from test_matching_agent import Index, ScriptedModel


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "resumes").mkdir()
    (tmp_path / "resumes/A B.txt").write_text("Python and C++")
    return tmp_path


@pytest.fixture
def client(workspace, monkeypatch):
    monkeypatch.setenv("MCP_MAX_BATCH_SIZE", "2")
    client = FilesystemMCPClient(workspace)
    try:
        yield client
    finally:
        client.close()


def test_discovery_and_resources(client):
    assert {t.name for t in client.request("list_tools").tools} == {
        "read_file", "list_files", "search_in_file", "write_file", "watch_directory", "batch_process"}
    assert {str(r.uri) for r in client.request("list_resources").resources} == {
        "filesystem://resumes", "filesystem://outputs"}
    templates = client.request("list_resource_templates").resourceTemplates
    assert {r.name for r in templates} == {"resume", "report", "matches"}
    assert client.read_resource("filesystem://resumes")[0]["name"] == "A B.txt"
    assert client.read_resource("filesystem://resume/A%20B.txt")["content"] == "Python and C++"
    assert client.read_resource("filesystem://search/A%20B.txt/C%2B%2B")["match_count"] == 1
    client.call_tool("write_file", filepath="output/test.md", content="report")
    assert client.read_resource("filesystem://outputs")[0]["name"] == "test.md"
    assert client.read_resource("filesystem://report/test.md")["content"] == "report"


def test_errors(client, workspace):
    with pytest.raises(ValueError) as missing:
        client.read_resource("filesystem://resume/missing.txt")
    assert missing.value.__cause__.error.code == -32002
    (workspace / "resumes/link.txt").symlink_to(workspace / "resumes/A B.txt")
    for path in ("../secret.txt", "resumes/link.txt", "bad.exe"):
        assert client.request("call_tool", "read_file", {"filepath": path}).isError
    with pytest.raises(ValueError, match="overwrite"):
        client.call_tool("write_file", filepath="resumes/A B.txt", content="overwrite")
    with pytest.raises(ValueError, match="Supply 1 to 2"):
        client.call_tool("batch_process", filepaths=["a", "b", "c"])


def test_watch_and_batch(client, workspace):
    assert client.call_tool("watch_directory", timeout=0)["count"] == 0
    (workspace / "resumes/ignore.tmp").touch()
    timer = Timer(0.1, (workspace / "resumes/new.txt").write_text, args=["Python"])
    timer.start()
    event = client.call_tool("watch_directory", timeout=2)
    timer.join()
    assert [row["name"] for row in event["new_files"]] == ["new.txt"]
    assert client.call_tool("watch_directory", timeout=0)["count"] == 0
    batch = client.call_tool("batch_process", filepaths=["missing.txt", "resumes/new.txt"])
    assert batch["failed"] == batch["successful"] == 1
    assert batch["results"][1]["content"] == "Python"


def test_graph_uses_resources_and_tools(workspace):
    model = ScriptedModel(("ResumeFile", {"operation": "list"}),
                          ("ResumeFile", {"operation": "read", "path": "resumes/A B.txt"}), "Done")
    agent = MatchingAgent(Index(), workspace, model=model)
    try:
        assert agent.ask("List and read the resume") == "Done"
        assert "A B.txt" in model.prompts[1][-1].content
        assert "Python" in model.prompts[2][-1].content
        assert json.loads(agent.ask("/watch resumes 0"))["count"] == 0
        result = json.loads(agent.ask('/batch search Python "resumes/A B.txt"'))
        assert result["results"][0]["match_count"] == 1
    finally:
        agent.mcp.close()


def test_json_rpc_wire(workspace):
    import os
    from pathlib import Path
    import subprocess
    import sys

    server = Path(__file__).resolve().parents[1] / "filesystem_mcp_server.py"
    messages = [
        {"id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"}}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "resources/read", "params": {}},
        {"id": 3, "method": "unknown/method"},
    ]
    payload = "".join(json.dumps(dict(msg, jsonrpc="2.0")) + "\n" for msg in messages)
    result = subprocess.run([sys.executable, str(server)], input="{bad json\n" + payload, text=True,
                            env=dict(os.environ, MCP_WORKSPACE=str(workspace)),
                            capture_output=True, timeout=15, check=True)
    replies = {row["id"]: row for row in map(json.loads, result.stdout.splitlines())}
    assert replies[1]["jsonrpc"] == "2.0"
    assert "resources" in replies[1]["result"]["capabilities"]
    assert replies[2]["error"]["code"] == -32602
    assert replies[3]["error"]["code"] == -32601
    assert replies[None]["error"]["code"] == -32700
