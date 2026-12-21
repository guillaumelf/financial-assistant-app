import json
from types import SimpleNamespace

import pytest

from src.agent import mcp_client as mc


def test_simplify_schema_hides_pinned_params():
    schema = {
        "title": "searchArguments",
        "type": "object",
        "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}},
        "required": ["query", "max_results"],
    }
    out = mc.simplify_schema(schema, {"max_results"})
    assert out == {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    assert "max_results" in schema["properties"]  # original untouched
    assert mc.simplify_schema(None, set()) == {"type": "object", "properties": {}}


def test_truncate():
    assert mc.truncate("abc", 10) == "abc"
    out = mc.truncate("x" * 100, 40)
    assert len(out) == 40 and out.endswith("[truncated]")


def test_load_config_skips_disabled(tmp_path):
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps(
            {
                "servers": {
                    "web": {
                        "command": "srv",
                        "allowed_tools": ["search"],
                        "fixed_args": {"search": {"max_results": 5}},
                        "tool_descriptions": {"search": "Short."},
                    },
                    "off": {"command": "x", "enabled": False},
                }
            }
        )
    )
    (cfg,) = mc.load_mcp_config(path)
    assert cfg.key == "web" and cfg.allowed_tools == ("search",)
    assert cfg.fixed_args == {"search": {"max_results": 5}}
    assert mc.load_mcp_config(tmp_path / "missing.json") == []


def test_project_config_is_valid():
    (web,) = mc.load_mcp_config()
    assert web.key == "web" and set(web.allowed_tools) == {"search", "fetch_content"}
    assert mc.resolve_command(web.command) is not None  # installed in the project venv


def fake_server(config: mc.McpServerConfig, listed, call_result) -> tuple[mc.McpServer, list]:
    """McpServer whose session is replaced by an in-memory fake."""
    calls: list = []

    class FakeSession:
        async def list_tools(self):
            return SimpleNamespace(tools=listed)

        async def call_tool(self, name, args):
            calls.append((name, args))
            return call_result

    server = mc.McpServer(config)

    async def session_call(fn):
        return await fn(FakeSession())

    server._session_call = session_call
    return server, calls


def tool(name: str, props: dict) -> SimpleNamespace:
    schema = {"type": "object", "properties": props, "required": list(props)}
    return SimpleNamespace(name=name, description=f"Long {name} docs", input_schema=schema)


CONFIG = mc.McpServerConfig(
    key="web",
    command="srv",
    allowed_tools=("search",),
    fixed_args={"search": {"max_results": 5, "region": None}},
    tool_descriptions={"search": "Short search."},
    max_result_chars=50,
)


def test_list_tools_filters_and_converts():
    listed = [
        tool("search", {"query": {}, "max_results": {}, "region": {}}),
        tool("expand_link", {"token": {}}),
    ]
    server, _ = fake_server(CONFIG, listed, None)
    (search,) = server.list_tools()
    spec = search.to_ollama()["function"]
    assert spec["name"] == "web_search"
    assert spec["description"] == "Short search."
    assert spec["parameters"]["properties"] == {"query": {}}
    assert spec["parameters"]["required"] == ["query"]


def test_call_tool_injects_fixed_args_and_truncates():
    result = SimpleNamespace(content=[SimpleNamespace(text="r" * 200)], is_error=False)
    server, calls = fake_server(CONFIG, [], result)
    text = server.call_tool("search", {"query": "asml", "max_results": 99, "region": "x"})
    assert calls == [("search", {"query": "asml", "max_results": 5})]  # None = hidden, not sent
    assert len(text) == 50 and text.endswith("[truncated]")


def test_call_tool_error_result_raises():
    result = SimpleNamespace(content=[SimpleNamespace(text="boom")], is_error=True)
    server, _ = fake_server(CONFIG, [], result)
    with pytest.raises(mc.McpToolError, match="boom"):
        server.call_tool("search", {"query": "q"})


def test_discover_records_missing_command():
    config = mc.McpServerConfig(key="ghost", command="definitely-not-installed-mcp-xyz")
    box = mc.discover_toolbox([config])
    assert box.tools == [] and "ghost" in box.errors
    with pytest.raises(mc.McpToolError):
        box.call("ghost_search", {})
