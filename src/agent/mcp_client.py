"""Minimal synchronous MCP (Model Context Protocol) client for the Ollama agent.

Servers are declared in ``config/mcp_servers.json``. Each server is started over stdio for
the duration of a call (simple and robust across Streamlit reruns; a cold start costs ~1 s).
Its tools are converted to Ollama tool schemas, namespaced with the server key
(``web`` + ``search`` -> ``web_search``) and simplified for small local models:

- ``allowed_tools`` restricts which server tools the LLM sees;
- ``fixed_args`` pins parameters (removed from the schema, injected at call time;
  ``null`` hides the parameter without sending it);
- ``max_result_chars`` truncates results to protect small context windows;
- ``tool_descriptions`` replaces verbose server descriptions with short, LLM-friendly ones.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import shutil
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "mcp_servers.json"
DEFAULT_MAX_RESULT_CHARS = 4000
DEFAULT_TIMEOUT_S = 45.0
TRUNCATION_NOTE = "\n… [truncated]"


class McpToolError(RuntimeError):
    """An MCP server could not be started or a tool call failed."""


# Errors raised by the stdio transport / session (anyio wraps them in ExceptionGroups).
_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    TimeoutError,
    MCPError,
    ExceptionGroup,
    RuntimeError,
    ValueError,
)


@dataclass(frozen=True)
class McpServerConfig:
    key: str
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    allowed_tools: tuple[str, ...] | None = None
    fixed_args: dict[str, dict[str, Any]] = field(default_factory=dict)
    max_result_chars: int = DEFAULT_MAX_RESULT_CHARS
    timeout_s: float = DEFAULT_TIMEOUT_S
    description: str = ""
    tool_descriptions: dict[str, str] = field(default_factory=dict)


def load_mcp_config(path: Path = CONFIG_PATH) -> list[McpServerConfig]:
    """Enabled servers from the JSON config (missing file -> no servers)."""
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    servers = []
    for key, spec in raw.get("servers", {}).items():
        if not spec.get("enabled", True):
            continue
        allowed = spec.get("allowed_tools")
        servers.append(
            McpServerConfig(
                key=key,
                command=spec["command"],
                args=tuple(spec.get("args", [])),
                env={k: str(v) for k, v in spec.get("env", {}).items()},
                allowed_tools=tuple(allowed) if allowed is not None else None,
                fixed_args=spec.get("fixed_args", {}),
                max_result_chars=int(spec.get("max_result_chars", DEFAULT_MAX_RESULT_CHARS)),
                timeout_s=float(spec.get("timeout_s", DEFAULT_TIMEOUT_S)),
                description=spec.get("description", ""),
                tool_descriptions=spec.get("tool_descriptions", {}),
            )
        )
    return servers


def resolve_command(command: str) -> str | None:
    """Absolute path of the server executable: project venv first, then ``PATH``."""
    if os.path.isabs(command):
        return command if Path(command).exists() else None
    local = Path(sys.executable).parent / command
    if local.exists():
        return str(local)
    return shutil.which(command)


@dataclass(frozen=True)
class McpTool:
    server: str
    name: str
    description: str
    parameters: dict[str, Any]

    @property
    def qualified_name(self) -> str:
        return f"{self.server}_{self.name}"

    def to_ollama(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.qualified_name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def simplify_schema(schema: dict[str, Any] | None, hidden: set[str]) -> dict[str, Any]:
    """Drop pinned/hidden parameters from a JSON schema (properties and ``required``)."""
    schema = copy.deepcopy(schema) if schema else {}
    schema.setdefault("type", "object")
    props = schema.setdefault("properties", {})
    for name in hidden:
        props.pop(name, None)
    if "required" in schema:
        schema["required"] = [r for r in schema["required"] if r not in hidden]
    schema.pop("title", None)
    return schema


def truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[: max_chars - len(TRUNCATION_NOTE)] + TRUNCATION_NOTE


def _result_text(result: Any) -> str:
    parts = [getattr(block, "text", None) for block in getattr(result, "content", None) or []]
    text = "\n".join(p for p in parts if p)
    if not text and getattr(result, "structured_content", None):
        text = json.dumps(result.structured_content, default=str)
    return text


class McpServer:
    """One configured stdio MCP server; each operation opens a short-lived session."""

    def __init__(self, config: McpServerConfig) -> None:
        self.config = config

    def _params(self) -> StdioServerParameters:
        command = resolve_command(self.config.command)
        if command is None:
            raise McpToolError(f"MCP server command not found: {self.config.command}")
        return StdioServerParameters(
            command=command, args=list(self.config.args), env=dict(self.config.env)
        )

    async def _session_call[T](self, fn: Callable[[ClientSession], Awaitable[T]]) -> T:
        params = self._params()
        with open(os.devnull, "w") as devnull:  # the server logs verbosely on stderr
            async with (
                stdio_client(params, errlog=devnull) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                return await fn(session)

    def _run[T](self, fn: Callable[[ClientSession], Awaitable[T]]) -> T:
        async def bounded() -> T:
            return await asyncio.wait_for(self._session_call(fn), self.config.timeout_s)

        try:
            return asyncio.run(bounded())
        except McpToolError:
            raise
        except _TRANSPORT_ERRORS as exc:
            logger.warning("MCP server %s failed: %r", self.config.key, exc)
            raise McpToolError(f"MCP server '{self.config.key}' failed: {exc}") from exc

    def list_tools(self) -> list[McpTool]:
        async def fetch(session: ClientSession) -> Any:
            return await session.list_tools()

        listed = self._run(fetch)
        allowed = self.config.allowed_tools
        tools = []
        for tool in listed.tools:
            if allowed is not None and tool.name not in allowed:
                continue
            hidden = set(self.config.fixed_args.get(tool.name, {}))
            tools.append(
                McpTool(
                    server=self.config.key,
                    name=tool.name,
                    description=self.config.tool_descriptions.get(
                        tool.name, (tool.description or "").strip()
                    ),
                    parameters=simplify_schema(tool.input_schema, hidden),
                )
            )
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        fixed = self.config.fixed_args.get(name, {})
        args = {k: v for k, v in arguments.items() if k not in fixed}
        args.update({k: v for k, v in fixed.items() if v is not None})

        async def call(session: ClientSession) -> Any:
            return await session.call_tool(name, args)

        result = self._run(call)
        text = _result_text(result)
        if getattr(result, "is_error", False):
            raise McpToolError(text or f"{name} returned an error")
        return truncate(text or "(empty result)", self.config.max_result_chars)


@dataclass
class McpToolbox:
    """All tools discovered on the configured servers, plus per-server startup errors."""

    tools: list[McpTool] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    servers: dict[str, McpServer] = field(default_factory=dict)

    def find(self, qualified_name: str) -> McpTool | None:
        return next((t for t in self.tools if t.qualified_name == qualified_name), None)

    def call(self, qualified_name: str, arguments: dict[str, Any]) -> str:
        tool = self.find(qualified_name)
        if tool is None:
            raise McpToolError(f"Unknown MCP tool: {qualified_name}")
        return self.servers[tool.server].call_tool(tool.name, arguments)


def discover_toolbox(configs: list[McpServerConfig] | None = None) -> McpToolbox:
    """Start each enabled server once to list its tools; failures are recorded, not raised."""
    box = McpToolbox()
    for config in load_mcp_config() if configs is None else configs:
        server = McpServer(config)
        try:
            tools = server.list_tools()
        except McpToolError as exc:
            box.errors[config.key] = str(exc)
            continue
        box.servers[config.key] = server
        box.tools.extend(tools)
    return box
