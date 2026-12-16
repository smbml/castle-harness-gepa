"""Castle actor backend powered by the signed-in Claude CLI via claude-agent-sdk.

Maintains a single persistent SDK session per episode for prompt caching and
passes inline orthographic target drawings natively, returning schema-validated
tool calls compatible with ``castle_harness.agent.run_episode``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from castle_harness.backends import Backend


def _load_sdk():
    try:
        import claude_agent_sdk as sdk
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "claude_agent_sdk is required for the claude-sdk backend. "
            "Install optional dependencies with: pip install -r requirements-claude.txt"
        ) from exc
    return sdk

_TURN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "content": {
            "type": "string",
            "description": "Concise reasoning or status note for this turn.",
        },
        "tool_calls": {
            "type": "array",
            "description": "Zero or more tool calls to execute next. Call at most one move_part per turn.",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "arguments_json": {
                        "type": "string",
                        "description": "Valid JSON object string of named arguments for this tool.",
                    },
                },
                "required": ["name", "arguments_json"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["content", "tool_calls"],
    "additionalProperties": False,
}


def _strip_api_env_overrides() -> dict[str, str]:
    """Ensure first-party Claude CLI auth is used without stale env overrides."""
    blocked = {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
        "CLAUDE_CODE_USE_MANTLE",
    }
    return {k: "" for k in blocked if os.environ.get(k)}


def _format_tools_spec(tools: list[dict[str, Any]]) -> str:
    specs = []
    for item in tools or []:
        fn = item.get("function", item)
        specs.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {}),
            }
        )
    return json.dumps(specs, indent=2)


def _image_block(url: str) -> dict[str, Any]:
    if url.startswith("data:"):
        header, data = url.split(",", 1)
        media_type = header.removeprefix("data:").split(";", 1)[0]
    else:
        image_path = Path(url.removeprefix("file://"))
        if not image_path.is_file():
            raise FileNotFoundError(f"image reference does not exist: {image_path}")
        media_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
        data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": media_type,
            "data": data,
        },
    }


def _build_delta_blocks(
    new_messages: list[dict[str, Any]], seen_images: set[str]
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for msg in new_messages:
        role = msg.get("role", "user")
        if role == "system":
            continue
        if role == "assistant":
            # Intervening orchestration-dispatched tool calls.
            calls = msg.get("tool_calls") or []
            summary = []
            if msg.get("content"):
                summary.append(str(msg["content"]))
            if calls:
                summary.append(
                    "Orchestration dispatched tool calls: "
                    + json.dumps(
                        [{"name": c["name"], "arguments": c["arguments"]} for c in calls]
                    )
                )
            if summary:
                blocks.append({"type": "text", "text": "\n".join(summary)})
            continue
        if role == "tool":
            blocks.append(
                {
                    "type": "text",
                    "text": f"[tool_result id={msg.get('tool_call_id', '')}]\n{msg.get('content', '')}",
                }
            )
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            if content:
                blocks.append({"type": "text", "text": content})
        elif isinstance(content, list):
            for part in content:
                ptype = part.get("type")
                if ptype == "text":
                    blocks.append({"type": "text", "text": part["text"]})
                elif ptype == "image_url":
                    url = part["image_url"]["url"]
                    if url not in seen_images:
                        seen_images.add(url)
                        blocks.append(_image_block(url))
    return blocks or [{"type": "text", "text": "Continue."}]


class ClaudeSDKActorBackend(Backend):
    """Stateful per-episode actor backend using the signed-in Claude CLI."""

    supports_images = True

    def __init__(
        self,
        model: str = "claude-haiku-4-5",
        *,
        cli: Path | str | None = None,
        effort: str | None = "low",
    ):
        self.model = model
        cli_path = cli or (Path.home() / ".local/bin/claude")
        if not Path(cli_path).exists():
            cli_path = shutil.which("claude")
        if not cli_path:
            raise FileNotFoundError("Claude CLI not found")
        self.cli = Path(cli_path).resolve()
        self.effort = effort
        self._loop: asyncio.AbstractEventLoop | None = None
        self._client: Any = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._sent_count = 0
        self._seen_images: set[str] = set()
        self._call_seq = 0
        self._closed = False

    async def _ensure_client(
        self, system_prompt: str, tools: list[dict[str, Any]]
    ) -> Any:
        if self._client is not None:
            return self._client
        sdk = _load_sdk()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="castle-claude-actor-")
        full_system = (
            system_prompt.strip()
            + "\n\n## Available Tools (call via structured JSON `tool_calls`)\n"
            + "Return a JSON object with `content` (brief reasoning) and `tool_calls` "
            + "(array of `{name, arguments_json}`). Each `arguments_json` must be a "
            + "valid JSON object string matching that tool's parameters. "
            + "Never call more than one `move_part` per turn.\n\n"
            + _format_tools_spec(tools)
        )
        opts_kwargs: dict[str, Any] = dict(
            cli_path=self.cli,
            model=self.model,
            cwd=self._tmpdir.name,
            system_prompt=full_system,
            tools=[],
            setting_sources=[],
            strict_mcp_config=True,
            permission_mode="dontAsk",
            output_format={"type": "json_schema", "schema": _TURN_SCHEMA},
        )
        env_overrides = _strip_api_env_overrides()
        if env_overrides:
            opts_kwargs["env"] = env_overrides
        if self.effort:
            opts_kwargs["effort"] = self.effort
        client = sdk.ClaudeSDKClient(options=sdk.ClaudeAgentOptions(**opts_kwargs))
        await client.__aenter__()
        self._client = client
        return client

    async def _respond_async(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, int]]:
        system = "\n".join(
            str(m["content"]) for m in messages if m.get("role") == "system"
        )
        client = await self._ensure_client(system, tools)
        sdk = _load_sdk()
        delta = messages[self._sent_count :]
        blocks = _build_delta_blocks(delta, self._seen_images)

        async def _query_blocks(payload_blocks: list[dict[str, Any]]) -> Any:
            async def stream():
                yield {
                    "type": "user",
                    "message": {"role": "user", "content": payload_blocks},
                }

            await client.query(stream())
            term: Any = None
            async for message in client.receive_response():
                if isinstance(message, sdk.ResultMessage):
                    term = message
            return term

        terminal = await _query_blocks(blocks)
        extra_in = 0
        extra_out = 0
        if (
            terminal is not None
            and terminal.subtype == "error_max_structured_output_retries"
        ):
            u0 = terminal.usage or {}
            extra_in += (
                int(u0.get("input_tokens") or 0)
                + int(u0.get("cache_read_input_tokens") or 0)
                + int(u0.get("cache_creation_input_tokens") or 0)
            )
            extra_out += int(u0.get("output_tokens") or 0)
            terminal = await _query_blocks(
                [
                    {
                        "type": "text",
                        "text": (
                            "Format error on your previous response. Reply concisely as valid JSON "
                            'matching {"content": "...", "tool_calls": [{"name": "...", "arguments_json": "{...}"}]}.'
                        ),
                    }
                ]
            )
        if terminal is None or terminal.subtype != "success" or terminal.is_error:
            detail = getattr(terminal, "subtype", "no_result")
            if detail == "error_max_structured_output_retries":
                u1 = (terminal.usage or {}) if terminal is not None else {}
                in_tok = extra_in + (
                    int(u1.get("input_tokens") or 0)
                    + int(u1.get("cache_read_input_tokens") or 0)
                    + int(u1.get("cache_creation_input_tokens") or 0)
                )
                out_tok = extra_out + int(u1.get("output_tokens") or 0)
                self._sent_count = len(messages) + 1
                return (
                    {"content": f"[structured_output_error: {detail}]", "tool_calls": []},
                    {"input_tokens": in_tok, "output_tokens": out_tok},
                )
            raise RuntimeError(f"ClaudeSDKActorBackend failed: {detail}")

        raw = terminal.structured_output
        if not isinstance(raw, dict):
            try:
                raw = json.loads(terminal.result or "{}")
            except ValueError:
                raw = {"content": str(terminal.result or ""), "tool_calls": []}
        tool_calls = []
        for item in raw.get("tool_calls") or []:
            self._call_seq += 1
            arg_str = item.get("arguments_json", "{}")
            try:
                parsed = json.loads(arg_str) if isinstance(arg_str, str) else arg_str
                if not isinstance(parsed, dict):
                    parsed = {}
            except ValueError:
                parsed = {}
            tool_calls.append(
                {
                    "id": f"claude-{self._call_seq}",
                    "name": item["name"],
                    "arguments": parsed,
                }
            )
        usage = terminal.usage or {}
        in_tok = extra_in + (
            int(usage.get("input_tokens") or 0)
            + int(usage.get("cache_read_input_tokens") or 0)
            + int(usage.get("cache_creation_input_tokens") or 0)
        )
        out_tok = extra_out + int(usage.get("output_tokens") or 0)
        # Account for the assistant turn that run_episode will immediately append.
        self._sent_count = len(messages) + 1
        return (
            {"content": str(raw.get("content") or ""), "tool_calls": tool_calls},
            {"input_tokens": in_tok, "output_tokens": out_tok},
        )

    def respond(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, int]]:
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        return self._loop.run_until_complete(self._respond_async(messages, tools))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._client is not None and self._loop is not None:
                self._loop.run_until_complete(self._client.__aexit__(None, None, None))
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._client = None
            if self._loop is not None:
                self._loop.close()
                self._loop = None
            if self._tmpdir is not None:
                self._tmpdir.cleanup()
                self._tmpdir = None

    def __del__(self) -> None:
        self.close()


class ClaudeSDKTextBackend(Backend):
    """One-shot plain-text backend via signed-in Claude CLI (e.g. for continual reflect)."""

    supports_images = False

    def __init__(
        self,
        model: str = "claude-haiku-4-5",
        *,
        cli: Path | str | None = None,
        effort: str | None = "low",
    ):
        self.model = model
        cli_path = cli or (Path.home() / ".local/bin/claude")
        if not Path(cli_path).exists():
            cli_path = shutil.which("claude")
        if not cli_path:
            raise FileNotFoundError("Claude CLI not found")
        self.cli = Path(cli_path).resolve()
        self.effort = effort

    async def _respond_async(
        self, messages: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, int]]:
        system = "\n".join(
            str(m["content"]) for m in messages if m.get("role") == "system"
        )
        user_text = "\n\n".join(
            str(m["content"]) for m in messages if m.get("role") != "system"
        )
        with tempfile.TemporaryDirectory(prefix="castle-claude-reflect-") as tmpdir:
            opts_kwargs: dict[str, Any] = dict(
                cli_path=self.cli,
                model=self.model,
                cwd=tmpdir,
                system_prompt=system,
                tools=[],
                setting_sources=[],
                strict_mcp_config=True,
                permission_mode="dontAsk",
                max_turns=1,
            )
            env_overrides = _strip_api_env_overrides()
            if env_overrides:
                opts_kwargs["env"] = env_overrides
            if self.effort:
                opts_kwargs["effort"] = self.effort
            sdk = _load_sdk()
            terminal: Any = None
            chunks: list[str] = []
            async with sdk.ClaudeSDKClient(
                options=sdk.ClaudeAgentOptions(**opts_kwargs)
            ) as client:
                await client.query(user_text)
                async for message in client.receive_response():
                    if isinstance(message, sdk.AssistantMessage):
                        for block in getattr(message, "content", []) or []:
                            txt = getattr(block, "text", None)
                            if txt:
                                chunks.append(txt)
                    elif isinstance(message, sdk.ResultMessage):
                        terminal = message
            if terminal is None or terminal.subtype != "success" or terminal.is_error:
                detail = getattr(terminal, "subtype", "no_result")
                raise RuntimeError(f"ClaudeSDKTextBackend failed: {detail}")
            text = (terminal.result or "").strip() or "\n".join(chunks).strip()
            usage = terminal.usage or {}
            in_tok = (
                int(usage.get("input_tokens") or 0)
                + int(usage.get("cache_read_input_tokens") or 0)
                + int(usage.get("cache_creation_input_tokens") or 0)
            )
            out_tok = int(usage.get("output_tokens") or 0)
            return (
                {"content": text, "tool_calls": []},
                {"input_tokens": in_tok, "output_tokens": out_tok},
            )

    def respond(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, int]]:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(self._respond_async(messages))
        finally:
            loop.close()
