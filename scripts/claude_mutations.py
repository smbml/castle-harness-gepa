"""Submit a Castle proposal stage using the signed-in, first-party Claude SDK."""

import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from castle_harness.evolution import read, save


def _load_jsonschema():
    try:
        import jsonschema
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "jsonschema is required for structured schema validation. "
            "Install optional dependencies with: pip install -r requirements-claude.txt"
        ) from exc
    return jsonschema


def _load_sdk():
    try:
        import claude_agent_sdk as sdk
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "claude_agent_sdk is required for Claude mutation scripts. "
            "Install optional dependencies with: pip install -r requirements-claude.txt"
        ) from exc
    return sdk


def verify_account(info, required_email):
    """Check the effective SDK session before sending any research data."""
    account = (info or {}).get("account", {})
    # Claude Code 2.1.334 reports a stored Team login without tokenSource.
    has_login = account.get("tokenSource") not in (None, "", "none") or (
        account.get("subscriptionType") == "Claude Team"
    )
    if (
        account.get("apiProvider") != "firstParty"
        or account.get("apiKeySource") not in (None, "none")
        or not has_login
        or not required_email
        or (account.get("email") or "").casefold() != required_email.casefold()
    ):
        raise PermissionError(
            "Claude SDK must report the requested email and first-party plan login. "
            "Check claude auth status and the active OAuth override."
        )


def digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


class ClaudeMutator:
    """Persist provider-scoped requests and accept only validated terminal results."""

    def __init__(
        self, directory, model, email, *, cli=None, client=None, workspace=None
    ):
        self.directory = Path(directory)
        self.model = model
        self.email = email
        self.client = client
        self.workspace = workspace
        cli = cli or shutil.which("claude")
        if not cli:
            raise FileNotFoundError("Choose an existing Claude CLI with --claude-cli")
        self.cli = Path(cli).absolute()

    @asynccontextmanager
    async def session(self, prompt=None, schema=None):
        if any(
            os.environ.get(key)
            for key in (
                "ANTHROPIC_API_KEY",
                "ANTHROPIC_AUTH_TOKEN",
                "ANTHROPIC_BASE_URL",
                "CLAUDE_CODE_USE_BEDROCK",
                "CLAUDE_CODE_USE_VERTEX",
                "CLAUDE_CODE_USE_FOUNDRY",
                "CLAUDE_CODE_USE_MANTLE",
            )
        ):
            raise PermissionError(
                "Claude subscription stages require first-party login"
            )
        with tempfile.TemporaryDirectory() as cwd:
            sdk = _load_sdk()
            client_cls = self.client or sdk.ClaudeSDKClient
            servers, allowed = self.workspace.sdk_tools() if self.workspace else ({}, [])
            options = sdk.ClaudeAgentOptions(
                cli_path=self.cli,
                model=self.model,
                cwd=cwd,
                system_prompt=prompt,
                tools=[],
                mcp_servers=servers,
                allowed_tools=allowed,
                setting_sources=[],
                strict_mcp_config=True,
                permission_mode="dontAsk",
                output_format={"type": "json_schema", "schema": schema}
                if schema
                else None,
            )
            async with client_cls(options=options) as client:
                info = await client.get_server_info()
                verify_account(info, self.email)
                yield client, info

    async def check_login(self):
        """Initialize the actual SDK, without submitting a prompt."""
        sdk = _load_sdk()
        async with self.session() as (_, info):
            return {
                "email": info["account"]["email"],
                "provider": info["account"]["apiProvider"],
                "sdk_version": sdk.__version__,
                "cli_version": info.get("claude_code_version"),
            }

    def stage_directory(self, session, stage):
        identity = [self.model, self.email.casefold(), session, stage]
        return self.directory / "claude-requests" / digest(identity)

    async def generate(self, session, stage, prompt, payload, schema):
        directory = self.stage_directory(session, stage)
        directory.mkdir(parents=True, exist_ok=True)
        spec = dict(
            role=stage,
            model=self.model,
            provider="claude-agent-sdk",
            session=session,
            prompt=prompt,
            payload=payload,
            schema=schema,
        )
        key = digest(spec)
        packet = directory / "request.json"
        receipt = directory / "receipt.json"
        # Content-key ownership is exclusive across processes. A crash after intent
        # may have consumed quota, so only an explicit reconciliation can retry.
        jsonschema = _load_jsonschema()
        if receipt.exists():
            result = read(receipt)
            if result["request_sha256"] != key:
                raise ValueError("Existing Claude stage has different inputs")
            if result["status"] != "completed":
                raise RuntimeError(
                    "Claude stage has a recorded failure: " + result["reason"]
                )
            jsonschema.validate(result["output"], schema)
            return result["output"]
        intent = directory / "submitted"
        if intent.exists():
            raise RuntimeError("Prior Claude submission is uncertain")
        sdk = _load_sdk()
        async with self.session(prompt, schema) as (client, info):
            try:
                intent.touch(exist_ok=False)
            except FileExistsError as error:
                raise RuntimeError(
                    "Concurrent or uncertain Claude submission"
                ) from error
            save(packet, spec)
            await client.query(json.dumps(payload, sort_keys=True, ensure_ascii=False))
            models, terminal = [], None
            async for message in client.receive_response():
                if isinstance(message, sdk.AssistantMessage):
                    models.append(message.model)
                if isinstance(message, sdk.ResultMessage):
                    terminal = message
        entry = dict(
            request_sha256=key,
            requested_model=self.model,
            models=sorted(set(models)),
            sdk_version=sdk.__version__,
            cli_version=info.get("claude_code_version"),
        )
        if terminal is None:
            raise RuntimeError(
                "Claude ended without a terminal result; submission uncertain"
            )
        entry.update(
            session_id=terminal.session_id,
            usage=terminal.usage,
            subtype=terminal.subtype,
            stop_reason=terminal.stop_reason,
            sdk_estimated_cost_usd=terminal.total_cost_usd,
        )
        try:
            if (
                terminal.subtype != "success"
                or terminal.is_error
                or terminal.stop_reason
                in ("max_tokens", "refusal", "model_context_window_exceeded")
                or self.model not in models
            ):
                raise ValueError(
                    f"Unsuccessful Claude result: {terminal.subtype}, {terminal.stop_reason}, {models}"
                )
            jsonschema.validate(terminal.structured_output, schema)
        except (ValueError, jsonschema.ValidationError) as error:
            reason = (
                error.message
                if isinstance(error, jsonschema.ValidationError)
                else str(error)
            )
            save(receipt, dict(entry, status="failed", reason=reason))
            raise ValueError(reason) from error
        save(
            receipt, dict(entry, status="completed", output=terminal.structured_output)
        )
        return terminal.structured_output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify subscription identity with no model inference."
    )
    parser.add_argument("--email", required=True)
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--cli", type=Path)
    args = parser.parse_args()
    mutator = ClaudeMutator(Path.cwd(), args.model, args.email, cli=args.cli)
    try:
        print(json.dumps(asyncio.run(mutator.check_login())))
    except PermissionError as error:
        parser.exit(1, str(error) + "\n")
