"""Exercise the subscription transport with real SDK types and a local CLI double."""

import asyncio
from pathlib import Path
from unittest import mock

import pytest

sdk = pytest.importorskip("claude_agent_sdk")
from scripts.claude_mutations import ClaudeMutator

MODEL = "claude-opus-5-5"
EMAIL = "owner@example.com"
SCHEMA = {
    "type": "object",
    "required": ["decision"],
    "properties": {"decision": {"enum": ["propose", "abstain"]}},
}


class LocalClient:
    def __init__(self, options):
        self.options = options
        self.account = {
            "email": EMAIL,
            "apiProvider": "firstParty",
            "tokenSource": "claude.ai",
        }
        self.sent = []
        self.result = sdk.ResultMessage(
            "success",
            100,
            80,
            False,
            2,
            "session",
            stop_reason="end_turn",
            structured_output={"decision": "propose"},
            usage={"input_tokens": 50},
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def get_server_info(self):
        return {"account": self.account, "claude_code_version": "test"}

    async def query(self, user):
        self.sent.append(user)

    async def receive_response(self):
        yield sdk.AssistantMessage(content=[], model=MODEL)
        yield self.result


def invoke(mutator, payload=None):
    return asyncio.run(
        mutator.generate(
            "trial1", "author", "Write a tool.", payload or {"case": "A"}, SCHEMA
        )
    )


@pytest.fixture
def transport(tmp_path, monkeypatch):
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    client = LocalClient(None)
    factory = mock.Mock(return_value=client)
    model = ClaudeMutator(tmp_path, MODEL, EMAIL, cli=Path("/bin/true"), client=factory)
    return model, client, factory


def test_prompt_result_options_and_receipt_are_bound(transport):
    model, client, factory = transport
    assert invoke(model) == {"decision": "propose"}
    options = factory.call_args.kwargs["options"]
    assert options.model == MODEL and options.cli_path == Path("/bin/true")
    assert options.output_format == {"type": "json_schema", "schema": SCHEMA}
    assert (
        options.tools == []
        and options.strict_mcp_config
        and options.setting_sources == []
    )
    assert options.system_prompt == "Write a tool."
    assert len(client.sent) == 1 and '"case"' in client.sent[0]
    assert invoke(model) == {"decision": "propose"} and len(client.sent) == 1
    with pytest.raises(ValueError, match="different inputs"):
        invoke(model, {"case": "B"})


@pytest.mark.parametrize(
    "account",
    [
        {"apiProvider": "firstParty", "tokenSource": "claude.ai"},
        {
            "apiProvider": "firstParty",
            "email": "someone@else.com",
            "tokenSource": "claude.ai",
        },
        {"apiProvider": "firstParty", "email": EMAIL, "apiKeySource": "environment"},
        {"apiProvider": "bedrock", "email": EMAIL, "tokenSource": "claude.ai"},
    ],
)
def test_identity_checked_before_prompt(transport, account):
    model, client, _ = transport
    client.account = account
    with pytest.raises(PermissionError):
        invoke(model)
    assert not client.sent


@pytest.mark.parametrize("failure", ["error", "invalid", "length", "missing"])
def test_terminal_failures_cannot_be_replayed_as_success(transport, failure):
    model, client, _ = transport
    if failure == "error":
        client.result.is_error = True
    if failure == "invalid":
        client.result.structured_output = {"decision": "anything"}
    if failure == "length":
        client.result.stop_reason = "max_tokens"
    if failure == "missing":
        client.result.structured_output = None
    with pytest.raises(ValueError):
        invoke(model)
    with pytest.raises(RuntimeError, match="recorded failure"):
        invoke(model)
    assert len(client.sent) == 1


def test_lost_response_is_not_rebilled(transport):
    model, client, _ = transport
    client.query = mock.AsyncMock(side_effect=ConnectionError)
    with pytest.raises(ConnectionError):
        invoke(model)
    with pytest.raises(RuntimeError, match="uncertain"):
        invoke(model)
    assert client.query.await_count == 1


def test_workflow_routes_three_roles_independently(transport):
    pytest.importorskip("crafter_meta_harness")
    from scripts.review_workflow import proposal_call

    model, client, _ = transport
    offline = {role: model for role in ("synthesis", "author", "instruction_review")}
    for role in offline:
        result = asyncio.run(
            proposal_call(
                None,
                offline,
                "trial",
                role,
                role + "_1",
                "Analyze blocks.",
                {"case": role},
                SCHEMA,
            )
        )
        assert result == {"decision": "propose"}
    assert len(client.sent) == 3


def test_preflight_only_initializes_and_never_sends(transport):
    model, client, _ = transport
    report = asyncio.run(model.check_login())
    assert report["email"] == EMAIL and not client.sent
    client.account.pop("email")
    with pytest.raises(PermissionError):
        asyncio.run(model.check_login())


def test_subscription_login_with_team_tier_without_token_source(transport):
    model, client, _ = transport
    client.account = {
        "apiProvider": "firstParty", "email": EMAIL, "subscriptionType": "Claude Team"
    }
    assert asyncio.run(model.check_login())["email"] == EMAIL
    client.account["apiKeySource"] = "environment"
    with pytest.raises(PermissionError):
        asyncio.run(model.check_login())
    assert not client.sent
