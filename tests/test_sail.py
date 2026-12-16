from urllib.error import URLError

import pytest

from castle_harness.sail import Ledger, SailBackend
from castle_harness.backends import EpisodeTokenLimit


def test_episode_token_cap_rejects_before_request_reservation(tmp_path):
    ledger = Ledger(tmp_path / "usage.sqlite", 1, 8)
    backend = SailBackend(
        ledger, transport=lambda *_: pytest.fail("over-budget submission")
    )
    backend.remaining_tokens = 1000
    with pytest.raises(EpisodeTokenLimit):
        backend.respond([{"role": "user", "content": "begin"}], [])
    assert ledger.summary()["calls"] == 0


def test_shared_ledger_settles_cached_tokens_and_preserves_uncertain_calls(tmp_path):
    ledger = Ledger(tmp_path / "usage.sqlite", 20, 3)
    calls = []

    def transport(body, request_id):
        calls.append((body, request_id))
        if len(calls) == 2:
            raise URLError("lost response")
        return {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "one",
                                "function": {"name": "observe", "arguments": "{}"},
                            }
                        ]
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 80},
            },
        }

    backend = SailBackend(ledger, transport=transport, final=False, reserve_calls=1)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    messages = [{"role": "user", "content": [image, image]}]
    turn, usage = backend.respond(messages, [])
    assert turn["tool_calls"] == [{"id": "one", "name": "observe", "arguments": {}}]
    assert usage == {"input_tokens": 100, "output_tokens": 10}
    assert len(calls[0][0]["messages"][0]["content"]) == 1
    assert "tools" not in calls[0][0]
    assert calls[0][0]["reasoning_effort"] == "none"
    assert ledger.summary()["settled_nusd"] == 5280
    with pytest.raises(RuntimeError, match="uncertain"):
        backend.respond(messages, [])
    reopened = Ledger(tmp_path / "usage.sqlite", 20, 3)
    assert reopened.summary()["uncertain_calls"] == 1
    with pytest.raises(RuntimeError, match="budget"):
        backend.respond(messages, [])
    assert len(calls) == 2
    with pytest.raises(ValueError, match="limits"):
        Ledger(tmp_path / "usage.sqlite", 21, 3)
