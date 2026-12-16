from concurrent.futures import ThreadPoolExecutor

import pytest

from castle_harness.sail import Ledger
from scripts.review_requests import complete

REQUEST = {
    "request_id": "session_brief_0",
    "messages": [{"role": "user", "content": "Investigate this trace."}],
    "schema": {"type": "object"},
}


def test_reviewer_concurrency_reuses_one_settled_response(tmp_path):
    Ledger(tmp_path / "sail.sqlite", 20, 6500)
    calls = []

    def submit(body, key):
        calls.append(key)
        assert body["max_tokens"] == 4096
        assert "type" in body["messages"][0]["content"]
        return {
            "id": "model-reply",
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"brief":"B"}'}}
            ],
            "usage": {"prompt_tokens": 9, "completion_tokens": 5},
        }

    def invoke(_):
        return complete(tmp_path, tmp_path / "analysis", REQUEST, submit=submit)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(invoke, range(2))
    assert a == b and a["status"] == "completed"
    assert a["output"][0]["content"][0]["text"] == '{"brief":"B"}'
    assert a["usage"] == {"input_tokens": 9, "output_tokens": 5}
    assert len(calls) == 1
    with pytest.raises(ValueError, match="changed"):
        complete(
            tmp_path, tmp_path / "analysis", {**REQUEST, "schema": {}}, submit=submit
        )
    assert Ledger(tmp_path / "sail.sqlite", 20, 6500).summary()["calls"] == 1


def test_uncertain_review_cannot_be_billed_again(tmp_path):
    Ledger(tmp_path / "sail.sqlite", 20, 6500)

    def disconnected(body, key):
        raise OSError("disconnected")

    for _ in range(2):
        with pytest.raises(RuntimeError, match="uncertain"):
            complete(tmp_path, tmp_path / "analysis", REQUEST, submit=disconnected)
    assert Ledger(tmp_path / "sail.sqlite", 20, 6500).summary()["calls"] == 1


def test_missing_shared_ledger_fails_before_submission(tmp_path):
    with pytest.raises(FileNotFoundError):
        complete(
            tmp_path, tmp_path / "analysis", REQUEST, submit=lambda *_: pytest.fail()
        )
    assert not (tmp_path / "sail.sqlite").exists()


def test_verified_rate_refusal_can_retry_within_shared_budget(tmp_path):
    from urllib.error import HTTPError
    from io import BytesIO

    Ledger(tmp_path / "sail.sqlite", 20, 6500)

    def limited(body, key):
        raise HTTPError("local", 429, "limited", {}, BytesIO(b"{}"))

    with pytest.raises(RuntimeError, match="refused"):
        complete(tmp_path, tmp_path / "reviews", REQUEST, submit=limited)

    def ok(body, key):
        return {
            "id": "accepted",
            "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }

    assert (
        complete(tmp_path, tmp_path / "reviews", REQUEST, submit=ok)["id"] == "accepted"
    )
    ledger = Ledger(tmp_path / "sail.sqlite", 20, 6500)
    assert ledger.summary()["calls"] == 2
    assert ledger.db.execute(
        "SELECT count(*) FROM requests WHERE status='refused' AND cost=0"
    ).fetchone() == (1,)
