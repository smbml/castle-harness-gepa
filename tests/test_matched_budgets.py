import pytest

from castle_harness import sail
from scripts.fresh_rollouts import EpisodeLedger, PhysicalBackend, configure_reply_limit
from scripts.matched_budgets import select_actor


def test_requested_reply_limit_is_admitted_billed_and_validated(tmp_path, monkeypatch):
    monkeypatch.setattr(sail, "MAX_OUTPUT", 4096)
    configure_reply_limit({"decoding": {"max_output_tokens": 8192}})
    ledger = EpisodeLedger(tmp_path / "sail.sqlite", "budget-smoke", max_output=8192)

    def submit(body, key):
        assert body["max_tokens"] == 8192
        assert (
            ledger.summary()["reserved_nusd"]
            == 1048576 * sail.INPUT + 8192 * sail.OUTPUT
        )
        return {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5000},
        }

    backend = PhysicalBackend(ledger, tmp_path, submit=submit)
    _, counts = backend.respond([{"role": "user", "content": "test"}], [])
    assert counts["output_tokens"] == 5000
    assert ledger.summary()["settled_nusd"] == 20 * sail.INPUT + 5000 * sail.OUTPUT


def test_final_round_selection_uses_scored_children_and_stable_ties():
    state = {
        "config": {"base": "base", "rounds": 2},
        "scores": {"base": {"x": 1}, "a": {"x": 0.5}, "b": {"x": 0.5}},
        "rounds": [
            {
                "number": 1,
                "complete": True,
                "proposals": [{"revision": "b", "status": "scored"}],
            },
            {"number": 2, "complete": False, "best": "base", "proposals": []},
        ],
    }
    with pytest.raises(ValueError, match="complete"):
        select_actor(state)
    state["rounds"][1]["complete"] = True
    assert select_actor(state) == ("b", 1)
    state["rounds"][1]["proposals"] = [
        {"revision": v, "status": "scored"} for v in ("b", "a", "base")
    ]
    assert select_actor(state) == ("a", 2)
