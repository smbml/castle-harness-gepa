from concurrent.futures import ThreadPoolExecutor

import pytest

from castle_harness.sail import RESERVATION
from scripts.fresh_rollouts import EpisodeLedger


def test_malformed_call_corrected_in_same_episode(tmp_path, monkeypatch):
    import json
    from castle_harness import agent
    from castle_harness.agent import Budgets
    from scripts.fresh_rollouts import PhysicalBackend, PhysicalToolDispatcher
    from test_harness import FakeEnv

    ledger = EpisodeLedger(tmp_path / "sail.sqlite", "episode")
    bodies = []

    def submit(body, key):
        bodies.append(body)
        calls = [("broken", "submit", '{"bad":'), ("good", "observe", "{}")]
        if len(bodies) > 1:
            calls = [("corrected", "submit", "{}")]
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "tool_calls": [
                            {"id": i, "function": {"name": name, "arguments": args}}
                            for i, name, args in calls
                        ]
                    },
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }

    monkeypatch.setattr(agent, "ToolDispatcher", PhysicalToolDispatcher)
    backend = PhysicalBackend(ledger, tmp_path, submit=submit)
    result = agent.run_episode(
        FakeEnv(),
        backend,
        tmp_path / "memory",
        Budgets(),
        tmp_path / "trace",
        paper_protocol=True,
    )
    assert (
        len(bodies) == 2
        and result["input_tokens"] == 40
        and result["output_tokens"] == 10
    )
    errors = [m for m in bodies[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in errors] == ["broken", "good"]
    assert "line 1 column 8" in json.loads(errors[0]["content"])["error"]
    assert "sim_steps" in json.loads(errors[1]["content"])
    assert ledger.summary()["uncertain_calls"] == 0 and result["n_tool_calls"] == 3


def test_held_request_survives_restart_and_is_charged_against_budget(tmp_path):
    path = tmp_path / "shared.sqlite"
    a = EpisodeLedger(path, "a", limit=RESERVATION)
    a.reserve(True, 0, 0)
    from scripts.fresh_rollouts import record_episode_cost

    record_episode_cost(a, tmp_path)
    from castle_harness.evolution import read

    bill = read(tmp_path / "sail-cost.json")
    assert bill["reserved_nusd"] == RESERVATION and bill["cost_nusd"] == 0
    resumed = EpisodeLedger(path, "a", limit=RESERVATION)
    with pytest.raises(RuntimeError, match="episode dollar ceiling"):
        resumed.reserve(True, 0, 0)
    EpisodeLedger(path, "b", limit=RESERVATION).reserve(True, 0, 0)


def test_restarts_and_simultaneous_workers_share_the_episode_cap(tmp_path):
    path = tmp_path / "shared.sqlite"

    def request(label):
        ledger = EpisodeLedger(path, label, limit=RESERVATION)
        try:
            return ledger.reserve(True, 0, 0)
        except RuntimeError as error:
            assert "episode dollar ceiling" in str(error)
            return None

    EpisodeLedger(path, "a", limit=RESERVATION)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(request, ["a", "a"]))
    assert results.count(None) == 1
    other = request("b")
    assert other
    ledger = EpisodeLedger(path, "a", limit=RESERVATION)
    assert ledger.summary()["calls"] == 2
    assert ledger.db.execute("SELECT count(*) FROM episode_requests").fetchone()[0] == 2
    ledger.finish(next(r for r in results if r), "settled", 1, {})
    assert request("a") is None


def test_registered_dollar_ceiling_survives_removal_of_historical_count_cap(tmp_path):
    ledger = EpisodeLedger(tmp_path / "shared.sqlite", "test", limit=None)
    with ledger.db:
        ledger.db.executemany(
            "INSERT INTO requests VALUES (?, 'settled', 0, '{}', 'dev')",
            [(str(i),) for i in range(6500)],
        )
    key = ledger.reserve(True, 0, 0)
    ledger.finish(key, "settled", 20_000_000_000 - RESERVATION + 1, {})
    with pytest.raises(RuntimeError, match="cumulative dollar ceiling"):
        ledger.reserve(True, 0, 0)


def test_only_transient_worker_failures_are_retried(tmp_path):
    from scripts.fresh_rollouts import retryable_logs

    path = tmp_path / "logs" / "revision" / "0"
    path.mkdir(parents=True)
    (path / "U0002-1.log").write_text("SAIL refused request (HTTP 429)")
    assert retryable_logs(tmp_path, "revision", [(0, "U0002")])
    (path / "U0002-2.log").write_text("SAIL cumulative dollar ceiling")
    assert not retryable_logs(tmp_path, "revision", [(0, "U0002")])


def test_service_timeout_retries_the_same_observation_and_holds_unknown_cost(
    tmp_path, monkeypatch
):
    from scripts.fresh_rollouts import PhysicalBackend

    ledger = EpisodeLedger(tmp_path / "sail.sqlite", "episode")
    calls = []

    def submit(body, key):
        calls.append((body, key))
        if len(calls) == 1:
            raise TimeoutError("lost provider reply")
        return {
            "choices": [{"message": {"content": "answer"}}],
            "usage": {"prompt_tokens": 24, "completion_tokens": 2},
        }

    monkeypatch.setattr("scripts.fresh_rollouts.time.sleep", lambda _: None)
    backend = PhysicalBackend(ledger, tmp_path, submit=submit)
    turn, usage = backend.respond([{"role": "user", "content": "unchanged scene"}], [])
    assert turn["content"] == "answer" and usage["output_tokens"] == 2
    assert len(calls) == 2 and calls[0][0] == calls[1][0] and calls[0][1] != calls[1][1]
    assert ledger.summary()["reserved_nusd"] == RESERVATION
