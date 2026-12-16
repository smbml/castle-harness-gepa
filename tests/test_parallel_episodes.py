import os
import threading
import time

import pytest

from scripts.parallel_episodes import bounded, RecordedBackend, recover, unscored
from castle_harness.sail import Ledger


def test_two_independent_workers_overlap():
    barrier = threading.Barrier(2, timeout=3)

    def work(item):
        barrier.wait()
        return (item, os.getpgrp())

    assert bounded([1, 2, 3, 4], 2, work) == [(n, os.getpgrp()) for n in range(1, 5)]


def test_failed_episode_leaves_independent_tasks_in_queue():
    started = []

    def episode(item):
        started.append(item)
        if item == 0:
            raise RuntimeError("unscored episode")
        if item == 1:
            time.sleep(0.25)

    with pytest.raises(RuntimeError, match="unscored episode"):
        bounded(range(4), 1, episode)
    assert started == [0, 1, 2, 3]


def test_skip_only_published_cells(tmp_path):
    def case(sha, order, task):
        return tmp_path / sha / str(order) / task

    done = case("abc", 0, "A")
    done.mkdir(parents=True)
    (done / "receipt.json").touch()
    assert unscored(case, "abc", {0: ["A", "B"], 1: ["B", "A"]}) == [
        (0, "B"),
        (1, "B"),
        (1, "A"),
    ]


def test_round_two_can_start_all_episodes_without_changing_round_one(tmp_path):
    import json
    from scripts.parallel_episodes import cohort_width

    rounds = [
        {"number": 1, "proposals": [{"revision": "first"}]},
        {"number": 2, "proposals": [{"revision": "second"}]},
    ]
    (tmp_path / "round-workers.json").write_text('{"2": 18}')
    assert cohort_width(tmp_path, "base", 6) == 6
    (tmp_path / "search.json").write_text(json.dumps({"rounds": rounds}))
    (tmp_path / "round-workers.json").unlink()
    assert cohort_width(tmp_path, "second", 6) == 6
    (tmp_path / "round-workers.json").write_text('{"2": 18}')
    assert cohort_width(tmp_path, "first", 6) == 6
    # No GPU measurement yet, so the existing two-worker probe still applies.
    assert cohort_width(tmp_path, "second", 6) == 2
    sample = {"total": 96000, "processes": {"1": {"study": True, "mib": 724}}}
    (tmp_path / "gpu-samples.jsonl").write_text(json.dumps(sample) + "\n")
    assert cohort_width(tmp_path, "second", 6) == 18
    (tmp_path / "round-workers.json").write_text('{"2": 19}')
    with pytest.raises(ValueError, match="round worker count"):
        cohort_width(tmp_path, "second", 6)


def test_recover_the_original_request_after_worker_loss(tmp_path):
    ledger = Ledger(tmp_path / "sail.sqlite", 20, 6500)
    calls = []

    def interrupted(body, key):
        calls.append((body, key))
        raise ConnectionError("disconnected")

    original = RecordedBackend(ledger, tmp_path, submit=interrupted)
    with pytest.raises(RuntimeError, match="uncertain"):
        original.respond([{"role": "user", "content": "test"}], [])

    def completed(body, key):
        assert (body, key) == calls[0]
        return {"usage": {"prompt_tokens": 10, "completion_tokens": 1}}

    recover(ledger, tmp_path, completed)
    assert ledger.summary() == dict(
        settled_nusd=1200, uncertain_calls=0, reserved_nusd=0, calls=1
    )
    recover(ledger, tmp_path, lambda *_: pytest.fail("duplicate replay"))


def test_worker_limit_uses_study_vram_only(tmp_path):
    from scripts.parallel_episodes import pool_width
    import json

    sample = dict(
        total=24000,
        processes={
            "7": dict(study=True, mib=3000),
            "22": dict(study=False, mib=22000),
        },
    )
    (tmp_path / "gpu-samples.jsonl").write_text(json.dumps(sample) + "\n")
    assert pool_width(tmp_path, 6) == 3


def test_one_orphaned_transport_retries_missing_cells_after_all_workers_exit(tmp_path):
    import subprocess
    from unittest.mock import patch
    from scripts.parallel_episodes import ParallelStudy

    class StudyDouble:
        directory = tmp_path

        def __init__(self):
            self.recovered = 0

        def cases(self, sha):
            return [(1, "A")]

        def command(self, *args):
            return ["episode-cohort"]

        def reconcile(self):
            self.recovered += 1

    study = StudyDouble()

    class LedgerDouble:
        def summary(self):
            return {"uncertain_calls": 1}

    study.ledger = LedgerDouble()
    with patch(
        "scripts.parallel_episodes.run_on_gpu",
        side_effect=[subprocess.CalledProcessError(1, ["cohort"]), None],
    ) as runner:
        ParallelStudy.dispatch(study, "abc", 2)
    assert runner.call_count == 2
    assert study.recovered == 2


def test_episode_subprocess_has_sequential_runner_watchdog(tmp_path):
    import subprocess
    from unittest.mock import patch
    from scripts.parallel_episodes import ParallelStudy
    from castle_harness.paper_study import PAPER_BUDGETS

    class Stub:
        directory = tmp_path

        def command(self, *_):
            return ["recorded-episode"]

    with patch(
        "scripts.parallel_episodes.subprocess.run",
        return_value=subprocess.CompletedProcess([], 0),
    ) as worker:
        ParallelStudy.episode(Stub(), "abc", (1, "A"))
    assert worker.call_args.kwargs["timeout"] == PAPER_BUDGETS.max_wall_s + 300


@pytest.mark.parametrize("failures", [1, 2, 3])
def test_confirmed_provider_failure_retries_only_the_current_turn(tmp_path, failures):
    import io
    from urllib.error import HTTPError

    ledger = Ledger(tmp_path / "sail.sqlite", 20, 6500)
    attempts = []

    def submit(body, key):
        attempts.append((body, key))
        if len(attempts) <= failures:
            raise HTTPError(
                "https://example.invalid", 500, "backend failed", {}, io.BytesIO(b"{}")
            )
        return {
            "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            "choices": [{"message": {"content": "ok"}}],
        }

    backend = RecordedBackend(ledger, tmp_path, submit=submit)
    backend.confirm_failure = lambda *_: {
        "response_id": f"proof-{len(attempts)}",
        "status": "failed",
        "total_tokens": 0,
    }
    messages = [{"role": "user", "content": "original"}]
    if failures == 3:
        from scripts.parallel_episodes import NoGeneration

        with pytest.raises(NoGeneration) as terminal:
            backend.respond(messages, [])
        assert attempts[-1][1] in str(terminal.value)
    else:
        response, _ = backend.respond(messages, [])
        assert response["content"] == "ok"
    count = min(failures + 1, 3)
    assert len(attempts) == count
    assert all(body == attempts[0][0] for body, _ in attempts)
    assert len({key for _, key in attempts}) == count
    assert ledger.summary() == dict(
        settled_nusd=1200 if failures < 3 else 0,
        uncertain_calls=0,
        reserved_nusd=0,
        calls=count,
    )
    assert all(
        (tmp_path / "reconciliation" / (key + ".json")).is_file()
        for _, key in attempts[:failures]
    )


def test_failed_activity_must_match_both_timestamps_and_all_zero_tokens():
    from scripts.sail_activity import match_failed_activity

    record = dict(
        model="m",
        sla="asap",
        status="failed",
        response_id="proof",
        created_at="1970-01-01T00:00:10.400Z",
        updated_at="1970-01-01T00:00:15.050Z",
        input_tokens=0,
        output_tokens=0,
        cached_input_tokens=0,
        total_tokens=0,
    )
    assert match_failed_activity([record], "m", 10.0, 15.1) == record
    assert match_failed_activity([record, record], "m", 10.0, 15.1) is None
    different_finish = dict(
        record, updated_at="1970-01-01T00:00:30Z", status="completed"
    )
    assert match_failed_activity([record, different_finish], "m", 10.0, 15.1) == record
    assert match_failed_activity([record], "m", 10.0, 25.0) is None
    assert (
        match_failed_activity([dict(record, input_tokens=1)], "m", 10.0, 15.1) is None
    )


def test_replay_refusal_leaves_the_original_call_reserved(tmp_path):
    import io
    from urllib.error import HTTPError

    ledger = Ledger(tmp_path / "sail.sqlite", 20, 6500)
    keys = []

    def submit(body, key):
        keys.append(key)
        raise HTTPError(
            "https://example.invalid",
            500 if len(keys) == 1 else 404,
            "provider error",
            {},
            io.BytesIO(b"{}"),
        )

    backend = RecordedBackend(ledger, tmp_path, submit=submit)
    backend.confirm_failure = lambda *_: None
    with pytest.raises(RuntimeError):
        backend.respond([{"role": "user", "content": "request"}], [])
    assert len(keys) == 2 and keys[0] == keys[1]
    import json

    failure = json.loads((tmp_path / "inflight" / (keys[0] + ".error")).read_text())
    assert failure["http_status"] == 500 and failure["observed_at"] > 0
    assert ledger.summary()["calls"] == 1
    assert ledger.summary()["uncertain_calls"] == 1


def test_worker_keeps_the_scene_while_failed_activity_becomes_visible(tmp_path):
    import io
    from unittest.mock import patch
    from urllib.error import HTTPError

    ledger = Ledger(tmp_path / "sail.sqlite", 20, 6500)
    keys = []
    proof = {"response_id": "delayed", "status": "failed", "total_tokens": 0}

    def submit(body, key):
        keys.append(key)
        if len(keys) <= 2:
            raise HTTPError(
                "https://example.invalid", 504, "timeout", {}, io.BytesIO(b"{}")
            )
        return {
            "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            "choices": [{"message": {"content": "done"}}],
        }

    backend = RecordedBackend(ledger, tmp_path, submit=submit)
    with (
        patch.object(backend, "confirm_failure", side_effect=[None, proof]),
        patch("scripts.parallel_episodes.time.sleep"),
    ):
        response, _ = backend.respond([{"role": "user", "content": "same turn"}], [])
    assert response["content"] == "done" and keys[0] == keys[1] and keys[2] != keys[1]
    assert ledger.summary()["calls"] == 2 and ledger.summary()["uncertain_calls"] == 0
