import hashlib
import random
import sqlite3

import pytest

from castle_harness.paper_study import (
    ORDERS,
    PAPER_BUDGETS,
    TASKS,
    carry_accounting,
    read_case,
)
from castle_harness.sail import Ledger
from castle_harness.evolution import save


def test_exact_paper_limits_and_orders():
    assert (
        PAPER_BUDGETS.max_turns,
        PAPER_BUDGETS.max_total_tokens,
        PAPER_BUDGETS.max_sim_steps,
        PAPER_BUDGETS.max_wall_s,
    ) == (300, 4_000_000, 2_000_000, 10800)
    assert list(ORDERS) == [0, 1]
    for seed, order in ORDERS.items():
        expected = list(TASKS)
        random.Random(seed).shuffle(expected)
        assert order == expected


def test_prior_allowance_carries_once_on_resume(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "nine"
    old.mkdir()
    new.mkdir()
    prior = Ledger(old / "sail.sqlite", 20, 6500)
    rid = prior.reserve(True, 0, 0)
    prior.finish(rid, "settled", 1000, {})
    with sqlite3.connect(old / "gpu.sqlite") as db:
        db.execute(
            "create table jobs(id integer primary key,label,started,seconds,status)"
        )
        db.execute("insert into jobs values (1,'prior',0,13.0,'exit-0')")
    carry_accounting(old, new)
    current = Ledger(new / "sail.sqlite", 20, 6500)
    current.finish(current.reserve(True, 0, 0), "settled", 33, {})
    carry_accounting(old, new)
    assert current.summary()["settled_nusd"] == 1033
    assert prior.summary()["settled_nusd"] == 1000
    with sqlite3.connect(new / "gpu.sqlite") as db:
        assert db.execute("select sum(seconds) from jobs").fetchone()[0] == 13


def test_incomplete_or_corrupt_episode_cannot_be_scored(tmp_path):
    identity = dict(target=TASKS[0], order=0, trial=0, revision="x", config="c")
    (tmp_path / "episode.jsonl").write_text('{"turn":1,"tool_calls":[]}\n')
    digest = hashlib.sha256((tmp_path / "episode.jsonl").read_bytes()).hexdigest()
    receipt = dict(identity=identity, trace_sha256=digest, row={"passed": False})
    save(tmp_path / "receipt.json", receipt)
    assert read_case(tmp_path, identity)["passed"] is False
    with pytest.raises(ValueError):
        read_case(tmp_path, dict(identity, order=1))
    (tmp_path / "episode.jsonl").write_text("")
    with pytest.raises(ValueError):
        read_case(tmp_path, identity)
