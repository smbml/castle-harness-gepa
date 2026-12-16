import hashlib
import json
from types import SimpleNamespace

from scripts.probe_context import observed_inputs, proposal_inputs


def example(attempt, passed):
    calls = [
        [("get_task", {"sizes": [2]})],
        [("observe", {"x": 0})],
        [("move_part", {"ok": False, "reason": "blocked"})],
        [("observe", {"x": 1})],
        [("submit", {"private_grader": True})],
    ]
    rows = [
        {
            "turn": i,
            "tool_results": [{"id": str(i), "name": n, "result": v} for n, v in data],
        }
        for i, data in enumerate(calls, 1)
    ]
    lines = [json.dumps(row) + "\n" for row in rows]
    refs = [
        (
            {"payload_hash": hashlib.sha256(line.encode()).hexdigest()},
            sum(map(len, lines[:i])),
        )
        for i, line in enumerate(lines, 1)
    ]
    text = "".join(lines)
    src = SimpleNamespace(
        attempt_id=attempt,
        source_hash=hashlib.sha256(text.encode()).hexdigest(),
        text=text,
        references=refs,
    )
    return (
        src,
        {"task": attempt, "order": 0, "status": "pass" if passed else "fail"},
    ), rows


def test_author_receives_same_pre_submission_inputs_as_probe_runner():
    examples = [
        example(name, passed)[0]
        for name, passed in (("a", False), ("b", False), ("c", True))
    ]

    def cite(attempt, turn):
        return {"attempt_id": attempt, "start_event": turn, "end_event": turn}

    h = {
        "support": [cite("a", 3), cite("a", 4), cite("b", 1)],
        "counterexamples": [cite("c", 5)],
    }
    a, b, c = proposal_inputs(examples, h)
    assert a["through_turn"] == 3 and a["observation_turn"] == 2 and a["task_turn"] == 1
    assert a["task_spec"] == {"sizes": [2]} and a["state"] == {"x": 0}
    assert a["last_results"][0]["result"]["reason"] == "blocked"
    assert (
        a["source_turn_hashes"]["2"] == examples[0][0].references[1][0]["payload_hash"]
    )
    assert b["through_turn"] == 2 and b["cited_end_turn"] == 1
    assert c["through_turn"] == 4 and c["cited_end_turn"] == 5
    assert "private_grader" not in json.dumps([a, b, c])
    assert [r["through_turn"] for r in observed_inputs(example("a", False)[1])] == [
        2,
        3,
        4,
    ]


def test_no_snapshot_when_observation_is_missing():
    assert (
        list(
            observed_inputs(
                [{"turn": 1, "tool_results": [{"name": "get_task", "result": {}}]}]
            )
        )
        == []
    )
