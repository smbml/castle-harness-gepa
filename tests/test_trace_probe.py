import hashlib
import json

import pytest

from castle_harness.candidates import Candidate
from scripts.trace_probe import verify_probe


def actor(code):
    return Candidate(
        {},
        {
            "inspect_part": {
                "description": "Inspect an observed part",
                "parameters": {"type": "object"},
                "code": code,
            }
        },
    )


@pytest.fixture
def recorded_case(tmp_path):
    task = {
        "parts": [{"index": 0, "size_m": [1, 1, 1]}],
        "images": ["top", "front", "side"],
    }
    state = {"parts": [{"index": 0, "position": [0.2, 0.1, 0.5]}]}
    rows = [
        {"turn": t, "tool_results": [{"id": str(t), "name": name, "result": result}]}
        for t, (name, result) in enumerate([("get_task", task), ("observe", state)], 1)
    ]
    trace = "".join(json.dumps(row) + "\n" for row in rows).encode()
    digest = hashlib.sha256(trace).hexdigest()
    (tmp_path / "episode.jsonl").write_bytes(trace)
    (tmp_path / "receipt.json").write_text(
        json.dumps(
            {
                "identity": {"fixture": True},
                "trace_sha256": digest,
                "row": {},
            }
        )
    )
    (tmp_path / "images").mkdir()
    for view in ("top", "front", "side"):
        (tmp_path / "images" / f"target_{view}.png").write_bytes(b"fixture image")
    spec = {
        "trace_sha256": digest,
        "through_turn": 2,
        "component": "tool/inspect_part",
        "arguments": {"part": 0},
        "field": ["height"],
        "before": {"available": False},
        "after": {"available": True, "value": 0.5},
    }
    return tmp_path, spec


def test_runs_real_isolated_tool_and_checks_the_prediction(recorded_case):
    case, spec = recorded_case
    code = (
        "import json\ndef run(args):\n"
        "    part = json.load(open('state.json'))['parts'][args['part']]\n"
        "    return {'height': part['position'][2]}"
    )
    child = actor(code)
    result = verify_probe(case, {"fixture": True}, Candidate({}, {}), child, spec)
    assert result["after"] == {"available": True, "value": 0.5}
    assert result["observation_turn"] == 2
    changed_syntax = actor(code.replace("part['position'][2]", "part['position'][-1]"))
    assert child.admission_components() != changed_syntax.admission_components()
    with pytest.raises(ValueError, match="same observed output"):
        verify_probe(case, {"fixture": True}, child, changed_syntax, spec)
    with pytest.raises(ValueError, match="prediction"):
        verify_probe(
            case,
            {"fixture": True},
            Candidate({}, {}),
            child,
            dict(spec, after={"available": True, "value": 1}),
        )


def test_checks_receipt_source_and_permits_only_evolved_modules(recorded_case):
    case, spec = recorded_case
    empty = Candidate({}, {})
    with pytest.raises(ValueError, match="source"):
        verify_probe(
            case, {"fixture": True}, empty, empty, dict(spec, trace_sha256="0" * 64)
        )
    with pytest.raises(ValueError, match="component"):
        verify_probe(
            case, {"fixture": True}, empty, empty, dict(spec, component="submit")
        )
    with pytest.raises(ValueError, match="observation"):
        verify_probe(case, {"fixture": True}, empty, empty, dict(spec, through_turn=1))


def test_absent_hook_and_callable_returning_none_both_request_the_model(recorded_case):
    case, sample = recorded_case
    spec = dict(
        sample,
        component="orchestration",
        arguments={},
        field=[],
        before={"available": False},
        after={"available": True, "value": None},
    )
    with pytest.raises(ValueError, match="same observed output"):
        verify_probe(
            case,
            {"fixture": True},
            Candidate({}, {}),
            Candidate({}, {}, orchestration="def run(args): return None"),
            spec,
        )


def test_hook_and_tool_can_use_recorded_tool_results(recorded_case):
    case, sample = recorded_case
    empty = Candidate({}, {})
    hook = Candidate(
        {},
        {},
        orchestration=(
            "def run(args):\n    return {'instruction': args['last_results'][0]['name'] + str(args['turn'])}"
        ),
    )
    spec = dict(
        sample,
        component="orchestration",
        arguments={},
        field=["instruction"],
        after={"available": True, "value": "observe3"},
    )
    assert (
        verify_probe(case, {"fixture": True}, empty, hook, spec)["after"]
        == spec["after"]
    )
    code = "import json\ndef run(args): return {'height': json.load(open('model.json'))[0]['position'][2]}"
    files = {"model.json": {"turn": 2, "call_id": "2", "field": ["parts"]}}
    assert (
        verify_probe(
            case, {"fixture": True}, empty, actor(code), dict(sample, files=files)
        )["after"]
        == sample["after"]
    )
    with pytest.raises(ValueError, match="filename"):
        verify_probe(
            case,
            {"fixture": True},
            empty,
            actor(code),
            dict(sample, files={"../outside": files["model.json"]}),
        )
