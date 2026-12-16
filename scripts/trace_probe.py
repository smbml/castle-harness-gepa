"""Test a proposed actor module on a fixed, receipt-backed Castle input."""

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

from scripts.probe_context import observed_inputs

from castle_harness.candidates import Candidate, CandidateRepo, canonical
from castle_harness.evolution import read
from castle_harness.pilot import file_hash
from castle_harness.tools import ToolDispatcher


def selected(value, fields):
    for key in fields:
        if isinstance(value, dict) and isinstance(key, str) and key in value:
            value = value[key]
        elif isinstance(value, list) and type(key) is int and 0 <= key < len(value):
            value = value[key]
        else:
            return {"available": False}
    return {"available": True, "value": value}


def fixture_files(requested, turns):
    """Mount only explicitly named JSON values drawn from prior tool outputs."""
    result = {}
    for name, ref in requested.items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}\.json", name) or name in (
            "task.json",
            "state.json",
        ):
            raise ValueError("Invalid probe fixture filename")
        turn = ref["turn"]
        if type(turn) is not int or turn not in turns:
            raise ValueError("Fixture must reference a delivered turn")
        matches = [
            call
            for call in turns[turn]["tool_results"]
            if call["id"] == ref["call_id"] and call["name"] != "submit"
        ]
        if len(matches) != 1:
            raise ValueError("Expected one actor-visible tool result for fixture")
        value = selected(matches[0]["result"], ref["field"])
        if not value["available"]:
            raise ValueError("Fixture field is missing at its source")
        result[name] = value["value"]
    return result


def probe_output(actor, scene, previous, files, spec):
    component = spec["component"]
    is_hook = component == "orchestration"
    name = component.removeprefix("tool/")
    if is_hook and not actor.orchestration:
        return selected(None, spec["field"])
    if not is_hook and name not in actor.tools:
        return {"available": False}
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        scratch = root / "scratch"
        dispatcher = ToolDispatcher(
            scene, root / "memory", scratch, actor, paper_protocol=True
        )
        work = scratch / "work"
        work.mkdir()
        for filename, value in files.items():
            (work / filename).write_text(canonical(value))
        if is_hook:
            output = dispatcher.orchestration(
                previous["turn"] + 1, previous["tool_results"]
            )
        else:
            output = dispatcher.dispatch(name, spec["arguments"])
            if (
                isinstance(output, dict)
                and {"returncode", "stdout", "stderr"} <= output.keys()
            ):
                if output["returncode"] != 0:
                    raise ValueError(
                        "Actor tool failed during probe: " + output["stderr"][-500:]
                    )
        return selected(output, spec["field"])


def verify_probe(case, identity, parent, candidate, spec):
    receipt = read(case / "receipt.json")
    trace = (case / "episode.jsonl").read_bytes()
    digest = hashlib.sha256(trace).hexdigest()
    if (
        receipt["identity"] != identity
        or digest != receipt["trace_sha256"]
        or digest != spec["trace_sha256"]
    ):
        raise ValueError("Probe source does not match the selected trace")
    component = spec["component"]
    if component != "orchestration" and not re.fullmatch(
        r"tool/[a-z][a-z0-9_]{0,48}", component
    ):
        raise ValueError("Probe component must be an evolved tool or orchestration")
    if not isinstance(spec["field"], list) or not isinstance(spec["arguments"], dict):
        raise ValueError("Expected a JSON field path and tool arguments")
    if component == "orchestration" and spec["arguments"]:
        raise ValueError("Orchestration uses the previous recorded tool results")
    turns = {}
    for raw in trace.splitlines():
        row = json.loads(raw)
        turns[row["turn"]] = row
        if row["turn"] == spec["through_turn"]:
            break
    through = spec["through_turn"]
    if type(through) is not int or through not in turns:
        raise ValueError("Requested turn is outside the trace")
    snapshot = next(
        (
            item
            for item in observed_inputs(turns.values())
            if item["through_turn"] == through
        ),
        None,
    )
    if snapshot is None:
        raise ValueError(
            "Choose a turn with a recorded task and observation before submission"
        )
    task, state = snapshot["task_spec"], snapshot["state"]
    images = {
        view: case / "images" / f"target_{view}.png"
        for view in ("top", "front", "side")
    }
    scene = SimpleNamespace(
        task_spec=lambda: task, observe=lambda: state, target_image_paths=images
    )
    files = fixture_files(spec.get("files", {}), turns)
    before, after = [
        probe_output(actor, scene, turns[through], files, spec)
        for actor in (parent, candidate)
    ]
    if canonical(before) == canonical(after):
        raise ValueError(
            "Parent and proposal have the same observed output on this probe"
        )
    if canonical([before, after]) != canonical([spec["before"], spec["after"]]):
        raise ValueError("Recorded outputs differ from the declared prediction")
    return dict(
        identity=identity,
        trace_sha256=digest,
        observation_turn=snapshot["observation_turn"],
        probe_sha256=hashlib.sha256(canonical(spec).encode()).hexdigest(),
        target_image_sha256={view: file_hash(path) for view, path in images.items()},
        parent_actor_sha256=hashlib.sha256(
            canonical(parent.components()).encode()
        ).hexdigest(),
        proposed_actor_sha256=hashlib.sha256(
            canonical(candidate.components()).encode()
        ).hexdigest(),
        before=before,
        after=after,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--parent", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--candidate", type=Path)
    source.add_argument("--child")
    parser.add_argument("--probe", type=Path, required=True)
    args = parser.parse_args()
    manifest = read(args.run / "manifest.json")
    spec = read(args.probe)
    task, order = spec["task"], spec["order"]
    if (
        type(order) is not int
        or order not in manifest["order_seeds"]
        or task not in manifest["targets"]
    ):
        raise ValueError("Unknown study task or order")
    if not (args.run / "git" / ".git").is_dir():
        raise ValueError("Missing study candidate repository")
    repo = CandidateRepo(args.run / "git")
    sha = repo.git(
        "rev-parse", "--verify", "--end-of-options", args.parent + "^{commit}"
    )
    child = (
        Candidate(**read(args.candidate))
        if args.candidate
        else repo.load(
            repo.git(
                "rev-parse", "--verify", "--end-of-options", args.child + "^{commit}"
            )
        )
    )
    identity = dict(
        revision=sha,
        order=order,
        target=task,
        trial=manifest["trial"],
        config=file_hash(args.run / "manifest.json"),
    )
    case = args.run / "episodes" / sha / str(order) / task
    print(
        json.dumps(verify_probe(case, identity, repo.load(sha), child, spec), indent=2)
    )


if __name__ == "__main__":
    main()
