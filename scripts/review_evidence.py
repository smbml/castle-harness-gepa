"""Load complete, receipt-bound reviewer sources and the matching Git history."""

import hashlib
import json
import subprocess


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def case_source(study, identity, note):
    from crafter_meta_harness.episode import Source

    directory = (
        study
        / "episodes"
        / identity["revision"]
        / str(identity["order"])
        / identity["target"]
    )
    raw = (directory / "episode.jsonl").read_bytes()
    receipt = (directory / "receipt.json").read_bytes()
    stored = json.loads(receipt)
    digest = sha(raw)
    if (
        stored["identity"] != identity
        or sha(receipt) != note["receipt_sha256"]
        or digest != stored["trace_sha256"]
        or digest != note["trace_sha256"]
    ):
        raise ValueError(f"Receipt identity or source hash mismatch at {directory}")
    attempt_id = "castle_" + digest
    references = []
    end = 0
    for turn, line in enumerate(raw.splitlines(keepends=True), 1):
        if not line.endswith(b"\n") or json.loads(line)["turn"] != turn:
            raise ValueError(f"Invalid event order at {directory}, turn {turn}")
        end += len(line.decode())
        ref = dict(
            attempt_id=attempt_id,
            start_event=turn,
            end_event=turn,
            payload_hash=sha(line),
        )
        references.append((ref, end))
    source = Source(
        attempt_id, raw.decode(), digest, digest, (attempt_id,), tuple(references)
    )
    row = stored["row"]
    outcome = dict(
        task_id=f"{identity['target']}/order-{identity['order']}",
        attempt_id=attempt_id,
        task=identity["target"],
        order=identity["order"],
        trace_sha256=digest,
        status="pass" if row["passed"] else "fail",
        reason=row["budget_exhausted"] or row.get("failure_category"),
        decisions=len(references),
        env_steps=row["sim_steps"],
        parts_correct=row["parts_correct"],
        parts=row["parts"],
        input_tokens=row.get("input_tokens"),
        output_tokens=row.get("output_tokens"),
    )
    return source, outcome


def cited_events(sources, citations):
    """Recover exact UTF-8 JSONL records for validated, inclusive event ranges."""
    result = {}
    for ref in citations:
        attempt, first, last = ref["attempt_id"], ref["start_event"], ref["end_event"]
        source = sources.get(attempt)
        if (
            source is None
            or type(first) is not int
            or type(last) is not int
            or not 1 <= first <= last <= len(source.references)
        ):
            raise ValueError("Citation outside supplied evidence")
        for turn in range(first, last + 1):
            original, end = source.references[turn - 1]
            start = source.references[turn - 2][1] if turn > 1 else 0
            line = source.text[start:end]
            if sha(line.encode()) != original["payload_hash"]:
                raise ValueError("Cited payload hash mismatch")
            result[attempt, turn] = dict(
                attempt_id=attempt,
                turn=turn,
                sha256=original["payload_hash"],
                event=json.loads(line),
            )
    return list(result.values())


def git(directory, *args):
    return subprocess.check_output(["git", "-C", directory, *args], text=True)


def load_cohort(study, parent):
    manifest_raw = (study / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    config = sha(manifest_raw)
    repo = study / "git"
    parent = git(
        repo, "rev-parse", "--verify", "--end-of-options", parent + "^{commit}"
    ).strip()
    notes_ref = "castle-study-" + config[:16]
    base = manifest["base"]
    notes = [
        json.loads(git(repo, "notes", "--ref=" + notes_ref, "show", rev))
        for rev in (base, parent)
    ]
    records = []
    expected = {
        (order, task)
        for order in manifest["order_seeds"]
        for task in manifest["orders"][str(order)]
    }
    for rev, note in zip((base, parent), notes, strict=True):
        keys = [(case["order"], case["task"]) for case in note["cases"]]
        if (
            note["actor_revision"] != rev
            or note["manifest_sha256"] != config
            or set(keys) != expected
            or len(keys) != len(expected)
        ):
            raise ValueError(
                "Study note does not match the registered evaluation matrix"
            )
        cases = {}
        for (order, task), case in zip(keys, note["cases"], strict=True):
            identity = dict(
                revision=rev,
                order=order,
                target=task,
                trial=manifest["trial"],
                config=config,
            )
            cases[order, task] = case_source(study, identity, case)
        records.append(cases)
    history = dict(
        base=base,
        parent=parent,
        notes=notes,
        diff=git(repo, "diff", "--no-ext-diff", base, parent, "--", "evolved/"),
        case_comparisons=[
            dict(base=records[0][key][1], parent=records[1][key][1])
            for key in sorted(expected)
        ],
    )
    return [records[1][key] for key in sorted(expected)], history
