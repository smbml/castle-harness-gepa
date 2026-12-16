from castle_harness.report import compare


def test_compare_counts_paired_changes_and_preserves_missing():
    rows = {
        "base": {"a": {"passed": False}, "b": {"passed": True}},
        "child": {"a": {"passed": True}, "b": {"passed": False}},
    }
    report = compare(["a", "b", "c"], ["base", "child", "child"], rows)
    assert report[0]["rate"] is None and report[0]["completed"] == 2
    assert report[1]["wins"] == ["a"] and report[1]["losses"] == ["b"]
    assert report[2]["shared_with"] == 1
    assert compare(["a"], ["base"], rows)[0]["rate"] == 0.0


def test_activity_counts_requested_moves_and_partial_credit_on_completed_targets(
    tmp_path,
):
    from castle_harness.report import activity, count_tools

    log = tmp_path / "episode.jsonl"
    log.write_text(
        '{"turn": 1, "tool_calls": [{"name": "measure"}, {"name": "move_part"}]}\n'
        '{"turn": 2, "tool_calls": [{"name": "move_part"}]}\n'
        '{"passed": false}\n'
    )
    calls = count_tools(log)
    assert calls == {"measure": 1, "move_part": 2}
    rows = {
        "a": {"parts": 8, "parts_correct": 1, "budget_exhausted": "total_tokens"},
        "b": {"parts": 5, "parts_correct": 2, "budget_exhausted": None},
        "training": {"parts": 7, "parts_correct": 7, "budget_exhausted": None},
    }
    activity_counts = activity(
        ["a", "b", "pending"], rows, {"a": {}, "b": calls, "training": calls}
    )
    assert activity_counts == {
        "completed": 2,
        "targets_with_moves": 1,
        "move_requests": 2,
        "parts_correct": 3,
        "parts": 13,
        "token_stops": 1,
    }


def test_report_counts_preempted_gpu_time_and_excludes_open_reservation(tmp_path):
    import json
    import sqlite3
    from castle_harness.candidates import CandidateRepo
    from castle_harness.report import collect

    base = CandidateRepo(tmp_path / "git").base
    (tmp_path / "manifest.json").write_text(
        json.dumps({"base": base, "test": ["unscored"]})
    )
    with sqlite3.connect(tmp_path / "gpu.sqlite") as db:
        db.execute("CREATE TABLE jobs(seconds, status)")
        db.executemany(
            "INSERT INTO jobs VALUES (?,?)",
            [
                (8.0, "exit-0"),
                (4.5, "interrupted"),
                (3600, "reserved"),
            ],
        )
    assert collect(tmp_path)["gpu_seconds_completed"] == 12.5


def test_attempted_assets_reports_reserved_names_without_exporting_generated_code():
    from castle_harness.report import attempted_assets

    text = '{"skills":{"placement.md":"private feedback"},"tools":{"move_part":{"code":"private source"},"measure":{}}}'
    assert attempted_assets("```json\n" + text + "\n```") == {
        "skills": ["placement.md"],
        "tools": ["measure", "move_part"],
        "reserved_names": ["move_part"],
    }
    assert attempted_assets("invalid JSON") is None


def test_probe_must_match_the_evaluated_commit_and_source_trace():
    import pytest
    from castle_harness.report import verify_probe

    p = {"commit": "child", "parent": "base", "target": "a", "trace_sha256": "abc"}
    proposal = {"proposed": "child", "parent": "base", "targets": ["a"]}
    verify_probe(p, [proposal], {"base": {"a": "abc"}})
    with pytest.raises(ValueError, match="identity"):
        verify_probe(p, [proposal], {"base": {"a": "other"}})
