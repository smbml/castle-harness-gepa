from castle_harness.paper_report import summarize


def test_report_distinguishes_single_candidate_score_from_pool_coverage():
    tasks = ["a", "b", "c"]
    rows = {
        "base": {
            "0": {"a": True, "b": False, "c": False},
            "1": {"a": True, "b": False, "c": False},
        },
        "child": {
            "0": {"a": False, "b": True, "c": False},
            "1": {"a": False, "b": True, "c": False},
        },
        "partial": {"0": {"a": True}},
    }
    report = summarize(rows, tasks, [0, 1])
    assert report["best"] == "base"
    assert report["scores"] == {"base": 2, "child": 2, "partial": None}
    assert report["coverage"] == {"0": 2, "1": 2}
    assert report["recoveries"]["child"] == {"0": ["b"], "1": ["b"]}
    assert report["regressions"]["child"] == {"0": ["a"], "1": ["a"]}


def test_parallel_report_counts_only_superseded_attempts_and_study_workers(tmp_path):
    import json
    from castle_harness.paper_report import execution_evidence

    root = tmp_path / "episodes" / "abcdef" / "1"
    for name in (".U0011-early", ".U0007-live", "U0011"):
        (root / name).mkdir(parents=True)
    (root / "U0011" / "receipt.json").write_text("{}")
    sample = {
        "time": 300,
        "used": 50000,
        "processes": {
            "123": {"study": True, "mib": 800},
            "456": {"study": True, "mib": 700},
            "789": {"study": False, "mib": 48000},
        },
    }
    (tmp_path / "gpu-samples.jsonl").write_text(json.dumps(sample) + "\n")
    data = execution_evidence(tmp_path)
    assert data["superseded_attempts"] == [
        {"revision": "abcdef", "order": 1, "task": "U0011"}
    ]
    assert data["peak_study_processes"] == 2
    assert data["peak_study_vram_mib"] == 1500


def test_candidate_success_rate_waits_for_both_complete_orders():
    from castle_harness.paper_report import candidate_result

    assert candidate_result(6, 18, 18) == "6/18 passed (33.3%)"
    assert candidate_result(0, 18, 18) == "0/18 passed (0.0%)"
    assert (
        candidate_result(None, 2, 18)
        == "2 of 18 episodes verified. Success rate pending."
    )
