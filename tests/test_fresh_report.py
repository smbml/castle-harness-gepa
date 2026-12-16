from scripts.fresh_report import followup_table, paired_results


def test_partial_comparison_counts_only_the_same_graded_cells():
    base = {
        (0, "A"): {"passed": False},
        (1, "A"): {"passed": True},
        (0, "B"): {"passed": True},
        (1, "B"): {"passed": True},
    }
    child = {(0, "A"): {"passed": True}, (1, "A"): {"passed": False}}
    assert paired_results(base, child) == (1, 1, ["A/0"], ["A/1"])


def test_followup_lists_first_new_solve_before_original_reruns_finish():
    base = {(0, "A"): {"passed": False}, (1, "A"): {"passed": True}}
    evolved = {(0, "A"): {"passed": True}}
    original = {(1, "A"): {"passed": False}}
    report = followup_table(base, evolved, original)
    assert "A/0" in report
    assert "1 of 1" in report
    assert "Awaiting overlapping 8M grades" in report
    original[(0, "A")] = {"passed": False}
    report = followup_table(base, evolved, original)
    assert "Awaiting overlapping 8M grades" not in report
    assert report.count("A/0") == 2
