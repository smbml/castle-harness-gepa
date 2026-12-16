import json

import pytest

from scripts.reviewed_round import run_proposals


def test_reviewed_round_retries_only_explicitly_rejected_proposals(tmp_path):
    events = []

    def review(attempt, smoke=False):
        events.append(("review", attempt, smoke))
        return {"complete": True} if smoke else {"status": "proposed"}

    def admit(attempt):
        events.append(("admit", attempt))
        if attempt == 0:
            directory = tmp_path / "proposal-0"
            directory.mkdir()
            (directory / "rejected.json").write_text(
                json.dumps({"error": "identical outputs"})
            )
            return False
        return True

    assert run_proposals(tmp_path, review, admit, 2) == 1
    assert events == [
        ("review", 0, True),
        ("review", 0, False),
        ("admit", 0),
        ("review", 1, False),
        ("admit", 1),
    ]


def test_reviewed_round_abstention_and_infrastructure_do_not_start_another_trial(
    tmp_path,
):
    def abstain(attempt, smoke=False):
        return {"complete": True} if smoke else {"status": "abstained"}

    assert run_proposals(tmp_path, abstain, lambda _: pytest.fail(), 2) is None

    def proposed(attempt, smoke=False):
        return {"complete": True} if smoke else {"status": "proposed"}

    with pytest.raises(RuntimeError, match="without a recorded rejection"):
        run_proposals(tmp_path, proposed, lambda _: False, 2)


def test_open_original_control_stops_before_creating_a_review_or_using_credits(
    tmp_path,
):
    from scripts.reviewed_round import run

    data = {
        "rounds": [
            {"complete": True, "proposals": [{"revision": "first"}]},
            {"complete": False, "proposals": [{"revision": "control"}]},
        ]
    }
    (tmp_path / "search.json").write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="repeat is still open"):
        run(tmp_path, tmp_path, tmp_path, tmp_path, 2)
    assert not (tmp_path / "reviewed-round-two").exists()
