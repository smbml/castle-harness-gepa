import pytest

from castle_harness.paper_report import continuation_proposals


def state(second, revision, status="proposed"):
    first = {"number": 1, "complete": True, "proposals": [{"revision": "one"}]}
    return dict(
        config={"base": "base", "rounds": 2},
        scores={"base": {"task": 0}, "one": {"task": 1}},
        rounds=[
            first,
            {
                "number": 2,
                "proposals": [
                    {
                        "kind": "mutation",
                        "revision": revision,
                        "parents": ["one"],
                        "status": status,
                    }
                ],
            },
        ]
        if second
        else [first],
    )


def test_replacement_report_preserves_both_histories_and_requires_new_revision():
    original = state(True, "repeat")
    assert continuation_proposals(original, state(False, "unused")) == []
    assert continuation_proposals(original, state(True, "tested")) == [
        ("one", "tested")
    ]
    assert original["rounds"][1]["proposals"][0]["revision"] == "repeat"
    with pytest.raises(ValueError, match="original round two"):
        continuation_proposals(original, state(True, "repeat"))


def test_corrected_report_rejects_changed_baseline():
    corrected = state(True, "tested")
    corrected["scores"]["base"]["task"] = 1
    with pytest.raises(ValueError, match="first round"):
        continuation_proposals(state(True, "repeat"), corrected)
