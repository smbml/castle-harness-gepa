import pytest

from scripts.review_continuation import validated_seed
from castle_harness.frontier import TASKS


def test_only_verified_round_one_is_imported_from_registered_study():
    scores = {
        rev: dict.fromkeys(TASKS, value)
        for rev, value in (("A", 1), ("B", 0), ("control", 1))
    }
    completed = dict(
        number=1,
        complete=True,
        opening=["A"],
        proposals=[dict(kind="mutation", parents=["A"], status="scored", revision="B")],
    )
    old = dict(
        config=dict(base="A", rounds=2, seed=0, merge_limit=3),
        rounds=[completed, {"number": 2}],
        scores=scores,
    )
    observed = []

    def measure(rev):
        observed.append(rev)
        return scores[rev]

    seed = validated_seed(old, measure)
    assert set(seed["scores"]) == {"A", "B"} and observed == ["A", "B"]
    assert seed["rounds"] == [completed] and len(old["rounds"]) == 2
    with pytest.raises(ValueError, match="physical"):
        validated_seed(old, lambda _: dict.fromkeys(TASKS, 0.5))
