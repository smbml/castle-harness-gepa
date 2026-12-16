from castle_harness.candidates import Candidate, CandidateRepo
from castle_harness.evolution import evolve, TEST, TRAIN, VALIDATION


def test_two_real_gepa_proposals_preserve_the_accepted_incumbent(tmp_path):
    repo = CandidateRepo(tmp_path / "git")
    visits = []

    def episode(sha, task):
        visits.append(task)
        useful = "useful.md" in repo.load(sha).skills
        return {
            "passed": useful,
            "parts_correct": int(useful),
            "parts": 1,
            "target_id": task,
        }, "observe then measure"

    calls = []

    def reflect(parent, examples):
        calls.append(examples)
        return Candidate(
            {"useful.md": "Measure edges."}
            if len(calls) == 1
            else {"worse.md": "Guess."},
            {},
        )

    records = evolve(tmp_path / "study", repo, episode, reflect)
    assert len(calls) == 2 and len(records) == 2
    assert records[0]["accepted"] and not records[1]["accepted"]
    assert records[0]["selected"] == records[1]["selected"] != repo.base
    assert set(visits) == set(TRAIN + VALIDATION)
    assert set(visits).isdisjoint(TEST)
    assert [len(examples) for examples in calls] == [5, 5]
    assert [e["outcome"]["target_id"] for e in calls[1]] == TRAIN[5:]
    assert evolve(tmp_path / "study", repo, episode, reflect) == records
    assert len(calls) == 2
