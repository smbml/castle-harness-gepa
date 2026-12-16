import random

import pytest

from castle_harness.candidates import Candidate, CandidateRepo
from castle_harness.frontier import frontier, merge_candidate, sampled_pairs, run_search
from castle_harness.tasks import DEFAULT_TASKS

TASKS = DEFAULT_TASKS.split(",")


def scores(wins):
    return {task: float(i in wins) for i, task in enumerate(TASKS)}


def test_specialists_and_sampling_without_quadratic_work():
    rows = {"base": scores({0}), "a": scores({0, 1, 2, 3, 4}), "b": scores({0, 8})}
    assert set(frontier(rows)) == {"a", "b"}
    names = list(map(str, range(100_000)))
    sample = sampled_pairs(names, 12, random.Random(77))
    assert len(set(sample)) == 12
    assert all(a != b for a, b in sample)
    assert sample == sampled_pairs(names, 12, random.Random(77))
    assert len(sampled_pairs(["a", "b", "c"], 12, random.Random(77))) == 3
    assert sampled_pairs(names, 0, random.Random(77)) == []


def test_two_parents_merge_added_modules_from_zero_scoring_ancestor(tmp_path):
    repo = CandidateRepo(tmp_path / "git")
    a = repo.commit(repo.base, Candidate({"a.md": "A"}, {}, prompt="prompt A"))
    b = repo.commit(repo.base, Candidate({"b.md": "B"}, {}))
    rows = {repo.base: scores(set()), a: scores({1}), b: scores({2})}
    assert merge_candidate(repo, repo.base, b, rows, 4) is None
    child, origin = merge_candidate(repo, a, b, rows, 4)
    sha = repo.commit(a, child, second_parent=b)
    assert set(repo.git("show", "-s", "--format=%P", sha).split()) == {a, b}
    assert repo.load(sha).skills == {"a.md": "A", "b.md": "B"}
    assert repo.load(sha).prompt == "prompt A"
    assert origin["ancestor"] == repo.base


def test_opening_round_and_exact_resume_after_interruption(tmp_path):
    repo = CandidateRepo(tmp_path / "git")
    calls, proposals = [], []

    def measure(sha):
        calls.append(sha)
        if len(calls) == 2:
            raise RuntimeError("preempted")
        return scores({0} if sha == repo.base else {1})

    def reflect(sha, number):
        proposals.append((sha, number))
        skills = dict(repo.load(sha).skills)
        skills[f"round-{number}.md"] = sha
        return Candidate(skills, {})

    with pytest.raises(RuntimeError, match="preempted"):
        run_search(tmp_path / "run", repo, measure, reflect, rounds=2, merge_limit=3)
    state = run_search(
        tmp_path / "run", repo, measure, reflect, rounds=2, merge_limit=3
    )
    assert len(state["rounds"][0]["proposals"]) == 1
    assert state["rounds"][0]["proposals"][0]["kind"] == "mutation"
    assert len(proposals) == len(set(proposals)) == 3
    for record in state["rounds"]:
        assert record["complete"]
        assert sum(p["kind"] == "merge" for p in record["proposals"]) <= 3
    before = len(calls)
    assert (
        run_search(tmp_path / "run", repo, measure, reflect, rounds=2, merge_limit=3)
        == state
    )
    assert len(calls) == before


@pytest.mark.parametrize("cap", [0, 3])
def test_round_cap_shared_between_phases_after_restart(tmp_path, cap):
    from castle_harness.evolution import save

    repo = CandidateRepo(tmp_path / "git")
    score_rows = {repo.base: scores(set())}
    siblings = []
    for i, name in enumerate("abcdef"):
        child = repo.commit(repo.base, Candidate({name + ".md": name}, {}))
        siblings.append(child)
        score_rows[child] = scores({i})
    study = tmp_path / "study"
    study.mkdir()
    config = dict(base=repo.base, rounds=1, merge_limit=cap, seed=0)
    save(study / "search.json", dict(config=config, scores=score_rows, rounds=[]))
    interrupted = False

    def evaluate(sha):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise RuntimeError("interrupted during merge evaluation")
        return scores({ord(name[0]) - ord("a") for name in repo.load(sha).skills})

    def unchanged(sha, number):
        return repo.load(sha)

    if cap:
        with pytest.raises(RuntimeError, match="interrupted during merge"):
            run_search(study, repo, evaluate, unchanged, rounds=1, merge_limit=cap)
    state = run_search(study, repo, evaluate, unchanged, rounds=1, merge_limit=cap)
    record = state["rounds"][0]
    merges = [p for p in record["proposals"] if p["kind"] == "merge"]
    assert len(merges) == cap
    assert len({tuple(p["parents"]) for p in merges}) == cap
    assert set(record["opening"]) == set(siblings)
    assert sum(p["kind"] == "mutation" for p in record["proposals"]) == len(siblings)
    assert sum(len(s["inspected"]) for s in record["samples"].values()) <= 8 * cap


def test_abstention_has_no_candidate_or_score(tmp_path):
    from castle_harness.frontier import Abstained
    repo=CandidateRepo(tmp_path/"actors")
    def abstain(revision,number):
        raise Abstained("No supported change")
    state=run_search(tmp_path/"trial",repo,lambda sha:scores(set()),abstain,rounds=1,
                     review_merge=lambda *args: pytest.fail("No eligible pair"))
    assert list(state["scores"])==[repo.base]
    assert state["rounds"][0]["proposals"][0]["status"]=="abstained"
