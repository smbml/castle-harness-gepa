"""Only distinct actor proposals should consume a full-suite evaluation."""

from dataclasses import replace

from castle_harness.candidates import Candidate, CandidateRepo
from castle_harness.frontier import TASKS, run_search


def actor(code):
    return Candidate(
        {"order.md": "Place the support first."},
        {"order": {"description": "Order parts", "parameters": {"type": "object"}, "code": code}},
        prompt="Read the views.",
        orchestration=code,
    )


def test_comment_only_child_never_reaches_the_evaluator(tmp_path):
    repo = CandidateRepo(tmp_path / "git")
    evaluated = []

    def score(sha):
        evaluated.append(sha)
        return dict.fromkeys(TASKS, float(sha != repo.base))

    def reflect(parent, number):
        if number == 1:
            return actor("def run(args):\n    # Guide the actor.\n    return None\n")
        return actor("def run(args): return None")

    state = run_search(tmp_path / "search", repo, score, reflect, rounds=2)
    first, second = [r["proposals"][0] for r in state["rounds"]]
    assert evaluated == [repo.base, first["revision"]]
    assert second["status"] == "unchanged"
    assert second["revision"] == first["revision"]
    assert len(repo.git("for-each-ref", "--format=%(refname)", "refs/castle/proposals").splitlines()) == 1


def test_either_merge_parent_can_supply_the_equivalent_actor(tmp_path):
    repo = CandidateRepo(tmp_path / "git")
    left = repo.commit(repo.base, Candidate({}, {}, prompt="Use the views."))
    right = repo.commit(repo.base, actor("def run(args): return 1"))
    comments = actor("# sort the inputs\ndef run(args): return (1)")
    assert repo.commit(left, comments, second_parent=right) == right
    spaces = replace(comments, skills={"order.md": "Place the support first. \r\n"})
    assert repo.commit(right, spaces) == right
    assert repo.commit(right, actor("def run(args): return 2")) != right
    assert repo.commit(right, replace(comments, prompt="Check for overlapping parts.")) != right
    assert repo.commit(right, replace(comments, skills={"order.md": "Check support."})) != right
