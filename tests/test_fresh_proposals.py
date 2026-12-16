import asyncio
import json

from scripts.fresh_proposals import revise_until_accepted


def test_move_summary_distinguishes_planner_success_from_task_success(tmp_path):
    from scripts.fresh_proposals import move_summary

    path = tmp_path / "episode.jsonl"
    turns = [
        (1, [{"name": "observe", "result": {}}]),
        (2, [{"name": "move_part", "result": {"ok": False, "reason": "no_support"}}]),
        (3, [{"name": "move_part", "result": {"ok": True}}]),
    ]
    path.write_text("".join(json.dumps({"turn": t, "tool_results": r}) + "\n" for t, r in turns))
    assert move_summary(path) == {
        "first_move_turn": 2, "attempted_moves": 2, "planner_ok": 1,
        "rejections": {"no_support": 1},
    }


def test_previous_children_include_scored_siblings_of_selected_base():
    from scripts.fresh_proposals import previous_children
    state = {"config": {"base": "original"}, "rounds": [
        {"number": 1, "complete": True, "proposals": [
            {"status": "scored", "revision": "child"},
            {"status": "unchanged", "revision": "original"},
            {"status": "abstained"}]},
        {"number": 2, "complete": False, "proposals": [{"status": "proposed", "revision": "later"}]}]}
    assert previous_children(state, 1) == []
    assert previous_children(state, 2) == ["child"]


def test_critique_reaches_author_before_any_acceptance(tmp_path):
    feedback = []

    async def draft(attempt, reason):
        feedback.append(reason)
        return {"n": attempt}

    async def judge(attempt, proposal):
        return {
            "verdict": "insufficiently_novel" if attempt == 0 else "material",
            "reason": "overlapping action",
        }

    actual = asyncio.run(revise_until_accepted(tmp_path, draft, judge))
    assert actual == {"n": 1} and "overlapping action" in feedback[1]
    assert (tmp_path / "attempt-0" / "review.json").exists()


def test_author_receives_frozen_stdout_contract_and_keeps_submitted_inputs(tmp_path):
    from castle_harness.evolution import save
    from scripts.fresh_proposals import author_input

    packet = tmp_path / "request.json"
    base = {"cases": ["U0011/0"]}
    observed = author_input(base, "JSON parse failed", packet)
    assert "last 4,000 bytes" in observed["actor_runtime"]
    assert "json.loads" in observed["actor_runtime"]
    assert observed["previous_review"] == "JSON parse failed"
    save(packet, {"payload": {"previous_review": "original critique"}})
    assert "actor_runtime" not in author_input(base, "original critique", packet)
    save(packet, {"payload": {"actor_runtime": "recorded contract"}})
    assert author_input(base, "critique", packet)["actor_runtime"] == "recorded contract"
