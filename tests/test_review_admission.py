import pytest

from castle_harness.candidates import Candidate
from scripts.review_admission import apply_edits, check_instruction


def test_only_changed_actor_instruction_can_satisfy_the_contract():
    parent = Candidate(skills={}, tools={}, prompt="Observe after a move.")
    text = "When a move fails, inspect its returned reason before retrying."
    child = apply_edits(
        parent, [{"path": ["prompt"], "value": parent.prompt + " " + text}]
    )
    probe = {
        "component": "instruction",
        "path": ["prompt"],
        "text": text,
        "trigger": "A move fails",
        "action": "Inspect its returned reason.",
    }
    assert check_instruction(parent, child, probe)["introduced"] == text
    with pytest.raises(ValueError):
        check_instruction(parent, child, {**probe, "text": parent.prompt})
    assert parent.prompt == "Observe after a move."


def test_instruction_cannot_mask_untested_python_or_protected_edits():
    parent = Candidate(skills={}, tools={})
    child = apply_edits(
        parent,
        [
            {"path": ["prompt"], "value": "Call a new hook."},
            {"path": ["orchestration"], "value": "def run(args): return []"},
        ],
    )
    with pytest.raises(ValueError, match="executable"):
        check_instruction(
            parent,
            child,
            {
                "component": "instruction",
                "path": ["prompt"],
                "text": child.prompt,
                "trigger": "T",
                "action": "A",
            },
        )
    for path in (["verifier"], ["tools", "a", "hidden"], ["prompt", "n"]):
        with pytest.raises(ValueError):
            apply_edits(parent, [{"path": path, "value": "x"}])
