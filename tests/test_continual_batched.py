"""Unit tests for continual prompt reflection, lessons/PNG hooks, and batched continual arms."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from castle_harness.agent import Budgets, run_episode
from castle_harness.candidates import Candidate
from castle_harness.continual import (
    LESSONS_HEADER,
    episode_digest,
    outcome_summary,
    reflect,
    system_prompt_with_lessons,
)
from castle_harness.continual_batched import DEFAULT_ARM_SPECS, load_arm_candidate
from castle_harness.tools import ToolDispatcher


class _DummyEnv:
    target_mode = "image"

    def __init__(self, img_dir: Path):
        self.sim_steps = 0
        self.target_image_paths = {}
        img_dir.mkdir(parents=True, exist_ok=True)
        for view in ("top", "front", "side"):
            p = img_dir / f"target_{view}.png"
            Image.new("RGB", (16, 16), color=(100, 150, 200)).save(p)
            self.target_image_paths[view] = str(p)

    def task_spec(self):
        return {"parts": [{"index": 0, "size_m": [0.05, 0.05, 0.05]}], "images": ["top", "front", "side"]}

    def observe(self):
        return {"parts": [{"index": 0, "position": [0.3, 0.0, 0.025], "upright": True}]}

    def check(self):
        return {"passed": True, "parts_correct": 1, "per_part_errors": [], "failing_checks": []}

    def reset(self):
        return self.observe()


class _RecordingBackend:
    supports_images = True

    def __init__(self):
        self.seen_system = ""

    def respond(self, messages, tools):
        self.seen_system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        return (
            {"content": "done", "tool_calls": [{"id": "c1", "name": "submit", "arguments": {}}]},
            {"input_tokens": 10, "output_tokens": 5},
        )


class _DummyReflectBackend:
    def __init__(self):
        self.last_messages = None

    def respond(self, messages, tools):
        self.last_messages = messages
        assert tools == []
        return (
            {"content": "# Lessons\n- Always verify support height.", "tool_calls": []},
            {"input_tokens": 120, "output_tokens": 25},
        )


def test_lessons_injection_works_with_and_without_candidate_prompt(tmp_path: Path):
    env = _DummyEnv(tmp_path / "imgs")
    mem = tmp_path / "mem"
    mem.mkdir()
    prompt_file = tmp_path / "base.txt"
    prompt_file.write_text("BASE PROMPT")

    # 1) Plain base prompt + lessons
    b1 = _RecordingBackend()
    run_episode(
        env, b1, mem, Budgets(), tmp_path / "ep1.jsonl",
        system_prompt_path=prompt_file,
        lessons="- Always check top view.",
    )
    assert "BASE PROMPT" in b1.seen_system
    assert LESSONS_HEADER.strip() in b1.seen_system
    assert "- Always check top view." in b1.seen_system

    # 2) GEPA candidate with its OWN candidate.prompt + skills + lessons
    cand = Candidate(
        tools={},
        prompt="EVOLVED PROMPT",
        skills={"build_loop.md": "Follow castle_next."},
    )
    b2 = _RecordingBackend()
    run_episode(
        env, b2, mem, Budgets(), tmp_path / "ep2.jsonl",
        system_prompt_path=prompt_file,
        candidate=cand,
        lessons="- On planning_cpu_budget, observe() before retrying.",
    )
    assert "EVOLVED PROMPT" in b2.seen_system
    assert "Follow castle_next." in b2.seen_system
    assert LESSONS_HEADER.strip() in b2.seen_system
    assert "planning_cpu_budget" in b2.seen_system


def test_run_python_drawings_isolation(tmp_path: Path):
    env = _DummyEnv(tmp_path / "imgs")
    mem = tmp_path / "mem"
    scratch_vlm = tmp_path / "scratch_vlm"
    scratch_png = tmp_path / "scratch_png"

    d_vlm = ToolDispatcher(env, mem, scratch_vlm, paper_protocol=True, run_python_drawings=False)
    out_vlm = d_vlm.dispatch(
        "run_python",
        {"code": "import os; print(sorted(f for f in os.listdir('/episode') if f.endswith('.png')))"},
    )
    assert out_vlm["returncode"] == 0
    assert out_vlm["stdout"].strip() == "[]"

    d_png = ToolDispatcher(env, mem, scratch_png, paper_protocol=False, run_python_drawings=True)
    out_png = d_png.dispatch(
        "run_python",
        {"code": "import os; print(sorted(f for f in os.listdir('/episode') if f.endswith('.png')))"},
    )
    assert out_png["returncode"] == 0
    assert out_png["stdout"].strip() == "['target_front.png', 'target_side.png', 'target_top.png']"


def test_continual_digest_and_reflect(tmp_path: Path):
    ep = tmp_path / "ep.jsonl"
    rec = {
        "turn": 1,
        "tool_calls": [{"id": "t1", "name": "move_part", "arguments": {"part": 0, "x": 0.4, "y": 0.0, "z": 0.025}}],
        "tool_results": [{"id": "t1", "name": "move_part", "result": {"ok": True}}],
    }
    ep.write_text(json.dumps(rec) + "\n")
    digest = episode_digest(ep)
    assert "t1 move_part" in digest

    row = {
        "passed": False,
        "parts": 7,
        "parts_correct": 5,
        "failure_category": "wrong_pose",
        "budget_exhausted": None,
        "failing_checks": ["pose_valid"],
        "n_tool_calls": 10,
        "input_tokens": 1000,
        "output_tokens": 200,
        "per_part_errors": [{"part": 6, "pos_err_m": 0.01}],
    }
    assert "wrong_pose" in outcome_summary(row)

    rb = _DummyReflectBackend()
    new_lessons, usage = reflect(rb, "", row, ep, system_extra="Extra PNG note.")
    assert "Always verify support height" in new_lessons
    assert usage["input_tokens"] == 120
    assert "Extra PNG note." in rb.last_messages[0]["content"]
    assert LESSONS_HEADER.strip() in system_prompt_with_lessons("P", new_lessons)


def test_default_arm_specs_and_candidates():
    assert set(DEFAULT_ARM_SPECS) == {
        "continual_vlm",
        "continual_png",
        "gepa_nopng_continual",
        "gepa_tools_continual",
    }
    assert DEFAULT_ARM_SPECS["continual_vlm"].run_python_drawings is False
    assert DEFAULT_ARM_SPECS["continual_png"].run_python_drawings is True
    assert DEFAULT_ARM_SPECS["gepa_nopng_continual"].evolved_drawings is False
    assert DEFAULT_ARM_SPECS["gepa_nopng_continual"].allow_orchestration_tool_dispatch is False
    assert DEFAULT_ARM_SPECS["gepa_tools_continual"].evolved_drawings is True
    assert DEFAULT_ARM_SPECS["gepa_tools_continual"].allow_orchestration_tool_dispatch is False

    # Verify all tracked evolved GEPA candidates load cleanly via Candidate.from_dir
    c_nopng = load_arm_candidate(DEFAULT_ARM_SPECS["gepa_nopng_continual"])
    assert c_nopng is not None and "castle_plan" in c_nopng.tools
    c_tools = load_arm_candidate(DEFAULT_ARM_SPECS["gepa_tools_continual"])
    assert c_tools is not None and "castle_next" in c_tools.tools
    full_dir = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "gepa_v2_ablations"
        / "full"
        / "best_candidate_1d563584ff9a"
        / "evolved"
    )
    c_full = Candidate.from_dir(full_dir)
    assert "castle_plan" in c_full.tools and bool(c_full.orchestration)
