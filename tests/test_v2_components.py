"""Unit tests for GEPA v2 components (tool result channel, scoring, profiler, sandbox)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
import pytest

from castle_harness.candidates import Candidate
from castle_harness.gepa_v2 import (
    _validate_candidate_on_sample,
    load_candidate_dir,
    write_candidate_dir,
)
from castle_harness.scoring import aggregate_task_scores, episode_score, summarize_cohort
from castle_harness.tools import ToolDispatcher
from castle_harness.trace_profiler import format_cohort_markdown, profile_episode
from test_harness import FakeEnv


def test_tool_result_channel_handles_prints_and_large_json(tmp_path):
    """Candidate tools >4KB JSON and debug prints no longer break json.loads."""
    code = (
        "def run(args):\n"
        "    print('debug line that used to crash json.loads!')\n"
        "    return {'items': [{'part': i, 'coords': [0.1 * i, 0.2, 0.3], 'note': 'x' * 200} for i in range(40)]}\n"
    )
    cand = Candidate(
        skills={},
        tools={
            "big_plan": {
                "description": "Return a >8KB JSON payload after printing debug text.",
                "parameters": {"type": "object", "properties": {}},
                "code": code,
            }
        },
        orchestration=(
            "def run(args):\n"
            "    print('debug from orchestration')\n"
            "    if args['turn'] == 1:\n"
            "        return {'instruction': 'hello ' + 'a' * 5000}\n"
            "    return None\n"
        ),
    )
    dispatcher = ToolDispatcher(FakeEnv(), tmp_path / "mem", tmp_path / "scratch", cand)
    res = dispatcher.dispatch("big_plan", {})
    assert len(res["items"]) == 40
    assert len(json.dumps(res)) > 9000
    dec = dispatcher.orchestration(1, [])
    assert dec == {"instruction": "hello " + "a" * 5000}


def test_partial_success_scoring_is_monotone_and_bounded():
    zero_move = {
        "target_id": "U0002",
        "passed": False,
        "parts": 19,
        "parts_correct": 0,
        "sim_steps": 101,
        "per_part_errors": [
            {"index": i, "position_error_m": 0.02, "orientation_error_deg": 0.0, "upright": True, "correct": False}
            for i in range(19)
        ],
    }
    assert episode_score(zero_move) == 0.0

    moved_close = {
        "target_id": "U0002",
        "passed": False,
        "parts": 19,
        "parts_correct": 4,
        "sim_steps": 8000,
        "per_part_errors": [
            {"index": i, "position_error_m": 0.002 if i < 4 else 0.025 if i < 10 else 0.30, "orientation_error_deg": 0.1, "upright": True, "correct": i < 4}
            for i in range(19)
        ],
    }
    almost_pass = {
        "target_id": "U0002",
        "passed": False,
        "parts": 19,
        "parts_correct": 18,
        "sim_steps": 19000,
        "per_part_errors": [
            {"index": i, "position_error_m": 0.001 if i < 18 else 0.01, "orientation_error_deg": 0.1, "upright": True, "correct": i < 18}
            for i in range(19)
        ],
    }
    full_pass = {**almost_pass, "passed": True, "parts_correct": 19}

    s0 = episode_score(zero_move)
    s1 = episode_score(moved_close)
    s2 = episode_score(almost_pass)
    s3 = episode_score(full_pass)
    assert 0.0 == s0 < s1 < s2 < 0.80 < s3 == 1.0

    agg = aggregate_task_scores([zero_move, full_pass])
    assert agg["U0002"] == pytest.approx(0.5)
    summary = summarize_cohort([moved_close, full_pass])
    assert summary["passed"] == 1 and summary["episodes"] == 2


def test_trace_profiler_detects_identical_run_python_loops_and_rejections(tmp_path):
    log = tmp_path / "ep.jsonl"
    turns = []
    for t in range(1, 6):
        turns.append(
            {
                "turn": t,
                "tool_calls": [{"id": f"c{t}", "name": "run_python", "arguments": {"code": "print('same')"}}],
                "tool_results": [{"id": f"c{t}", "name": "run_python", "result": {"returncode": 0, "stdout": "same"}}],
            }
        )
    turns.append(
        {
            "turn": 6,
            "tool_calls": [{"id": "c6", "name": "move_part", "arguments": {"part": 0, "x": 0.4, "y": 0.0, "z": 0.02}}],
            "tool_results": [{"id": "c6", "name": "move_part", "result": {"ok": False, "reason": "planning_cpu_budget"}}],
        }
    )
    log.write_text("\n".join(json.dumps(x) for x in turns) + "\n")
    row = {
        "target_id": "U0011",
        "order_index": 0,
        "passed": False,
        "parts": 24,
        "parts_correct": 0,
        "sim_steps": 101,
        "wall_s": 50.0,
        "input_tokens": 100000,
        "output_tokens": 2000,
        "failure_category": "budget_exhausted:total_tokens",
        "per_part_errors": [],
    }
    prof = profile_episode(row, log)
    assert prof["max_identical_run_python_streak"] == 5
    assert prof["first_move_turn"] == 6
    assert prof["rejection_reasons"] == {"planning_cpu_budget": 1}
    md = format_cohort_markdown("Test", [row], [prof])
    assert "planning_cpu_budget" in md and "U0011" in md


def test_candidate_sandbox_roundtrip_and_validation(tmp_path):
    sandbox = tmp_path / "sandbox"
    sample = sandbox / "samples" / "U0008"
    sample.mkdir(parents=True)
    (sample / "task.json").write_text(json.dumps({"parts": [{"index": 0, "size_m": [0.04, 0.04, 0.04]}], "images": ["top", "front", "side"]}))
    (sample / "state.json").write_text(json.dumps({"parts": [{"index": 0, "size_m": [0.04, 0.04, 0.04], "position": [0.4, 0.0, 0.02], "upright": True}], "sim_steps": 0}))
    for v in ("top", "front", "side"):
        Image.new("RGB", (32, 32), (160, 194, 232)).save(sample / f"target_{v}.png")

    cand = Candidate(
        skills={"guide.md": "Use read_dims."},
        tools={
            "read_dims": {
                "description": "Inspect target_top.png dimensions",
                "parameters": {"type": "object", "properties": {}},
                "code": (
                    "from PIL import Image\n"
                    "def run(args):\n"
                    "    im = Image.open('target_top.png')\n"
                    "    return {'size': list(im.size)}\n"
                ),
            }
        },
        orchestration="def run(args):\n    return {'tool': 'read_dims', 'arguments': {}} if args['turn'] == 1 else None\n",
    )
    write_candidate_dir(cand, sandbox / "candidate")
    reloaded = load_candidate_dir(sandbox / "candidate")
    assert reloaded == cand
    val = _validate_candidate_on_sample(
        sandbox, "U0008", [{"name": "read_dims", "arguments": {}}], True
    )
    assert val["valid"] is True
    assert val["tool_results"][0]["ok"] is True
    assert "[32, 32]" in val["tool_results"][0]["result_preview"]
    assert val["orchestration"]["turn1_decision"] == {"tool": "read_dims", "arguments": {}}

    # llm_tools ablation: drawings still allowed, but direct tool dispatch from orchestration rejected.
    val_llm = _validate_candidate_on_sample(
        sandbox,
        "U0008",
        [{"name": "read_dims", "arguments": {}}],
        True,
        evolved_drawings=True,
        allow_orchestration_tool_dispatch=False,
    )
    assert val_llm["tool_results"][0]["ok"] is True
    assert val_llm["orchestration"]["ok"] is False
    assert "disabled" in val_llm["orchestration"]["error"]

    # no_png ablation: drawings hidden from candidate tools too.
    val_nopng = _validate_candidate_on_sample(
        sandbox,
        "U0008",
        [{"name": "read_dims", "arguments": {}}],
        True,
        evolved_drawings=False,
        allow_orchestration_tool_dispatch=False,
    )
    assert val_nopng["tool_results"][0]["ok"] is True
    assert "FileNotFoundError" in val_nopng["tool_results"][0]["result_preview"]
    assert val_nopng["orchestration"]["ok"] is False
