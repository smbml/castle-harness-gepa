"""Continual harness: reflect after each episode and carry lessons forward.

Ported from lianegalanti/castle-harness (dev@4918366) with optional extra system
context for PNG-allowed and GEPA+continual arms.

After every task the harness (not the agent) makes one extra model call. It
shows the model the episode's outcome and a compact log of its own actions,
plus the current lessons file, and asks for a rewritten lessons file. The
lessons are injected into the system prompt of every later task.
"""

from __future__ import annotations

import json
from pathlib import Path

LESSONS_HEADER = (
    "\n\nLessons from your earlier tasks (written by you after each task, "
    "carried forward by the harness):\n"
)

REFLECT_SYSTEM = (
    "You are improving the playbook of a robot-building agent. The agent builds "
    "box structures in a physics simulator from orthographic target images, "
    "using tools (get_task, observe, move_part, reset_scene, run_python, memory "
    "tools, submit). After each task you rewrite its lessons file. The lessons "
    "are shown to the agent at the start of every future task, which will have "
    "a different target structure."
)

REFLECT_INSTRUCTIONS = """Rewrite the lessons file using what this task showed.

Rules:
- Keep only general, reusable guidance: how to read the images and grid, how to snap positions to exact values from part sizes, build order, which planner rejections mean what, how to verify before submit, budget use. No coordinates or part indices specific to this task.
- Keep earlier lessons that still look right, fix ones this task contradicted, and drop weak ones.
- Prefer concrete, checkable procedures over vague advice.
- At most 500 words. Output only the new lessons file as plain Markdown, nothing else."""

_MAX_LOG_CHARS = 24_000


def _short(value, limit: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, allow_nan=False)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def episode_digest(episode_path: Path) -> str:
    """One line per tool call: name, arguments, and a clipped result."""
    lines = []
    for raw in Path(episode_path).read_text().splitlines():
        if not raw.strip():
            continue
        record = json.loads(raw)
        if "turn" not in record:
            continue
        results = {item["id"]: item["result"] for item in record.get("tool_results", [])}
        for call in record.get("tool_calls", []):
            result = results.get(call["id"])
            if call["name"] == "get_task":
                summary = "(task parts and target images)"
            elif call["name"] == "observe":
                summary = _short(result, 300)
            else:
                summary = _short(result, 400)
            lines.append(
                f"t{record['turn']} {call['name']}"
                f"({_short(call.get('arguments', {}), 300)}) -> {summary}"
            )
    text = "\n".join(lines)
    if len(text) > _MAX_LOG_CHARS:
        half = _MAX_LOG_CHARS // 2
        text = text[:half] + "\n... [middle of log omitted] ...\n" + text[-half:]
    return text


def outcome_summary(row: dict) -> str:
    """The scored result the agent's next attempt should learn from."""
    keys = (
        "passed",
        "parts",
        "parts_correct",
        "failure_category",
        "budget_exhausted",
        "failing_checks",
        "n_tool_calls",
        "input_tokens",
        "output_tokens",
    )
    summary = {key: row.get(key) for key in keys}
    summary["per_part_errors"] = row.get("per_part_errors", [])
    return _short(summary, 6000)


def reflect(
    backend,
    lessons: str,
    row: dict,
    episode_path: Path,
    *,
    system_extra: str = "",
):
    """Return (new_lessons, usage) from one tool-free model call."""
    system = REFLECT_SYSTEM + (f"\n\n{system_extra.strip()}" if system_extra.strip() else "")
    user = (
        f"Current lessons file:\n<lessons>\n{lessons or '(empty)'}\n</lessons>\n\n"
        f"Outcome of the task just finished:\n{outcome_summary(row)}\n\n"
        f"The agent's actions (one line per tool call):\n"
        f"<log>\n{episode_digest(episode_path)}\n</log>\n\n"
        f"{REFLECT_INSTRUCTIONS}"
    )
    turn, usage = backend.respond(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        [],
    )
    new_lessons = turn.get("content", "").strip()
    return (new_lessons or lessons), usage


def system_prompt_with_lessons(base_prompt: str, lessons: str) -> str:
    if not lessons or not lessons.strip():
        return base_prompt
    return base_prompt.rstrip() + LESSONS_HEADER + lessons.strip() + "\n"
