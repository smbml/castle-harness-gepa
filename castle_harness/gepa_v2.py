"""GEPA v2: GPU-batched, partial-success, sandboxed-Opus Castle harness evolver.

Key upgrades over v1:
1. Dense partial-success scoring (binary pass = 1.0, partial credit in [0, 0.78])
   giving GEPA smooth Pareto-frontier gradient even at 0% full pass.
2. Native GPU-batched MuJoCo-Warp evaluation via ModelPool + ActivePathControl
   instead of competing processes thrashing GPU 0.
3. True GEPA minibatch triage (fast 3-task screen -> full 9-task promotion)
   and system-aware Pareto merges.
4. Deterministic trace profiler ($0, <0.1s) replacing 18 Opus log analysts.
5. Jailed Bubblewrap-sandboxed Opus Author with interactive Python testing and
   drawing inspection on actor-visible inputs ONLY (zero ground-truth leakage).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from PIL import Image

import run as castle_run
from castle_harness.agent import Budgets, run_episode
from castle_harness.backends import ScriptedBackend
from castle_harness.batched_env import EpisodeJob, SlotCastleEnv, run_batched_episodes
from castle_harness.candidates import Candidate, CandidateRepo, canonical
from castle_harness.claude_actor import (
    ClaudeSDKActorBackend,
    _load_sdk,
    _strip_api_env_overrides,
)
from castle_harness.evolution import read, save
from castle_harness.frontier import TASKS, frontier, merge_candidate, merge_inputs
from castle_harness.isolated_python import _lib_dynload, _package_roots
from castle_harness.sail import Ledger, SailBackend
from castle_harness.scoring import aggregate_task_scores, episode_score, summarize_cohort
from castle_harness.tasks import DEFAULT_TASKS
from castle_harness.tools import ToolDispatcher
from castle_harness.trace_profiler import format_cohort_markdown, profile_episode

ROOT = Path(__file__).resolve().parents[1]
BASE_PROMPT_PATH = ROOT / "prompts/paper_image.txt"
EASY_TASKS = ["U0008", "U0080", "U0149"]
HARD_TASKS = ["U0002", "U0007", "U0011", "U0012", "U0024", "U0052"]
HELDOUT_SAMPLE = [
    "U0297",
    "U0337",
    "U0236",
    "U0078",
    "U0396",
    "U0161",
    "U0094",
    "U0256",
    "U0290",
    "U0158",
]

MODE_CONFIGS: dict[str, dict[str, Any]] = {
    "full": {
        "evolved_drawings": True,
        "allow_orchestration_tool_dispatch": True,
        "label": "Full GEPA (tools + orchestration, PNG access allowed)",
    },
    "llm_tools": {
        "evolved_drawings": True,
        "allow_orchestration_tool_dispatch": False,
        "label": "LLM-in-the-loop (evolved tools/skills/instructions, PNG access allowed; NO direct tool dispatch in orchestration)",
    },
    "no_png": {
        "evolved_drawings": False,
        "allow_orchestration_tool_dispatch": False,
        "label": "No-PNG LLM-in-the-loop (VLM-only vision; NO PNG mounts in evolved tools/orchestration, NO direct tool dispatch)",
    },
}


def _author_system_for_mode(mode: str) -> str:
    if mode == "full":
        return AUTHOR_SYSTEM
    if mode == "llm_tools":
        return (
            AUTHOR_SYSTEM
            + "\n\n## STRICT ABLATION CONSTRAINT (`llm_tools` — LLM-in-the-Loop)\n"
            + "- **Direct `{\"tool\": ..., \"arguments\": ...}` dispatch from `orchestration.py` is DISABLED and raises an error.**\n"
            + "- `orchestration.py` may ONLY return `None` or `{\"instruction\": \"...\"}`.\n"
            + "- The **LLM actor itself** must invoke tools, decide placements, call `move_part`, recover from failures, and call `submit()`.\n"
            + "- Evolved Python tools **DO** have access to `target_top.png`, `target_front.png`, `target_side.png` (PIL/NumPy/SciPy), `task.json`, and `state.json`!\n"
            + "- Design **ergonomic, compact tools** (e.g., a vision/geometry solver + a stateful `next_step` / `verify_scene` advisor that reads `state.json` and recommends the exact next safe `move_part` or unblocking move!) paired with crisp `skills/*.md` and instruction-only `orchestration.py` nudges so a small LLM actor (`claude-haiku-4-5`) reliably executes 19–31 part builds with minimal wasted tokens!\n"
        )
    if mode == "no_png":
        return (
            AUTHOR_SYSTEM
            + "\n\n## STRICT ABLATION CONSTRAINT (`no_png` — VLM-Only Vision, LLM-in-the-Loop)\n"
            + "- **Direct `{\"tool\": ..., \"arguments\": ...}` dispatch from `orchestration.py` is DISABLED.** `orchestration.py` may ONLY return `None` or `{\"instruction\": \"...\"}`.\n"
            + "- **Programmatic PNG access is DISABLED at runtime:** `target_top.png`, `target_front.png`, and `target_side.png` are **NOT mounted** inside evolved tools or `orchestration.py`! Only the VLM actor sees the images directly.\n"
            + "- Evolved tools & orchestration CAN read `/episode/task.json` (part sizes) and `/episode/state.json` (current part poses) and writable `/episode/` scratch files.\n"
            + "- Focus on what genuinely helps a VLM-only actor: interactive geometry/support snapping & overlap validation tools (taking the VLM's rough grid readings and snapping `z`/shared edges/centerlines to exact size-consistent coordinates), parked-stack unblocking advisors, crisp reading/verification skills, and instruction-only orchestration guards (e.g. preventing repeated identical calls, detecting buried parts or drift, nudging `reset_scene` or `observe` after failures).\n"
        )
    raise ValueError(f"Unknown mode: {mode}")

AUTHOR_SYSTEM = """You are an expert robotics, computer vision, and agent-harness engineer evolving a Castle UR5e block-stacking harness via GEPA.

## Mission
Improve the actor harness in `candidate/` so the robot builds 3D block structures from ONLY three orthographic drawings (`target_top.png`, `target_front.png`, `target_side.png`) plus `task.json` (part sizes only) and `state.json` (current poses).
The GEPA objective gives **1.0** for a full physical pass (all parts <=5mm, <=5 deg, valid support contacts, settled 1s) and **smooth partial credit up to 0.78** based on `parts_correct / parts` and upright proximity within 5cm/20cm.

## Editable Candidate Layout (`candidate/`)
Write files into `candidate/` (do NOT modify `samples/` or `diagnostics/`):
- `candidate/actor/prompt.md` — optional full replacement for `base_prompt.txt` (omit or leave empty to keep base prompt)
- `candidate/actor/orchestration.py` — optional Python hook defining `run(args)` called before EVERY turn with `{"turn": int, "last_results": list}`. Can return:
  - `None` (let the LLM actor respond)
  - `{"instruction": "..."}` (inject a user guidance message before the LLM responds)
  - `{"tool": "<tool_name>", "arguments": {...}}` (directly execute ANY built-in or candidate tool without spending an LLM turn!)
- `candidate/skills/<name>.md` — named Markdown skill sections appended to the system prompt (regex `[a-z][a-z0-9_-]{0,48}.md`)
- `candidate/tools/<name>.py` + `candidate/tools/<name>.json` — custom Python tools (`name` regex `[a-z][a-z0-9_]{0,48}`, not built-in). `.json` has `{"description": str, "parameters": {"type": "object", ...}}`. `.py` defines `run(args)` returning JSON (up to 256 KiB; serialized cleanly via a dedicated file so debug prints will not break JSON!).

## Runtime Sandbox Capabilities for Evolved Tools & Orchestration
Both candidate tools and `orchestration.py` run inside an offline Linux Bubblewrap sandbox with:
- `PIL` (Pillow), `numpy`, `scipy` installed!
- `/episode/task.json` (part index + `size_m`), `/episode/state.json` (current part poses + `sim_steps`), `/episode/target_top.png`, `/episode/target_front.png`, `/episode/target_side.png`, and a writable `/episode/` scratch directory (files written there persist across turns within an episode!).
- Note: built-in `run_python` cannot read the target PNGs under `paper_protocol`, **but candidate tools and `orchestration.py` CAN read all three target PNGs with PIL/NumPy/SciPy!**

## Engineering Strategy
1. First inspect `diagnostics/summary.md` and `diagnostics/parent_profiles.json` (and `diagnostics/prior_attempts.json` if present) to understand the exact failure modes and partial-success gaps.
2. Inspect actual sample drawings (`view_image`) and probe pixel values with `run_python_in_sandbox` to understand the deterministic orthographic rendering (grid lines, axis tick labels, colored block faces, white part-index label boxes).
3. Build **general, target-agnostic** perception/geometry/planning/recovery code — NEVER hardcode any task IDs or specific coordinates! It will be tested on unseen held-out structures too.
4. Always test your changes using `validate_candidate` on MULTIPLE sample tasks (both easy 7-part and hard 19–31-part structures) before finishing! Verify every tool/orchestration executes cleanly with zero exceptions, exact support consistency (bottom of each part == top of supports or table z=0, zero 3D overlaps), and parked-stack unblocking (don't try to pick a buried parked part before moving parts resting on top of it!).
5. Keep total candidate size <= 128 KiB and per-tool runtime well under 15 seconds (CPU limit is 55s).
6. When ready and verified, return your final structured JSON summary.
"""

AUTHOR_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {"enum": ["propose", "abstain"]},
        "hypothesis": {"type": "string"},
        "changes_summary": {"type": "string"},
        "expected_gain": {"type": "string"},
        "validation_notes": {"type": "string"},
    },
    "required": [
        "decision",
        "hypothesis",
        "changes_summary",
        "expected_gain",
        "validation_notes",
    ],
    "additionalProperties": False,
}


def _safe_rel(root: Path, rel: str) -> Path:
    resolved = (root / rel).resolve()
    root_res = root.resolve()
    if resolved != root_res and root_res not in resolved.parents:
        raise ValueError(f"Path escapes sandbox: {rel}")
    return resolved


def load_candidate_dir(candidate_dir: Path) -> Candidate:
    """Materialize a Candidate object from a directory tree under candidate_dir."""
    skills: dict[str, str] = {}
    tools: dict[str, dict[str, Any]] = {}
    prompt = ""
    orchestration = ""
    if not candidate_dir.exists():
        return Candidate({}, {}, "", "")
    prompt_file = candidate_dir / "actor" / "prompt.md"
    if prompt_file.is_file():
        prompt = prompt_file.read_text()
    orch_file = candidate_dir / "actor" / "orchestration.py"
    if orch_file.is_file():
        orchestration = orch_file.read_text()
    skills_dir = candidate_dir / "skills"
    if skills_dir.is_dir():
        for p in sorted(skills_dir.glob("*.md")):
            skills[p.name] = p.read_text()
    tools_dir = candidate_dir / "tools"
    if tools_dir.is_dir():
        stems = sorted({p.stem for p in tools_dir.iterdir() if p.is_file()})
        for stem in stems:
            py_file = tools_dir / f"{stem}.py"
            json_file = tools_dir / f"{stem}.json"
            if not py_file.is_file() or not json_file.is_file():
                raise ValueError(
                    f"Tool {stem!r} requires both {stem}.py and {stem}.json"
                )
            meta = json.loads(json_file.read_text())
            tools[stem] = {
                "description": meta["description"],
                "parameters": meta["parameters"],
                "code": py_file.read_text(),
            }
    return Candidate(skills=skills, tools=tools, prompt=prompt, orchestration=orchestration)


def write_candidate_dir(candidate: Candidate, candidate_dir: Path) -> None:
    """Write a Candidate's files into candidate_dir."""
    if candidate_dir.exists():
        shutil.rmtree(candidate_dir)
    candidate_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in candidate.files().items():
        dest = candidate_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)


def _run_bwrap_snippet(
    code: str,
    sandbox_root: Path,
    sample_dir: Path | None = None,
    *,
    mount_drawings: bool = True,
) -> dict[str, Any]:
    """Run arbitrary Author test Python strictly jailed inside bwrap --unshare-all."""
    work = sandbox_root / "scratch"
    work.mkdir(parents=True, exist_ok=True)
    command = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--setenv",
        "HOME",
        "/episode",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--ro-bind",
        str(Path(sys.executable).resolve()),
        "/usr/bin/python3.12",
    ]
    for path in (
        "/usr/bin/prlimit",
        "/usr/lib/python3.12",
        "/usr/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ):
        command.extend(["--ro-bind", path, path])
    command.extend(["--ro-bind", str(_lib_dynload()), "/usr/lib/python3.12/lib-dynload"])
    mounted: set[str] = set()
    for root in _package_roots():
        for name in ("numpy", "numpy.libs", "PIL", "pillow.libs", "scipy", "scipy.libs"):
            if name in mounted:
                continue
            p = root / name
            if p.is_dir():
                command.extend(["--ro-bind", str(p), "/packages/" + name])
                mounted.add(name)
    command.extend(
        [
            "--bind",
            str(work),
            "/episode",
            "--ro-bind",
            str(sandbox_root),
            "/sandbox",
        ]
    )
    if sample_dir is not None and sample_dir.is_dir():
        files_to_mount = ("task.json", "state.json") + (
            ("target_top.png", "target_front.png", "target_side.png")
            if mount_drawings
            else ()
        )
        for fname in files_to_mount:
            fp = sample_dir / fname
            if fp.is_file():
                command.extend(["--ro-bind", str(fp), f"/episode/{fname}"])
    prelude = "import sys; sys.path.insert(0, '/packages')\n"
    command.extend(
        [
            "--chdir",
            "/episode",
            "/usr/bin/prlimit",
            "--cpu=45",
            "--as=2147483648",
            "--fsize=8388608",
            "--nproc=64",
            "--",
            "/usr/bin/python3.12",
            "-I",
            "-c",
            prelude + code,
        ]
    )
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            timeout=50,
            check=False,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout.decode(errors="replace")[-12000:],
            "stderr": proc.stderr.decode(errors="replace")[-6000:],
        }
    except subprocess.TimeoutExpired:
        return {"returncode": None, "timeout": True, "stdout": "", "stderr": "Timed out (50s)"}


def _validate_candidate_on_sample(
    sandbox_root: Path,
    sample_task: str,
    tool_calls: list[dict[str, Any]],
    test_orchestration: bool,
    *,
    evolved_drawings: bool = True,
    allow_orchestration_tool_dispatch: bool = True,
) -> dict[str, Any]:
    """Validate candidate schema + run real ToolDispatcher under bwrap on a sample."""
    cand_dir = sandbox_root / "candidate"
    try:
        cand = load_candidate_dir(cand_dir)
    except Exception as exc:  # noqa: BLE001
        return {"valid": False, "error": f"Candidate validation failed: {type(exc).__name__}: {exc}"}

    sample_dir = sandbox_root / "samples" / sample_task
    if not sample_dir.is_dir():
        return {"valid": False, "error": f"Unknown sample task: {sample_task}"}

    task_spec = json.loads((sample_dir / "task.json").read_text())
    state_spec = json.loads((sample_dir / "state.json").read_text())
    images = {
        view: sample_dir / f"target_{view}.png" for view in ("top", "front", "side")
    }

    class _SampleScene:
        target_mode = "image"
        target_image_paths = images

        def task_spec(self):
            return task_spec

        def observe(self):
            return state_spec

    outputs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="castle-val-") as tmp:
        root = Path(tmp)
        dispatcher = ToolDispatcher(
            _SampleScene(),
            root / "memory",
            root / "scratch",
            cand,
            paper_protocol=True,
            evolved_drawings=evolved_drawings,
            allow_orchestration_tool_dispatch=allow_orchestration_tool_dispatch,
        )
        for call in tool_calls:
            name = call["name"]
            args = call.get("arguments") or {}
            t0 = time.perf_counter()
            try:
                res = dispatcher.dispatch(name, args)
                outputs.append(
                    {
                        "tool": name,
                        "ok": True,
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                        "result_preview": json.dumps(res)[:6000],
                    }
                )
            except Exception as exc:  # noqa: BLE001
                outputs.append(
                    {
                        "tool": name,
                        "ok": False,
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        orch_out = None
        if test_orchestration and cand.orchestration:
            t0 = time.perf_counter()
            try:
                dec = dispatcher.orchestration(1, [])
                orch_out = {
                    "ok": True,
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "turn1_decision": dec,
                }
            except Exception as exc:  # noqa: BLE001
                orch_out = {
                    "ok": False,
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "error": f"{type(exc).__name__}: {exc}",
                }
    return {
        "valid": True,
        "candidate_bytes": len(canonical(cand.components())),
        "tools": sorted(cand.tools),
        "skills": sorted(cand.skills),
        "has_prompt": bool(cand.prompt),
        "has_orchestration": bool(cand.orchestration),
        "tool_results": outputs,
        "orchestration": orch_out,
    }


def _create_author_mcp(
    sandbox_root: Path,
    *,
    evolved_drawings: bool = True,
    allow_orchestration_tool_dispatch: bool = True,
):
    """Build strictly sandbox-jailed MCP tools for the Opus Author agent."""
    sdk = _load_sdk()

    @sdk.tool("list_files", "List files inside the sandbox directory.", {"rel_path": str})
    async def list_files(args):
        target = _safe_rel(sandbox_root, args.get("rel_path") or ".")
        if not target.exists():
            return {"content": [{"type": "text", "text": f"Not found: {args.get('rel_path')}"}]}
        items = sorted(
            str(p.relative_to(sandbox_root)) + ("/" if p.is_dir() else "")
            for p in target.rglob("*")
            if not any(part.startswith(".") for part in p.relative_to(sandbox_root).parts)
        )[:300]
        return {"content": [{"type": "text", "text": json.dumps(items, indent=2)}]}

    @sdk.tool(
        "read_file",
        "Read lines from a text file in the sandbox.",
        {"rel_path": str, "start_line": int, "end_line": int},
    )
    async def read_file(args):
        target = _safe_rel(sandbox_root, args["rel_path"])
        if not target.is_file():
            return {"content": [{"type": "text", "text": f"Not a file: {args['rel_path']}"}]}
        lines = target.read_text(errors="replace").splitlines()
        s = max(1, int(args.get("start_line") or 1))
        e = min(len(lines), int(args.get("end_line") or (s + 300)))
        text = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
        return {"content": [{"type": "text", "text": text[:16000]}]}

    @sdk.tool(
        "write_file",
        "Write a file inside candidate/ or scratch/ within the sandbox.",
        {"rel_path": str, "content": str},
    )
    async def write_file(args):
        rel = args["rel_path"].lstrip("/")
        if not (rel.startswith("candidate/") or rel.startswith("scratch/")):
            return {
                "content": [
                    {
                        "type": "text",
                        "text": "Error: write_file may only write under candidate/ or scratch/.",
                    }
                ]
            }
        target = _safe_rel(sandbox_root, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args["content"])
        return {
            "content": [
                {"type": "text", "text": f"Wrote {rel} ({len(args['content'])} chars)."}
            ]
        }

    @sdk.tool(
        "delete_file",
        "Delete a file inside candidate/ or scratch/ within the sandbox.",
        {"rel_path": str},
    )
    async def delete_file(args):
        rel = args["rel_path"].lstrip("/")
        if not (rel.startswith("candidate/") or rel.startswith("scratch/")):
            return {"content": [{"type": "text", "text": "Error: delete only under candidate/ or scratch/."}]}
        target = _safe_rel(sandbox_root, rel)
        if target.is_file():
            target.unlink()
            return {"content": [{"type": "text", "text": f"Deleted {rel}."}]}
        return {"content": [{"type": "text", "text": f"Not found: {rel}"}]}

    @sdk.tool(
        "view_image",
        "View a target PNG inside samples/ (crop=[] for full image, or [left,top,right,bottom] for 2x zoom).",
        {
            "type": "object",
            "properties": {
                "rel_path": {"type": "string"},
                "crop": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["rel_path"],
            "additionalProperties": False,
        },
    )
    async def view_image(args):
        target = _safe_rel(sandbox_root, args["rel_path"])
        if not target.is_file():
            return {"content": [{"type": "text", "text": f"Image not found: {args['rel_path']}"}]}
        with Image.open(target) as orig:
            im = orig.convert("RGB")
        crop = args.get("crop") or []
        if len(crop) == 4:
            im = im.crop(tuple(crop))
            im = im.resize((im.width * 2, im.height * 2), Image.Resampling.NEAREST)
        buf = BytesIO()
        im.save(buf, format="PNG")
        return {
            "content": [
                {
                    "type": "image",
                    "mimeType": "image/png",
                    "data": base64.b64encode(buf.getvalue()).decode(),
                }
            ]
        }

    @sdk.tool(
        "run_python_in_sandbox",
        "Run Python inside the isolated bwrap sandbox (PIL/numpy/scipy available). Mounts sandbox at /sandbox and optionally mounts sample_task's task.json and state.json (plus target_*.png when allowed) at /episode/.",
        {"code": str, "sample_task": str},
    )
    async def run_python_in_sandbox(args):
        sample = (args.get("sample_task") or "").strip()
        sample_dir = _safe_rel(sandbox_root, f"samples/{sample}") if sample else None
        res = _run_bwrap_snippet(
            args["code"], sandbox_root, sample_dir, mount_drawings=evolved_drawings
        )
        return {"content": [{"type": "text", "text": json.dumps(res, indent=2)}]}

    @sdk.tool(
        "validate_candidate",
        "Validate candidate/ schema and execute candidate tools / turn-1 orchestration through the real ToolDispatcher on a sample task.",
        {
            "type": "object",
            "properties": {
                "sample_task": {"type": "string"},
                "tool_calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "arguments": {"type": "object"},
                        },
                        "required": ["name"],
                    },
                },
                "test_orchestration": {"type": "boolean"},
            },
            "required": ["sample_task"],
        },
    )
    async def validate_candidate(args):
        res = _validate_candidate_on_sample(
            sandbox_root,
            args["sample_task"],
            args.get("tool_calls") or [],
            bool(args.get("test_orchestration", True)),
            evolved_drawings=evolved_drawings,
            allow_orchestration_tool_dispatch=allow_orchestration_tool_dispatch,
        )
        return {"content": [{"type": "text", "text": json.dumps(res, indent=2)}]}

    tools_list = [
        list_files,
        read_file,
        write_file,
        delete_file,
        view_image,
        run_python_in_sandbox,
        validate_candidate,
    ]
    server = sdk.create_sdk_mcp_server(name="sandbox", tools=tools_list)
    allowed = [f"mcp__sandbox__{t.name}" for t in tools_list]
    return {"sandbox": server}, allowed


async def run_sandboxed_author(
    sandbox_root: Path,
    round_num: int,
    parent_sha: str,
    focus_tasks: list[str],
    *,
    mode: str = "full",
    model: str = "claude-opus-5-5",
    max_turns: int = 65,
    cli: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the sandboxed Opus Author to iteratively engineer & test a candidate."""
    cli_path = cli or (Path.home() / ".local/bin/claude")
    cfg = MODE_CONFIGS[mode]
    servers, allowed = _create_author_mcp(
        sandbox_root,
        evolved_drawings=cfg["evolved_drawings"],
        allow_orchestration_tool_dispatch=cfg["allow_orchestration_tool_dispatch"],
    )
    env_overrides = _strip_api_env_overrides()
    opts_kwargs: dict[str, Any] = dict(
        cli_path=cli_path,
        model=model,
        cwd=str(sandbox_root),
        system_prompt=_author_system_for_mode(mode),
        tools=[],
        mcp_servers=servers,
        allowed_tools=allowed,
        setting_sources=[],
        strict_mcp_config=True,
        permission_mode="dontAsk",
        max_turns=max_turns,
        output_format={"type": "json_schema", "schema": AUTHOR_OUTPUT_SCHEMA},
    )
    if env_overrides:
        opts_kwargs["env"] = env_overrides

    if mode == "full":
        mode_note = (
            "Your tools and orchestration hook CAN read `target_top.png`, `target_front.png`, "
            "`target_side.png` with PIL/NumPy/SciPy, plus `task.json` and `state.json`, and "
            "orchestration may dispatch tools directly or inject instructions."
        )
    elif mode == "llm_tools":
        mode_note = (
            "ABLATION `llm_tools` (LLM-in-the-loop): Your Python tools CAN read `target_*.png` "
            "with PIL/NumPy/SciPy, `task.json`, and `state.json`, BUT direct `{\"tool\": ...}` "
            "dispatch from `orchestration.py` is DISABLED. The LLM actor itself must call tools "
            "and execute every `move_part` and `submit`. Design clean, ergonomic tools + skills + "
            "instruction-only orchestration nudges!"
        )
    else:
        mode_note = (
            "ABLATION `no_png` (VLM-only vision, LLM-in-the-loop): Neither evolved tools nor "
            "`orchestration.py` have access to `target_*.png` at runtime, AND direct `{\"tool\": ...}` "
            "dispatch in `orchestration.py` is DISABLED. Focus on geometry snapping / overlap / "
            "support / parked-stack tools (using `task.json` & `state.json`), prompt/skills, and "
            "instruction-only orchestration recovery guards!"
        )

    prompt = (
        f"## GEPA Round {round_num} — Mutating Parent `{parent_sha[:12]}` (mode: `{mode}`)\n\n"
        f"Focus minibatch tasks for triage: **{', '.join(focus_tasks)}** "
        f"(all 9 README tasks will be evaluated if minibatch improves).\n\n"
        f"{mode_note}\n\n"
        f"You have at most **{max_turns} turns** — leave your last 3 turns to ensure every tool in "
        "`candidate/tools/` has BOTH `.py` and `.json`, run `validate_candidate` across multiple "
        "sample tasks, and return your structured JSON summary. Start by listing files and reading "
        "`diagnostics/summary.md` and `diagnostics/parent_profiles.json` "
        "(plus `diagnostics/prior_attempts.json` if it exists)."
    )

    sdk = _load_sdk()
    async with sdk.ClaudeSDKClient(options=sdk.ClaudeAgentOptions(**opts_kwargs)) as client:
        await client.query(prompt)
        terminal: Any = None
        tool_events = 0
        async for message in client.receive_response():
            if isinstance(message, sdk.AssistantMessage):
                tool_events += 1
            if isinstance(message, sdk.ResultMessage):
                terminal = message

    if terminal is None:
        raise RuntimeError("Sandboxed Opus Author terminated without ResultMessage")
    meta = {
        "model": model,
        "subtype": terminal.subtype,
        "stop_reason": terminal.stop_reason,
        "usage": terminal.usage,
        "sdk_estimated_cost_usd": terminal.total_cost_usd,
        "assistant_turns": tool_events,
    }
    output = terminal.structured_output
    if not isinstance(output, dict):
        # Fallback if the model hit max_turns after writing valid files to candidate/.
        output = {
            "decision": "propose",
            "hypothesis": f"Recovered from {terminal.subtype}/{terminal.stop_reason}",
            "changes_summary": str(terminal.result or "")[:1000],
            "expected_gain": "See candidate/ diff",
            "validation_notes": "Auto-recovered after turn limit",
        }
    else:
        import jsonschema

        jsonschema.validate(output, AUTHOR_OUTPUT_SCHEMA)
    return output, meta


def _materialize_actor_visible_sample(attempt_dir: Path, dest_dir: Path) -> None:
    """Create ONLY actor-visible files (task.json, state.json, target_*.png) — NO ground truth."""
    if (dest_dir / "target_side.png").is_file() and (dest_dir / "state.json").is_file():
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    plan = json.loads((attempt_dir / "plan.json").read_text())
    active_count = int(plan.get("active_part_count", len(plan["sizes"])))
    task_spec = {
        "parts": [
            {
                "index": i,
                "size_m": list(map(float, plan["sizes"][i])),
                "target_yaw_deg": 0.0,
            }
            for i in range(active_count)
        ],
        "images": ["top", "front", "side"],
    }
    save(dest_dir / "task.json", task_spec)

    import numpy as np
    from scipy.spatial.transform import Rotation
    import castle_reasoning.runtime.execution.success as cr_success
    import castle_reasoning.runtime.simulation.robot as cr_robot
    from castle_harness.target_images import render_target_views

    with np.load(attempt_dir / "replay.npz") as replay:
        qpos = replay["qpos"][0].copy()
        demo_final = replay["qpos"][-1].copy()

    parts = []
    for i in range(active_count):
        pose = qpos[14 + 7 * i : 21 + 7 * i]
        size = np.asarray(plan["sizes"][i], dtype=float)
        angle = float(np.rad2deg(cr_success.orientation_error(pose[None, 3:], size[None])[0]))
        q = pose[3:]
        yaw = float(Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_euler("zyx", degrees=True)[0])
        parts.append(
            {
                "index": i,
                "size_m": size.tolist(),
                "position": pose[:3].tolist(),
                "yaw_deg": yaw,
                "upright": bool(angle <= 5.0),
                "orientation_error_deg": angle,
            }
        )
    state_spec = {
        "parts": parts,
        "arm_at_home": bool(np.max(np.abs(qpos[:6] - cr_robot.HOME)) <= 0.04),
        "gripper_state": {
            "closure": float(qpos[6] / 0.8),
            "open": bool(np.max(np.abs(qpos[6:14])) <= 0.08),
        },
        "sim_steps": 0,
        "wall_s": 0.0,
    }
    save(dest_dir / "state.json", state_spec)
    render_target_views(demo_final, plan["sizes"], dest_dir, active_count)


class GepaV2Study:
    """End-to-end GPU-batched, partial-success GEPA controller."""

    def __init__(
        self,
        out_dir: Path,
        *,
        mode: str = "full",
        backend_name: str = "claude-sdk",
        actor_model: str = "claude-haiku-4-5",
        author_model: str = "claude-opus-5-5",
        devices: list[str] = ("cuda:1",),
        budgets: Budgets | None = None,
        tasks: list[str] | None = None,
        heldout_tasks: list[str] | None = None,
        import_base: Path | None = None,
        sail_budget_usd: float = 10.0,
        max_worlds_per_pool: int | None = None,
    ):
        if mode not in MODE_CONFIGS:
            raise ValueError(f"Unknown mode: {mode}")
        self.out_dir = Path(out_dir).resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.mode_cfg = MODE_CONFIGS[mode]
        self.backend_name = backend_name
        self.actor_model = actor_model
        self.author_model = author_model
        self.devices = list(devices)
        self.budgets = budgets or Budgets(
            max_turns=120,
            max_total_tokens=2_000_000,
            max_sim_steps=1_000_000,
            max_wall_s=3600.0,
        )
        self.tasks = list(tasks or DEFAULT_TASKS.split(","))
        self.heldout_tasks = list(heldout_tasks or HELDOUT_SAMPLE)
        self.max_worlds_per_pool = max_worlds_per_pool
        self.repo = CandidateRepo(self.out_dir / "git", bootstrap=ROOT)
        self.sail_ledger = (
            Ledger(self.out_dir / "sail.sqlite", sail_budget_usd, 6500)
            if backend_name == "sail"
            else None
        )
        self.state_path = self.out_dir / "state.json"
        if self.state_path.is_file():
            self.state = read(self.state_path)
            self.state.setdefault("mode", mode)
        else:
            self.state = {
                "base": self.repo.base,
                "mode": mode,
                "backend": backend_name,
                "actor_model": actor_model,
                "author_model": author_model,
                "tasks": self.tasks,
                "scores": {},
                "pass_counts": {},
                "rounds": [],
            }
            self._save_state()
        if import_base is not None:
            self.import_baseline_episodes(Path(import_base).resolve())

    def import_baseline_episodes(self, source_run: Path) -> int:
        """Import verified empty-base receipts from an existing GEPA v2 run."""
        src_state = read(source_run / "state.json")
        src_base = src_state["base"]
        src_ep_root = source_run / "episodes" / src_base
        if not src_ep_root.is_dir():
            return 0
        imported = 0
        for task_dir in sorted(src_ep_root.iterdir()):
            rec_file = task_dir / "receipt.json"
            if not task_dir.is_dir() or not rec_file.is_file():
                continue
            dest = self._case_dir(self.repo.base, task_dir.name)
            if (dest / "receipt.json").is_file():
                continue
            shutil.copytree(task_dir, dest, dirs_exist_ok=True)
            rec = read(dest / "receipt.json")
            rec["revision"] = self.repo.base
            rec["imported_from"] = str(source_run)
            save(dest / "receipt.json", rec)
            imported += 1
        if imported:
            print(
                f"Imported {imported} verified baseline episodes from {source_run.name} "
                f"into base {self.repo.base[:10]}",
                flush=True,
            )
        return imported

    def _save_state(self) -> None:
        save(self.state_path, self.state)

    def _case_dir(self, sha: str, task: str) -> Path:
        return self.out_dir / "episodes" / sha / task

    def _make_actor_backend(self, env: SlotCastleEnv):
        if self.backend_name == "scripted":
            return ScriptedBackend(env.plan, env.execution_order)
        if self.backend_name == "claude-sdk":
            return ClaudeSDKActorBackend(model=self.actor_model, effort="low")
        if self.backend_name == "sail":
            assert self.sail_ledger is not None
            return SailBackend(self.sail_ledger, final=True, timeout=600)
        raise ValueError(f"Unsupported backend: {self.backend_name}")

    def evaluate_tasks(
        self, sha: str, task_ids: list[str], *, label: str = ""
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
        """Evaluate missing tasks for revision `sha` in a GPU-batched pool."""
        candidate = self.repo.load(sha)
        attempts = castle_run.resolve_attempts(task_ids)
        missing = [
            t for t in task_ids if not (self._case_dir(sha, t) / "receipt.json").is_file()
        ]
        elapsed = 0.0
        if missing:
            t0 = time.perf_counter()

            def make_runner(tid: str):
                def _run(env: SlotCastleEnv) -> dict[str, Any]:
                    dest = self._case_dir(sha, tid)
                    dest.mkdir(parents=True, exist_ok=True)
                    env.render_target_images(dest / "images")
                    mem = dest / "memory"
                    if mem.exists():
                        shutil.rmtree(mem)
                    mem.mkdir()
                    ep_log = dest / "episode.jsonl"
                    backend = self._make_actor_backend(env)
                    try:
                        episode = run_episode(
                            env,
                            backend,
                            mem,
                            self.budgets,
                            ep_log,
                            system_prompt_path=BASE_PROMPT_PATH,
                            candidate=candidate,
                            paper_protocol=True,
                            evolved_drawings=self.mode_cfg["evolved_drawings"],
                            allow_orchestration_tool_dispatch=self.mode_cfg[
                                "allow_orchestration_tool_dispatch"
                            ],
                        )
                    finally:
                        close_fn = getattr(backend, "close", None)
                        if callable(close_fn):
                            close_fn()
                    row = castle_run.result_row(
                        tid,
                        env.active_part_count,
                        0,
                        "wipe",
                        self.backend_name,
                        self.actor_model,
                        episode,
                    )
                    row["partial_score"] = episode_score(row)
                    prof = profile_episode(row, ep_log)
                    save(dest / "profile.json", prof)
                    save(dest / "receipt.json", {"revision": sha, "row": row})
                    print(
                        f"[{label or sha[:10]}] {tid}: pass={row['passed']} "
                        f"score={row['partial_score']:.3f} parts={row['parts_correct']}/{row['parts']} "
                        f"sim={row['sim_steps']} wall={row['wall_s']:.1f}s "
                        f"stop={row['failure_category']}",
                        flush=True,
                    )
                    return row

                return _run

            jobs = [
                EpisodeJob(
                    job_id=f"{sha[:8]}:{tid}",
                    attempt_dir=attempts[tid],
                    runner=make_runner(tid),
                    target_mode="image",
                )
                for tid in missing
            ]
            run_batched_episodes(
                jobs,
                devices=self.devices,
                max_worlds_per_pool=self.max_worlds_per_pool,
            )
            elapsed = time.perf_counter() - t0

        rows: list[dict[str, Any]] = []
        profiles: list[dict[str, Any]] = []
        for tid in task_ids:
            dest = self._case_dir(sha, tid)
            rec = read(dest / "receipt.json")
            row = rec["row"]
            row["partial_score"] = episode_score(row)
            rows.append(row)
            prof_file = dest / "profile.json"
            if prof_file.is_file():
                profiles.append(read(prof_file))
            else:
                prof = profile_episode(row, dest / "episode.jsonl")
                save(prof_file, prof)
                profiles.append(prof)
        return rows, profiles, elapsed

    def score_full_suite(self, sha: str, label: str = "") -> dict[str, float]:
        rows, _, elapsed = self.evaluate_tasks(sha, self.tasks, label=label)
        scores = aggregate_task_scores(rows)
        self.state["scores"][sha] = scores
        self.state["pass_counts"][sha] = sum(1 for r in rows if r["passed"])
        self._save_state()
        if elapsed:
            print(
                f"Full suite [{sha[:10]}] finished in {elapsed:.1f}s: "
                f"passed={self.state['pass_counts'][sha]}/{len(self.tasks)}, "
                f"mean_score={sum(scores.values()) / len(scores):.3f}",
                flush=True,
            )
        return scores

    def _prepare_sandbox(
        self,
        round_num: int,
        parent_sha: str,
        focus_tasks: list[str],
        sample_tasks: list[str],
    ) -> Path:
        sandbox = self.out_dir / "rounds" / f"round-{round_num}" / "sandbox"
        if sandbox.exists():
            shutil.rmtree(sandbox)
        sandbox.mkdir(parents=True)
        shutil.copy2(BASE_PROMPT_PATH, sandbox / "base_prompt.txt")
        parent_cand = self.repo.load(parent_sha)
        write_candidate_dir(parent_cand, sandbox / "parent_candidate")
        write_candidate_dir(parent_cand, sandbox / "candidate")

        attempts = castle_run.resolve_attempts(sample_tasks)
        for tid in sample_tasks:
            _materialize_actor_visible_sample(attempts[tid], sandbox / "samples" / tid)

        diag_dir = sandbox / "diagnostics"
        diag_dir.mkdir(parents=True)
        parent_rows, parent_profiles, _ = self.evaluate_tasks(parent_sha, self.tasks)
        md_sections = [
            f"# Castle GEPA v2 Diagnostics (Round {round_num}, Parent `{parent_sha[:12]}`)",
            f"Focus minibatch for this round: **{', '.join(focus_tasks)}**",
            "",
            format_cohort_markdown(f"Parent `{parent_sha[:12]}`", parent_rows, parent_profiles),
        ]
        prior_attempts = []
        for prev in self.state["rounds"]:
            rev = prev.get("revision")
            if not rev or rev == self.repo.base:
                continue
            diff_text = self.repo.git("diff", self.repo.base, rev, "--", "evolved")
            mb_rows = prev.get("minibatch_rows") or []
            prior_attempts.append(
                {
                    "round": prev["round"],
                    "revision": rev,
                    "parent": prev["parent"],
                    "promoted": prev.get("promoted", False),
                    "hypothesis": (prev.get("proposal") or {}).get("hypothesis"),
                    "minibatch_parent_mean": prev.get("parent_minibatch_mean"),
                    "minibatch_child_mean": prev.get("child_minibatch_mean"),
                    "full_scores": self.state["scores"].get(rev),
                    "diff_from_base": diff_text[:20000],
                    "minibatch_profiles": prev.get("minibatch_profiles") or [],
                }
            )
            if mb_rows:
                md_sections.append("")
                md_sections.append(
                    format_cohort_markdown(
                        f"Prior Round {prev['round']} Candidate `{rev[:12]}` "
                        f"({'PROMOTED' if prev.get('promoted') else 'REJECTED'})",
                        mb_rows,
                        prev.get("minibatch_profiles"),
                    )
                )
        (diag_dir / "summary.md").write_text("\n".join(md_sections) + "\n")
        save(diag_dir / "parent_profiles.json", parent_profiles)
        if prior_attempts:
            save(diag_dir / "prior_attempts.json", prior_attempts)
        return sandbox

    def _choose_minibatch(self, parent_sha: str, round_num: int) -> list[str]:
        """Pick 1 easy regression guard + 2 lowest-scoring / rotating hard tasks."""
        scores = self.state["scores"][parent_sha]
        easy = [t for t in EASY_TASKS if t in self.tasks]
        hard = [t for t in self.tasks if t not in EASY_TASKS]
        guard = easy[round_num % len(easy)] if easy else self.tasks[0]
        # Prefer unsolved/lowest-scoring hard tasks, rotating ties across rounds.
        ranked = sorted(
            hard,
            key=lambda t: (
                scores.get(t, 0.0),
                (hard.index(t) + 2 * (round_num - 1)) % max(1, len(hard)),
            ),
        )
        picked = [guard] + ranked[:2]
        return picked

    def run_evolution(
        self,
        *,
        rounds: int = 2,
        author_max_turns: int = 35,
        run_heldout: bool = True,
    ) -> dict[str, Any]:
        """Execute full GEPA v2 loop: base -> N rounds (sandboxed Opus + triage + merge) -> held-out."""
        if self.repo.base not in self.state["scores"]:
            self.score_full_suite(self.repo.base, label="BASE")

        for rnum in range(len(self.state["rounds"]) + 1, rounds + 1):
            active_frontier = frontier(self.state["scores"])
            # Pick best-overall parent on the frontier (alternating if multiple).
            parent_sha = sorted(
                active_frontier,
                key=lambda s: (-sum(self.state["scores"][s].values()), s),
            )[(rnum - 1) % len(active_frontier)]
            focus_tasks = self._choose_minibatch(parent_sha, rnum)
            print(
                f"\n=== GEPA v2 Round {rnum}/{rounds} | parent={parent_sha[:10]} "
                f"| frontier={len(active_frontier)} | minibatch={focus_tasks} ===",
                flush=True,
            )

            sandbox = self._prepare_sandbox(rnum, parent_sha, focus_tasks, self.tasks)
            proposal_out, author_meta = asyncio.run(
                run_sandboxed_author(
                    sandbox,
                    rnum,
                    parent_sha,
                    focus_tasks,
                    mode=self.mode,
                    model=self.author_model,
                    max_turns=author_max_turns,
                )
            )
            round_dir = self.out_dir / "rounds" / f"round-{rnum}"
            save(
                round_dir / "proposal.json",
                {"output": proposal_out, "meta": author_meta},
            )

            round_rec: dict[str, Any] = {
                "round": rnum,
                "parent": parent_sha,
                "frontier_at_start": active_frontier,
                "minibatch": focus_tasks,
                "proposal": proposal_out,
                "author_meta": author_meta,
                "promoted": False,
            }

            if proposal_out["decision"] == "abstain":
                round_rec["status"] = "abstained"
                self.state["rounds"].append(round_rec)
                self._save_state()
                continue

            try:
                child = load_candidate_dir(sandbox / "candidate")
                child_sha = self.repo.commit(parent_sha, child)
            except Exception as exc:  # noqa: BLE001
                round_rec["status"] = "invalid"
                round_rec["error"] = f"{type(exc).__name__}: {exc}"
                self.state["rounds"].append(round_rec)
                self._save_state()
                continue

            round_rec["revision"] = child_sha
            if child_sha == parent_sha:
                round_rec["status"] = "unchanged"
                self.state["rounds"].append(round_rec)
                self._save_state()
                continue

            # Fast GPU-batched minibatch triage!
            mb_rows, mb_profiles, mb_wall = self.evaluate_tasks(
                child_sha, focus_tasks, label=f"R{rnum}-MB-{child_sha[:8]}"
            )
            parent_scores = self.state["scores"][parent_sha]
            parent_mb = sum(parent_scores[t] for t in focus_tasks) / len(focus_tasks)
            child_mb = sum(episode_score(r) for r in mb_rows) / len(mb_rows)
            easy_guard = focus_tasks[0]
            guard_row = next(r for r in mb_rows if r["target_id"] == easy_guard)
            guard_ok = (parent_scores[easy_guard] < 0.999) or (
                episode_score(guard_row) >= 0.999
            )

            promoted = (child_mb > parent_mb + 1e-4) and guard_ok
            round_rec.update(
                status="promoted" if promoted else "rejected_minibatch",
                promoted=promoted,
                parent_minibatch_mean=round(parent_mb, 4),
                child_minibatch_mean=round(child_mb, 4),
                minibatch_wall_s=round(mb_wall, 1),
                minibatch_rows=mb_rows,
                minibatch_profiles=mb_profiles,
            )
            print(
                f"Minibatch triage R{rnum}: parent={parent_mb:.3f} -> child={child_mb:.3f} "
                f"(guard {easy_guard} ok={guard_ok}) => {'PROMOTE' if promoted else 'REJECT'}",
                flush=True,
            )

            if promoted:
                self.score_full_suite(child_sha, label=f"R{rnum}-FULL-{child_sha[:8]}")
                # Attempt GEPA system-aware merge if frontier now has >=2 complementary revisions.
                post_frontier = frontier(self.state["scores"])
                round_rec["post_frontier"] = post_frontier
                if len(post_frontier) >= 2:
                    self._try_merges(rnum, post_frontier, round_rec)

            self.state["rounds"].append(round_rec)
            self._save_state()
            self.write_report()

        best_sha = max(
            self.state["scores"],
            key=lambda s: (sum(self.state["scores"][s].values()), self.state["pass_counts"].get(s, 0)),
        )
        self.state["best"] = best_sha
        self.state["final_frontier"] = frontier(self.state["scores"])
        self._save_state()

        if run_heldout and best_sha != self.repo.base:
            available_heldout = []
            for tid in self.heldout_tasks:
                try:
                    castle_run.resolve_attempts([tid])
                    available_heldout.append(tid)
                except FileNotFoundError:
                    continue
            if available_heldout:
                print(
                    f"\n=== Held-Out Generalization Evaluation ({available_heldout}) ===",
                    flush=True,
                )
                base_ho, base_ho_prof, _ = self.evaluate_tasks(
                    self.repo.base, available_heldout, label="HELDOUT-BASE"
                )
                best_ho, best_ho_prof, _ = self.evaluate_tasks(
                    best_sha, available_heldout, label=f"HELDOUT-{best_sha[:8]}"
                )
                self.state["heldout"] = {
                    "tasks": available_heldout,
                    "base": summarize_cohort(base_ho),
                    "best": summarize_cohort(best_ho),
                    "base_rows": base_ho,
                    "best_rows": best_ho,
                }
                self._save_state()

        self.write_report()
        return self.state

    def _try_merges(self, round_num: int, parents: list[str], round_rec: dict[str, Any]) -> None:
        merges_attempted = []
        for i, a in enumerate(parents):
            for b in parents[i + 1 :]:
                if merge_inputs(self.repo, a, b, self.state["scores"]) is None:
                    continue
                res = merge_candidate(
                    self.repo, a, b, self.state["scores"], canonical([round_num, a, b])
                )
                if res is None:
                    continue
                merged_cand, prov = res
                sha = self.repo.commit(a, merged_cand, second_parent=b)
                if sha in (a, b) or sha in self.state["scores"]:
                    continue
                self.score_full_suite(sha, label=f"R{round_num}-MERGE-{sha[:8]}")
                merges_attempted.append({"parents": [a, b], "revision": sha, **prov})
                if len(merges_attempted) >= 2:
                    break
        if merges_attempted:
            round_rec["merges"] = merges_attempted

    def write_report(self) -> Path:
        lines = [
            "# Castle GEPA v2 Evolution Report",
            "",
            f"- Mode: `{self.mode}` — {self.mode_cfg['label']}",
            f"- Actor backend: `{self.backend_name}` (`{self.actor_model}`)",
            f"- Author model: `{self.author_model}` (Bubblewrap-jailed sandbox)",
            f"- Devices: `{', '.join(self.devices)}` (native `ModelPool` + `ActivePathControl` GPU batching)",
            f"- Base revision: `{self.repo.base[:12]}`",
            "",
            "## Scored Candidates (9-Task Suite)",
            "",
            "| Revision | Passed | Mean Partial Score | Parts Correct | Actor Tokens (In/Out) | Mean Wall |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for sha, task_scores in self.state["scores"].items():
            rows, _, _ = self.evaluate_tasks(sha, self.tasks)
            s = summarize_cohort(rows)
            tag = " (base)" if sha == self.repo.base else ""
            lines.append(
                f"| `{sha[:12]}`{tag} | **{s['passed']}/{s['episodes']}** "
                f"| **{s['mean_score']:.3f}** | {s['parts_correct']}/{s['parts_total']} "
                f"({100 * s['part_accuracy']:.1f}%) "
                f"| {s['total_input_tokens'] // 1000}k / {s['total_output_tokens'] // 1000}k "
                f"| {s['mean_wall_s']:.1f}s |"
            )
        for r in self.state["rounds"]:
            rev = r.get("revision") or "none"
            lines.extend(
                [
                    "",
                    f"## Round {r['round']} (`{rev[:12]}` — {r.get('status')})",
                    f"- Parent: `{r['parent'][:12]}` | Minibatch: `{', '.join(r['minibatch'])}`",
                    f"- Minibatch score: `{r.get('parent_minibatch_mean')}` → `{r.get('child_minibatch_mean')}`",
                    f"- Hypothesis: {(r.get('proposal') or {}).get('hypothesis', '')}",
                    f"- Changes: {(r.get('proposal') or {}).get('changes_summary', '')}",
                ]
            )
            if rev != "none" and rev != self.repo.base:
                stat = self.repo.git("diff", "--stat", r["parent"], rev, "--", "evolved")
                if stat:
                    lines.extend(["", "```text", stat, "```"])
        if "heldout" in self.state:
            ho = self.state["heldout"]
            lines.extend(
                [
                    "",
                    f"## Held-Out Generalization ({', '.join(ho['tasks'])})",
                    f"- Base: **{ho['base']['passed']}/{ho['base']['episodes']}** passed, "
                    f"mean score **{ho['base']['mean_score']:.3f}**, "
                    f"parts **{ho['base']['parts_correct']}/{ho['base']['parts_total']}**",
                    f"- Evolved (`{self.state['best'][:12]}`): **{ho['best']['passed']}/{ho['best']['episodes']}** passed, "
                    f"mean score **{ho['best']['mean_score']:.3f}**, "
                    f"parts **{ho['best']['parts_correct']}/{ho['best']['parts_total']}**",
                ]
            )
        report_path = self.out_dir / "REPORT.md"
        report_path.write_text("\n".join(lines) + "\n")
        return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=sorted(MODE_CONFIGS), default="full")
    parser.add_argument("--import-base", type=Path, default=None)
    parser.add_argument(
        "--backend", choices=["claude-sdk", "sail", "scripted"], default="claude-sdk"
    )
    parser.add_argument("--actor-model", default="claude-haiku-4-5")
    parser.add_argument("--author-model", default="claude-opus-5-5")
    parser.add_argument("--devices", default="cuda:1")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--tasks", default=DEFAULT_TASKS)
    parser.add_argument("--heldout-tasks", default=",".join(HELDOUT_SAMPLE))
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-total-tokens", type=int, default=2_000_000)
    parser.add_argument("--max-wall-s", type=float, default=2400.0)
    parser.add_argument("--author-max-turns", type=int, default=65)
    parser.add_argument("--no-heldout", action="store_true")
    args = parser.parse_args()

    study = GepaV2Study(
        args.out,
        mode=args.mode,
        backend_name=args.backend,
        actor_model=args.actor_model,
        author_model=args.author_model,
        devices=[d.strip() for d in args.devices.split(",") if d.strip()],
        budgets=Budgets(
            max_turns=args.max_turns,
            max_total_tokens=args.max_total_tokens,
            max_sim_steps=1_000_000,
            max_wall_s=args.max_wall_s,
        ),
        tasks=[t.strip() for t in args.tasks.split(",") if t.strip()],
        heldout_tasks=[t.strip() for t in args.heldout_tasks.split(",") if t.strip()],
        import_base=args.import_base,
    )
    study.run_evolution(
        rounds=args.rounds,
        author_max_turns=args.author_max_turns,
        run_heldout=not args.no_heldout,
    )


if __name__ == "__main__":
    main()
