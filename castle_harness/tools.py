"""Agent tool schemas, safe memory access, and dispatch."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path, PurePosixPath
from typing import Any

from castle_harness.isolated_python import execute

MAX_MEMORY_BYTES = 64 * 1024


def _function(name: str, description: str, properties=None, required=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS = [
    _function("get_task", "Get part sizes and final target poses."),
    _function("observe", "Observe the current scene state."),
    _function(
        "move_part",
        "Move one part to an upright target center.",
        {
            "part": {"type": "integer"},
            "x": {"type": "number"},
            "y": {"type": "number"},
            "z": {"type": "number"},
            "yaw_deg": {"type": "number", "default": 0.0},
        },
        ["part", "x", "y", "z"],
    ),
    _function("reset_scene", "Reset all parts to the parked start."),
    _function("submit", "Check the final construction and end the episode."),
    _function(
        "run_python",
        "Run Python for up to 60 seconds in the episode scratch directory.",
        {"code": {"type": "string"}},
        ["code"],
    ),
    _function("list_memory", "List persistent memory files."),
    _function(
        "read_memory",
        "Read one persistent memory file.",
        {"path": {"type": "string"}},
        ["path"],
    ),
    _function(
        "write_memory",
        "Write one persistent memory file, at most 64 KiB.",
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ["path", "content"],
    ),
]


IMAGE_GET_TASK_DESCRIPTION = (
    "Get part sizes and three target drawings (top, front, side). "
    "Target positions are not given."
)


def tool_schemas(target_mode: str = "positions") -> list[dict[str, Any]]:
    """Return tool schemas whose get_task description matches the target mode."""
    schemas = copy.deepcopy(TOOL_SCHEMAS)
    if target_mode == "image":
        for schema in schemas:
            if schema["function"]["name"] == "get_task":
                schema["function"]["description"] = IMAGE_GET_TASK_DESCRIPTION
    return schemas


class ToolDispatcher:
    """Bind tool calls to one environment and one isolated memory directory."""

    def __init__(self, env, memory_dir: str | Path, scratch_dir: str | Path,
                 candidate=None, paper_protocol=False, *,
                 evolved_drawings: bool = True,
                 allow_orchestration_tool_dispatch: bool = True,
                 run_python_drawings: bool | None = None):
        self.env = env
        self.candidate = candidate
        self.paper_protocol = paper_protocol
        self.evolved_drawings = evolved_drawings
        self.allow_orchestration_tool_dispatch = allow_orchestration_tool_dispatch
        self.run_python_drawings = (
            (not paper_protocol) if run_python_drawings is None else bool(run_python_drawings)
        )
        self.memory_dir = Path(memory_dir).resolve()
        self.scratch_dir = Path(scratch_dir).resolve()
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.terminated = False
        self.terminal_result = None
        self.n_calls = 0
        self._write_context(env.observe())

    def _write_context(self, state: dict[str, Any]) -> None:
        (self.scratch_dir / "task.json").write_text(
            json.dumps(self.env.task_spec(), indent=2) + "\n"
        )
        (self.scratch_dir / "state.json").write_text(json.dumps(state, indent=2) + "\n")
        link = self.scratch_dir / "memory"
        if link.is_symlink() or link.exists():
            if link.is_dir() and not link.is_symlink():
                shutil.rmtree(link)
            else:
                link.unlink()
        link.symlink_to(self.memory_dir, target_is_directory=True)

    def _memory_path(self, value: str) -> Path:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("memory path must be relative and may not contain '..'")
        resolved = (self.memory_dir / Path(*path.parts)).resolve()
        if resolved != self.memory_dir and self.memory_dir not in resolved.parents:
            raise ValueError("memory path escapes memory directory")
        return resolved

    def dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute one named tool call and return JSON-compatible data."""
        self.n_calls += 1
        if self.terminated:
            return {"ok": False, "error": "episode_terminated"}
        if name == "get_task":
            result = self.env.task_spec()
        elif name == "observe":
            result = self.env.observe()
        elif name == "move_part":
            result = self.env.move_part(**arguments)
        elif name == "reset_scene":
            result = self.env.reset()
        elif name == "submit":
            result = self.env.check()
            self.terminated = True
            self.terminal_result = result
        elif name == "run_python":
            result = self._run_python(arguments["code"], drawings=self.run_python_drawings)
        elif name == "list_memory":
            result = {
                "files": sorted(
                    str(path.relative_to(self.memory_dir))
                    for path in self.memory_dir.rglob("*")
                    if path.is_file()
                )
            }
        elif name == "read_memory":
            path = self._memory_path(arguments["path"])
            if path.stat().st_size > MAX_MEMORY_BYTES:
                raise ValueError("memory file exceeds 64 KiB")
            result = {"path": arguments["path"], "content": path.read_text()}
        elif name == "write_memory":
            content = arguments["content"]
            if len(content.encode()) > MAX_MEMORY_BYTES:
                raise ValueError("memory file exceeds 64 KiB")
            path = self._memory_path(arguments["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
            result = {"ok": True, "path": arguments["path"]}
        elif self.candidate and name in self.candidate.tools:
            output = self._run_python(
                self.candidate.tools[name]["code"],
                arguments,
                drawings=self.evolved_drawings,
            )
            if output["returncode"] != 0:
                result = output
            elif "result_error" in output:
                raise ValueError(output["result_error"])
            elif "result" in output:
                result = output["result"]
            else:
                result = json.loads(output["stdout"])
        else:
            raise ValueError(f"unknown tool: {name}")
        if name in {"observe", "move_part", "reset_scene"}:
            self._write_context(self.env.observe())
        return result

    def orchestration(self, turn, last_results):
        """Run the candidate decision hook in the same isolation as its tools."""
        result = self._run_python(
            self.candidate.orchestration,
            {"turn": turn, "last_results": last_results},
            drawings=self.evolved_drawings,
        )
        if result["returncode"] != 0:
            raise ValueError(result["stderr"] or "orchestration timed out")
        if "result_error" in result:
            raise ValueError(result["result_error"])
        decision = (
            result["result"] if "result" in result else json.loads(result["stdout"])
        )
        if decision is None:
            return None
        if isinstance(decision, dict) and set(decision) == {"instruction"}:
            if isinstance(decision["instruction"], str):
                return decision
        if (isinstance(decision, dict) and set(decision) == {"tool", "arguments"}
                and isinstance(decision["tool"], str)
                and isinstance(decision["arguments"], dict)):
            if not self.allow_orchestration_tool_dispatch:
                raise ValueError(
                    "direct tool dispatch from orchestration is disabled in this ablation"
                )
            return decision
        raise ValueError("orchestration must request a model turn or a tool call")

    def _run_python(self, code, arguments=None, *, drawings=True):
        return execute(code, self.scratch_dir, self.memory_dir,
                       getattr(self.env, "target_image_paths", {}) if drawings else {}, arguments)
