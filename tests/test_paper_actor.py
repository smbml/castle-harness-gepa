import hashlib
from pathlib import Path
import subprocess

import pytest

from castle_harness.agent import Budgets, run_episode
from castle_harness.candidates import Candidate
from castle_harness.tools import ToolDispatcher
from test_harness import FakeEnv

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "4c6e4f0611ac98c9e83491db652c96a68c028af8"
UPSTREAM_SHA256 = {
    "prompts/paper_image.txt": (
        "prompts/system_image.txt",
        "bff81663d571bf406ae1037b9ef480e071c971a57ed1cf09b44b8f46ceff6fa0",
    ),
    "castle_harness/env.py": (
        "castle_harness/env.py",
        "1df283d122d0e39e7206a09e1bc76d86bb4be196f2e61ef88fea33e2c88c5a32",
    ),
}


def _has_upstream_commit() -> bool:
    return (
        subprocess.run(
            ["git", "-C", ROOT, "cat-file", "-e", f"{UPSTREAM}^{{commit}}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


def test_paper_control_pins_starting_prompt_and_physical_grader():
    has_commit = _has_upstream_commit()
    for local, (upstream, expected_sha256) in UPSTREAM_SHA256.items():
        actual = (ROOT / local).read_bytes()
        assert hashlib.sha256(actual).hexdigest() == expected_sha256
        if has_commit:
            expected = subprocess.check_output(
                ["git", "-C", ROOT, "show", f"{UPSTREAM}:{upstream}"]
            )
            assert actual == expected


def test_orchestration_goes_through_physical_grader(tmp_path):
    class Backend:
        def respond(self, *args):
            raise AssertionError("the hook requested a tool directly")

    actor = Candidate(
        {},
        {},
        prompt="Test prompt",
        orchestration="def run(args):\n    return {'tool':'submit','arguments':{}}",
    )
    row = run_episode(
        FakeEnv(),
        Backend(),
        tmp_path / "memory",
        Budgets(max_turns=1),
        tmp_path / "episode.jsonl",
        ROOT / "prompts/paper_image.txt",
        candidate=actor,
        paper_protocol=True,
    )
    assert row["passed"] is False
    assert row["turns"] == 1 and row["n_tool_calls"] == 1
    assert "Test prompt" in (tmp_path / "episode.jsonl").read_text()


def test_paper_builtin_python_has_upstream_scratch_inputs(tmp_path):
    env = FakeEnv()
    image = tmp_path / "target.png"
    image.write_bytes(b"fixture")
    env.target_image_paths = {"top": image}
    dispatcher = ToolDispatcher(
        env, tmp_path / "memory", tmp_path / "scratch", paper_protocol=True
    )
    result = dispatcher.dispatch(
        "run_python", {"code": "import os; print(sorted(os.listdir('.')))"}
    )
    assert result["returncode"] == 0
    assert "target_top.png" not in result["stdout"]
    assert all(
        name in result["stdout"] for name in ("task.json", "state.json", "memory")
    )


def test_actor_messages_and_tools_match_upstream_on_recorded_actions(tmp_path):
    """Exercise both runners with identical model calls and physical responses."""
    import json
    import sys

    if not _has_upstream_commit():
        pytest.skip(f"Upstream commit {UPSTREAM[:8]} is not present in squashed history")

    original = tmp_path / "upstream"
    files = subprocess.check_output(
        [
            "git",
            "-C",
            ROOT,
            "ls-tree",
            "-r",
            "--name-only",
            UPSTREAM,
            "--",
            "castle_harness",
        ],
        text=True,
    ).splitlines()
    for name in [*files, "prompts/system_image.txt"]:
        destination = original / name
        destination.parent.mkdir(exist_ok=True, parents=True)
        destination.write_bytes(
            subprocess.check_output(["git", "-C", ROOT, "show", f"{UPSTREAM}:{name}"])
        )
    program = """
import hashlib, json, sys
from pathlib import Path
root, dest, prompt = map(Path, sys.argv[1:])
sys.path.insert(0, str(root))
from castle_harness.agent import Budgets, run_episode
dest.mkdir()
image = dest / "top.png"
image.write_bytes(b"fixture drawing")
class Scene:
    target_mode = "image"
    target_image_paths = {"top":image}
    sim_steps = 0
    def task_spec(self): return {"parts":[{"index":0}],"images":["top"]}
    def observe(self): return {"parts":[],"sim_steps":self.sim_steps}
    def move_part(self,**kwargs):
        self.sim_steps += 7
        return {"ok":True}
    def check(self): return {"passed":True,"parts_correct":1}
class Replay:
    supports_images = True
    def __init__(self): self.history = []
    def respond(self, messages, tools):
        safe = json.loads(json.dumps(messages))
        for msg in safe:
            if isinstance(msg["content"],list):
                for part in msg["content"]:
                    if part["type"] == "image_url":
                        path = Path(part["image_url"]["url"])
                        part["image_url"]["url"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.history.append([safe,tools])
        calls = [("get_task",{}),("observe",{}),
                 ("run_python",{"code":"import os; print(sorted(os.listdir('.')))"}),
                 ("move_part",{"part":0,"x":0,"y":0,"z":0}),("submit",{})]
        name, args = calls[len(self.history)-1]
        return {"content":"","tool_calls":[{"name":name,"arguments":args,"id":str(len(self.history))}]},{"input_tokens":2,"output_tokens":1}
backend = Replay()
kwargs = {"paper_protocol":True} if prompt.name=="paper_image.txt" else {}
row=run_episode(Scene(),backend,dest/"memory",Budgets(),dest/"log",prompt,**kwargs)
row.pop("wall_s")
print(json.dumps({"requests":backend.history,"row":row}))
"""
    actual = []
    for root, name, prompt in [
        (original, "old", "system_image.txt"),
        (ROOT, "ours", "paper_image.txt"),
    ]:
        raw = subprocess.check_output(
            [
                sys.executable,
                "-c",
                program,
                root,
                tmp_path / name,
                root / "prompts" / prompt,
            ],
            cwd=tmp_path,
        )
        actual.append(json.loads(raw))
    assert actual[0] == actual[1]
