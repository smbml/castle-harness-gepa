"""GEPA's two textual components and the local Git history of valid proposals."""

import ast
import dataclasses
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


@dataclasses.dataclass
class Candidate:
    skills: dict
    tools: dict
    prompt: str = ""
    orchestration: str = ""

    def __post_init__(self):
        from castle_harness.tools import TOOL_SCHEMAS

        reserved = {tool["function"]["name"] for tool in TOOL_SCHEMAS}
        if not isinstance(self.skills, dict) or not isinstance(self.tools, dict):
            raise ValueError("expected skill and tool objects")
        if not isinstance(self.prompt, str) or not isinstance(self.orchestration, str):
            raise ValueError("actor modules must be strings")
        if self.orchestration:
            compile(self.orchestration, "orchestration.py", "exec")
        if len(canonical(dataclasses.asdict(self))) > 131072:
            raise ValueError("candidate exceeds 128 KiB")
        for name, text in self.skills.items():
            if not re.fullmatch(r"[a-z][a-z0-9_-]{0,48}\.md", name) or not isinstance(
                text, str
            ):
                raise ValueError("invalid skill")
        for name, tool in self.tools.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,48}", name) or name in reserved:
                raise ValueError("invalid or reserved tool name")
            if not isinstance(tool, dict) or set(tool) != {
                "description",
                "parameters",
                "code",
            }:
                raise ValueError("tool requires description, parameters and code")
            if (
                not isinstance(tool["description"], str)
                or tool["parameters"].get("type") != "object"
            ):
                raise ValueError("invalid tool schema")
            compile(tool["code"], name + ".py", "exec")

    def components(self):
        return {key: canonical(value) for key, value in dataclasses.asdict(self).items()
                if key in ("skills", "tools") or value}

    def admission_components(self):
        """Compare source-level actor changes before creating a revision."""
        def prose(text):
            return "\n".join(line.rstrip() for line in text.splitlines()).rstrip()

        tools = {
            name: {
                "description": prose(spec["description"]),
                "parameters": spec["parameters"],
                "code": ast.dump(ast.parse(spec["code"])),
            }
            for name, spec in self.tools.items()
        }
        return (
            prose(self.prompt) if self.prompt else None,
            {name: prose(text) for name, text in self.skills.items()},
            tools,
            ast.dump(ast.parse(self.orchestration)) if self.orchestration else None,
        )

    @classmethod
    def from_components(cls, components):
        return cls(**{key: json.loads(value) for key, value in components.items()})

    @classmethod
    def from_dir(cls, path):
        """Load a candidate from a plain directory containing actor/, tools/, skills/ (or evolved/)."""
        root = Path(path).resolve()
        if (root / "evolved").is_dir():
            root = root / "evolved"
        if not root.is_dir():
            raise FileNotFoundError(f"candidate directory does not exist: {root}")
        skills, tools = {}, {}
        prompt, orchestration = "", ""
        if (root / "skills").is_dir():
            for item in sorted((root / "skills").glob("*.md")):
                skills[item.name] = item.read_text()
        if (root / "actor" / "prompt.md").is_file():
            prompt = (root / "actor" / "prompt.md").read_text()
        if (root / "actor" / "orchestration.py").is_file():
            orchestration = (root / "actor" / "orchestration.py").read_text()
        if (root / "tools").is_dir():
            for item in sorted((root / "tools").iterdir()):
                if item.suffix == ".py":
                    tools.setdefault(item.stem, {})["code"] = item.read_text()
                elif item.suffix == ".json":
                    tools.setdefault(item.stem, {}).update(json.loads(item.read_text()))
        return cls(skills, tools, prompt, orchestration)

    def schemas(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": spec["description"],
                    "parameters": spec["parameters"],
                },
            }
            for name, spec in sorted(self.tools.items())
        ]

    def files(self):
        files = {f"skills/{name}": content for name, content in self.skills.items()}
        if self.prompt:
            files["actor/prompt.md"] = self.prompt
        if self.orchestration:
            files["actor/orchestration.py"] = self.orchestration
        for name, spec in self.tools.items():
            files[f"tools/{name}.py"] = spec["code"]
            files[f"tools/{name}.json"] = canonical(
                {k: spec[k] for k in ("description", "parameters")}
            )
        return files


class CandidateRepo:
    def __init__(self, path, bootstrap=None):
        self.path = Path(path).resolve()
        if not (self.path / ".git").is_dir():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if bootstrap:
                subprocess.run(
                    [
                        "git",
                        "clone",
                        "--quiet",
                        "--no-checkout",
                        "--local",
                        str(bootstrap),
                        str(self.path),
                    ],
                    check=True,
                )
            else:
                self.path.mkdir(exist_ok=True)
                self.git("init", "-q", "-b", "seed")
                self.git("commit", "--allow-empty", "-qm", "Empty candidate")
            self.git("update-ref", "refs/castle/base", self.git("rev-parse", "HEAD"))
        self.base = self.git("rev-parse", "refs/castle/base")

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", self.path, *args], text=True
        ).strip()

    def parent(self, sha):
        return self.git("rev-parse", sha + "^")

    def load(self, sha):
        skills, tools, actor = {}, {}, {}
        for path in self.git(
            "ls-tree", "-r", "--name-only", sha, "--", "evolved/"
        ).splitlines():
            content = subprocess.check_output(
                ["git", "-C", self.path, "show", f"{sha}:{path}"]
            ).decode()
            _, directory, filename = path.split("/")
            if directory == "actor" and filename in ("prompt.md", "orchestration.py"):
                actor[filename.split(".")[0]] = content
            elif directory == "skills":
                skills[filename] = content
            elif directory == "tools":
                stem, suffix = filename.rsplit(".", 1)
                spec = tools.setdefault(stem, {})
                spec.update(
                    {"code": content} if suffix == "py" else json.loads(content)
                )
            else:
                raise ValueError(f"unsupported candidate file {path}")
        return Candidate(skills, tools, **actor)

    def commit(self, parent, candidate, second_parent=None):
        components = candidate.admission_components()
        if self.load(parent).admission_components() == components:
            return parent
        if second_parent and self.load(second_parent).admission_components() == components:
            return second_parent
        digest = hashlib.sha256(canonical(candidate.components()).encode()).hexdigest()
        ref = "refs/castle/proposals/" + parent + "/" + digest
        if second_parent:
            ref += "/" + second_parent
        old = subprocess.run(
            ["git", "-C", self.path, "rev-parse", "--verify", ref],
            capture_output=True,
            text=True,
        )
        if old.returncode == 0:
            return old.stdout.strip()
        with tempfile.TemporaryDirectory(dir=self.path.parent) as temp:
            worktree = Path(temp) / "candidate"
            self.git("worktree", "add", "-q", "--detach", str(worktree), parent)
            try:
                if second_parent:
                    self.git("-C", str(worktree), "merge", "-q", "--no-ff",
                             "--no-commit", "-s", "ours", second_parent)
                files = candidate.files()
                root = worktree / "evolved"
                for name in self.load(parent).files().keys() - files.keys():
                    (root / name).unlink()
                for name, content in files.items():
                    dest = root / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(content)
                subprocess.run(
                    ["git", "-C", worktree, "add", "--", "evolved"], check=True
                )
                subprocess.run(
                    [
                        "git",
                        "-C",
                        worktree,
                        "commit",
                        "-qm",
                        "Evolve Castle skills and tools",
                    ],
                    check=True,
                )
                sha = subprocess.check_output(
                    ["git", "-C", worktree, "rev-parse", "HEAD"], text=True
                ).strip()
                self.git("update-ref", ref, sha)
                return sha
            finally:
                self.git("worktree", "remove", str(worktree))
