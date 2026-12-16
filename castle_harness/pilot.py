"""Run the frozen 25-target SAIL/GEPA experiment on physical GPU zero."""

import argparse
import fcntl
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import run
from castle_harness.agent import Budgets, run_episode
from castle_harness.candidates import Candidate, CandidateRepo, canonical
from castle_harness.continual import episode_digest
from castle_harness.env import CastleEnv
from castle_harness.evolution import TEST, TRAIN, VALIDATION, evolve, read, save
from castle_harness.pilot_gpu import run_on_gpu
from castle_harness.sail import Ledger, MODEL, SailBackend

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = "campaign-tasks-20261011"
INDEX_HASH = "a55315cd6e5fe1fb1d6930a3436b42af39c168aa02ef97ad065e95a302cdb43b"
REVISION = "0bf9ccdd51861eac5112280c6bbb601fdc3ca98c"
LIMITS = Budgets(96, 1_000_000, 200_000, 3600)
PROPOSER = """Improve the reusable harness of a Castle robot-building agent.
The actor sees three orthographic drawings and part sizes. It can call one
physical move per turn. Its Python tools see task.json, state.json, memory/
and target_top.png, target_front.png, target_side.png, with Pillow and NumPy.
Infer a reusable intervention from the five development episodes. You may
create, change or remove skills and tools. Return a single JSON object with
the complete new bundles, e.g. {"skills":{"placement.md":"..."},
"tools":{"measure":{"description":"...", "parameters":{"type":"object",
"properties":{}}, "code":"def run(args):\\n    return {...}"}}}.
Write compact working Python and concise instructions explaining when to call
each tool. Do not embed solutions, target IDs or per-task answers. Each
tool must return a JSON value. Keep the full response within 4096 tokens."""


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_targets(data_root, task_ids):
    receipt = read(data_root / "DATASET_MANIFEST.json")
    index = data_root / CAMPAIGN / "index.json"
    if receipt["revision"] != REVISION or file_hash(index) != INDEX_HASH:
        raise ValueError("Castle dataset pin differs")
    rows = read(index)["demonstrations"]
    targets = {}
    for task in task_ids:
        row = next(row for row in rows if row["target_id"] == task)
        attempt = row["attempt_directory"]
        if (
            receipt["tasks"][task] != attempt
            or receipt["task_campaigns"][task] != CAMPAIGN
        ):
            raise ValueError("attempt differs from pinned first demonstration")
        prefix = CAMPAIGN + "/" + attempt + "/"
        assets = {
            name: entry["sha256"]
            for name, entry in receipt["files"].items()
            if name.startswith(prefix)
        }
        if len(assets) < 3 or any(
            file_hash(data_root / name) != sha for name, sha in assets.items()
        ):
            raise ValueError("attempt asset verification failed")
        targets[task] = dict(
            attempt=attempt,
            fingerprint=row["fingerprint"],
            parts=row["parts"],
            files=assets,
        )
    if len({v["fingerprint"] for v in targets.values()}) != len(task_ids):
        raise ValueError("task fingerprint overlap")
    return targets


def freeze_manifest(data_root, base):
    targets = verified_targets(data_root, TRAIN + VALIDATION + TEST)
    return dict(
        base=base,
        model=MODEL,
        service_tier="asap",
        temperature=0,
        reasoning_effort="none",
        output_limit=4096,
        budgets=vars(LIMITS),
        revision=REVISION,
        index_sha256=INDEX_HASH,
        train=TRAIN,
        validation=VALIDATION,
        test=TEST,
        targets=targets,
        physical_gpu=0,
        sail_usd=20,
        sail_calls=6500,
        gpu_hours=48,
        download_limit_gib=2,
        bootstrap_prompt=file_hash(ROOT / "prompts/system_image.txt"),
        lock_sha256=file_hash(ROOT / "pixi.lock"),
        source_hashes={
            str(path.relative_to(ROOT)): file_hash(path)
            for path in [ROOT / "run.py", *sorted((ROOT / "castle_harness").glob("*.py"))]
            if path.name != "report.py"
        },
    )


def load_episode(directory, identity):
    receipt = read(directory / "receipt.json")
    if receipt["identity"] != identity:
        raise ValueError("episode identity mismatch")
    log = directory / "episode.jsonl"
    if file_hash(log) != receipt["trace_sha256"]:
        raise ValueError("episode trace mismatch")
    return receipt["row"], episode_digest(log)


class Study:
    def __init__(self, directory):
        self.dir = Path(directory).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.repo = CandidateRepo(self.dir / "git", bootstrap=ROOT)
        self.ledger = Ledger(self.dir / "sail.sqlite", 20, 6500)
        self.manifest = self.dir / "manifest.json"

    def prepare(self):
        if self.ledger.summary()["uncertain_calls"]:
            raise RuntimeError("unsettled SAIL submissions require reconciliation")
        manifest = freeze_manifest(run.CASTLE_ROOT, self.repo.base)
        if self.manifest.exists() and read(self.manifest) != manifest:
            raise ValueError("study manifest differs on resume")
        save(self.manifest, manifest)

    def backend(self, final=False):
        return SailBackend(
            self.ledger, final=final, reserve_calls=3000, reserve_dollars=8, timeout=600
        )

    def identity(self, sha, task):
        return {"commit": sha, "target": task, "config": file_hash(self.manifest)}

    def case_dir(self, sha, task):
        return self.dir / "episodes" / sha / task

    def verify_case(self, sha, task):
        if task in TEST:
            frozen = read(self.dir / "checkpoints.json")
            if sha not in [frozen["base"]] + [
                row["selected"] for row in frozen["rounds"]
            ]:
                raise ValueError("test requires a frozen checkpoint")
        elif task not in TRAIN + VALIDATION:
            raise ValueError("task is outside the study")
        if len(sha) != 40 or any(c not in "abcdef0123456789" for c in sha):
            raise ValueError("invalid commit id")

    def evaluate(self, sha, task):
        self.verify_case(sha, task)
        dest = self.case_dir(sha, task)
        if not (dest / "receipt.json").exists():
            if self.ledger.summary()["uncertain_calls"]:
                raise RuntimeError("unsettled SAIL submission requires reconciliation")
            argv = [
                sys.executable,
                "-m",
                "castle_harness.pilot",
                "episode",
                "--run",
                str(self.dir),
                "--commit",
                sha,
                "--task",
                task,
            ]
            run_on_gpu(self.dir, argv, final=task in TEST, timeout=3710)
        return load_episode(dest, self.identity(sha, task))

    def worker(self, sha, task):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible.startswith("GPU-") or visible != os.environ.get(
            "CASTLE_PILOT_GPU_UUID"
        ):
            raise RuntimeError("start an episode through the GPU admission controller")
        self.verify_case(sha, task)
        dest = self.case_dir(sha, task)
        if dest.exists():
            load_episode(dest, self.identity(sha, task))
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        working = Path(tempfile.mkdtemp(prefix=task + "-attempt-", dir=dest.parent))
        attempt = (
            run.CASTLE_ROOT / CAMPAIGN / read(self.manifest)["targets"][task]["attempt"]
        )
        env = CastleEnv(attempt, "cuda:0", target_mode="image")
        env.render_target_images(working / "images")
        episode = run_episode(
            env,
            self.backend(task in TEST),
            working / "memory",
            LIMITS,
            working / "episode.jsonl",
            ROOT / "prompts/system_image.txt",
            candidate=self.repo.load(sha),
        )
        row = run.result_row(
            task, env.active_part_count, 0, "wipe", "sail", MODEL, episode
        )
        if row["failure_category"] == "sim_fatal" or any(
            x.startswith("checker_error:") for x in row["failing_checks"]
        ):
            raise RuntimeError("simulator/checker failed; episode remains incomplete")
        save(
            working / "receipt.json",
            {
                "identity": self.identity(sha, task),
                "row": row,
                "trace_sha256": file_hash(working / "episode.jsonl"),
            },
        )
        os.rename(working, dest)
        print(
            f"{task} {sha[:8]} passed={row['passed']} parts={row['parts_correct']}/{row['parts']}",
            flush=True,
        )

    def reflect(self, parent, examples):
        feedback = []
        for example in examples:
            row = example["outcome"]
            feedback.append(
                {
                    "parts": row["parts"],
                    "passed": row["passed"],
                    "parts_correct": row["parts_correct"],
                    "diagnostics": row["per_part_errors"],
                    "actions": example["actions"],
                }
            )
        payload = canonical(
            {
                "parent": {"skills": parent.skills, "tools": parent.tools},
                "evidence": feedback,
            }
        )
        request_hash = hashlib.sha256(payload.encode()).hexdigest()
        path = self.dir / "reflections" / (request_hash + ".json")
        if not path.exists():
            turn, usage = self.backend().respond(
                [
                    {"role": "system", "content": PROPOSER},
                    {"role": "user", "content": payload},
                ],
                [],
            )
            save(path, {"content": turn["content"], "usage": usage})
        reply = read(path)["content"].strip()
        if reply.startswith("```") and reply.endswith("```"):
            reply = reply.split("\n", 1)[1].rsplit("```", 1)[0]
        return Candidate(**json.loads(reply))

    def run(self, smoke=False):
        self.prepare()
        self.evaluate(self.repo.base, TRAIN[0])
        if smoke:
            return
        rounds = evolve(self.dir, self.repo, self.evaluate, self.reflect)
        arms = [self.repo.base] + [record["selected"] for record in rounds]
        for index, task in enumerate(TEST):
            rotated = arms[index % 3 :] + arms[: index % 3]
            for sha in dict.fromkeys(rotated):
                self.evaluate(sha, task)
        save(
            self.dir / "complete.json",
            {"checkpoints": arms, "targets": TEST, "billing": self.ledger.summary()},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "run", "episode"))
    parser.add_argument("--run", type=Path, default=ROOT / "runs/gepa-pilot")
    parser.add_argument("--commit")
    parser.add_argument("--task")
    args = parser.parse_args()
    study = Study(args.run)
    if args.action == "episode":
        study.worker(args.commit, args.task)
    else:
        with (study.dir / "study.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            study.run(smoke=args.action == "smoke")


if __name__ == "__main__":
    main()
