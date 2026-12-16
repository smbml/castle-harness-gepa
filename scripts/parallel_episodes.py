"""Schedule independent paper-protocol Castle episodes on one physical GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
from urllib.error import HTTPError

from castle_harness.evolution import read, save
from castle_harness.frontier import TASKS, run_search
from castle_harness.paper_study import (
    ORDERS,
    PAPER_BUDGETS,
    Study,
    read_case,
    runtime_hashes,
)
from castle_harness.pilot_gpu import run_on_gpu
from castle_harness.sail import CACHED, INPUT, MAX_OUTPUT, OUTPUT, SailBackend


from scripts.sail_activity import confirmed_failure


class NoGeneration(RuntimeError):
    """SAIL confirmed a terminal request produced and billed zero tokens."""


def bounded(items, workers, operation):
    """Finish every independent episode before returning or propagating a failure."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(operation, item) for item in items]
    return [future.result() for future in futures]


def unscored(case, revision, orders):
    return [
        (order, task)
        for order, tasks in orders.items()
        for task in tasks
        if not (case(revision, order, task) / "receipt.json").is_file()
    ]


class RecordedBackend(SailBackend):
    """Retain the exact body and returned usage while a reservation is open."""

    def __init__(self, ledger, directory, *, submit=None):
        super().__init__(ledger, final=True, timeout=600)
        self.directory = directory / "inflight"
        self.directory.mkdir(mode=0o700, exist_ok=True)
        self.submit = submit or self._submit
        self.confirm_failure = confirmed_failure
        self.transport = self.record_submit
        self.current = None

    def record_submit(self, body, key):
        self.current = key
        started = time.time()
        save(self.directory / (key + ".json"), dict(created=started, body=body))
        try:
            result = self.submit(body, key)
        except HTTPError as error:
            ended = time.time()
            if error.code not in (500, 502, 504):
                raise
            save(
                self.directory / (key + ".error"),
                dict(http_status=error.code, observed_at=ended),
            )
            result = self.recover_turn(body, key, started, ended, error.code)
        save(self.directory / (key + ".usage"), result["usage"])
        return result

    def settle_failed_turn(self, key, proof):
        usage = dict(
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            response_id=proof["response_id"],
            status="failed",
            source="SAIL /v2/usage/tasks",
        )
        with self.ledger.db:
            self.ledger.db.execute(
                "CREATE TABLE IF NOT EXISTS failed_activity(response_id TEXT PRIMARY KEY, request_id TEXT UNIQUE)"
            )
            self.ledger.db.execute(
                "INSERT INTO failed_activity VALUES (?,?)",
                (proof["response_id"], key),
            )
            self.ledger.db.execute(
                "UPDATE requests SET status='settled',cost=0,usage=? WHERE id=? AND status='uncertain'",
                (json.dumps(usage), key),
            )
        save(
            self.directory.parent / "reconciliation" / (key + ".json"),
            dict(request_id=key, cost_nusd=0, usage=usage, provider_record=proof),
        )

    def recover_turn(self, body, key, started, ended, code):
        for delay in (0, 3, 12, 30):
            if delay:
                time.sleep(delay)
            proof = self.confirm_failure(started, ended)
            if proof is not None:
                self.settle_failed_turn(key, proof)
                raise NoGeneration(f"SAIL confirmed a zero-token failure for request {key}")
            try:
                return self.submit(body, key)
            except HTTPError as replay_error:
                code = replay_error.code
                if code not in (500, 502, 504):
                    break
        raise RuntimeError(f"Original SAIL call uncertain after replay HTTP {code}")

    def respond(self, messages, tools):
        max_retries = 2
        for retry in range(max_retries + 1):
            try:
                return super().respond(messages, tools)
            except NoGeneration:
                if retry == max_retries:
                    raise
            finally:
                if self.current:
                    status = self.ledger.db.execute(
                        "SELECT status FROM requests WHERE id=?", (self.current,)
                    ).fetchone()[0]
                    if status != "uncertain":
                        for suffix in (".json", ".usage", ".error"):
                            (self.directory / (self.current + suffix)).unlink(
                                missing_ok=True
                            )
                    self.current = None


def recover(ledger, directory, submit):
    """Run only after every worker has exited and the controller holds the lease."""
    for (key,) in ledger.db.execute(
        "SELECT id FROM requests WHERE status='uncertain'"
    ).fetchall():
        path = directory / "inflight" / (key + ".json")
        saved = path.with_suffix(".usage")
        if saved.is_file():
            usage = read(saved)
        else:
            record = read(path)
            if not 0 <= time.time() - record["created"] < 23 * 3600:
                raise RuntimeError(f"replay outside SAIL idempotency window for {key}")
            usage = submit(record["body"], key)["usage"]
            save(saved, usage)
        inputs, outputs = usage["prompt_tokens"], usage["completion_tokens"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        if not (0 <= cached <= inputs <= 1048576 and 0 <= outputs <= MAX_OUTPUT):
            raise ValueError(f"SAIL usage exceeds reservation for {key}")
        cost = (inputs - cached) * INPUT + cached * CACHED + outputs * OUTPUT
        save(
            directory / "reconciliation" / (key + ".json"),
            dict(request_id=key, cost_nusd=cost, usage=usage),
        )
        ledger.finish(key, "settled", cost, usage)
        path.unlink(missing_ok=True)
        saved.unlink(missing_ok=True)
        path.with_suffix(".error").unlink(missing_ok=True)
        print(f"Recovered original SAIL request {key}, {cost} nanodollars", flush=True)


def observe_gpu(directory, stop):
    """Sample GPU 0 without holding a CUDA context or accessing model inputs."""
    path = directory / "gpu-samples.jsonl"
    own_cgroup = Path("/proc/self/cgroup").read_text()
    while not stop.is_set():
        try:

            def query(fields):
                return subprocess.check_output(
                    ["nvidia-smi", "-i", "0", fields, "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                ).strip()

            total, used, utilization = map(
                int,
                query("--query-gpu=memory.total,memory.used,utilization.gpu").split(
                    ", "
                ),
            )
            processes = {}
            for line in query("--query-compute-apps=pid,used_memory").splitlines():
                pid, memory = line.split(", ")
                proc = Path("/proc") / pid
                try:
                    processes[pid] = dict(
                        mib=int(memory),
                        group=os.getpgid(int(pid)),
                        uid=proc.stat().st_uid,
                        name=(proc / "comm").read_text().strip(),
                        study=(proc / "cgroup").read_text() == own_cgroup,
                    )
                except (ProcessLookupError, FileNotFoundError):
                    continue
            record = dict(
                time=time.time(),
                total=total,
                used=used,
                utilization=utilization,
                processes=processes,
            )
            with path.open("a") as stream:
                print(json.dumps(record), file=stream)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"GPU observation unavailable: {error}", flush=True)
        stop.wait(2)


def pool_width(directory, requested):
    """Use the two-worker measurement with a 2x margin and 20% spare VRAM."""
    path = directory / "gpu-samples.jsonl"
    if not path.exists():
        return min(2, requested)
    peak, capacity = 0, 0
    with path.open() as stream:
        for line in stream:
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue
            capacity = sample["total"]
            peak = max(
                peak, *(p["mib"] for p in sample["processes"].values() if p["study"]), 0
            )
    if not peak:
        return min(2, requested)
    return min(requested, max(1, int(0.8 * capacity / (2 * peak))))


def cohort_width(directory, revision, default):
    """Apply a round-specific capacity only after GEPA has recorded the proposal."""
    settings = directory / "round-workers.json"
    state = directory / "search.json"
    if not settings.exists() or not state.exists():
        return default
    overrides = read(settings)
    for record in read(state)["rounds"]:
        width = overrides.get(str(record["number"]))
        if width is None or not any(
            p.get("revision") == revision for p in record["proposals"]
        ):
            continue
        if type(width) is not int or not 1 <= width <= 2 * len(TASKS):
            raise ValueError("round worker count exceeds the two-order evaluation")
        return pool_width(directory, width)
    return default


class ParallelStudy(Study):
    def backend(self):
        if self.manifest["backend"] != "sail":
            raise ValueError(
                "parallel study supports the authorized SAIL campaign only"
            )
        return RecordedBackend(self.ledger, self.directory)

    def orders(self):
        return {order: ORDERS[order] for order in self.manifest["order_seeds"]}

    def cases(self, sha):
        return unscored(self.case, sha, self.orders())

    def reconcile(self):
        recover(
            self.ledger, self.directory, SailBackend(self.ledger, timeout=120)._submit
        )

    def command(self, action, sha, *args):
        return [
            sys.executable,
            "-m",
            "scripts.parallel_episodes",
            action,
            "--run",
            str(self.directory),
            "--revision",
            sha,
            *args,
        ]

    def episode(self, sha, cell):
        order, task = cell
        logdir = self.directory / "worker-logs" / sha / str(order)
        logdir.mkdir(parents=True, exist_ok=True)
        # Preserve operational failures independently of physical scores.
        for retry in range(3):
            path = logdir / f"{task}-{time.time_ns()}.log"
            with path.open("w") as output:
                result = subprocess.run(
                    self.command("episode", sha, "--order", str(order), "--task", task),
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=PAPER_BUDGETS.max_wall_s + 300,
                )
            if result.returncode == 0:
                return
            tail = path.read_text(errors="replace")[-3500:]
            print(f"Unscored {order}/{task}: {tail[-450:]}", flush=True)
            if not any(
                message in tail
                for message in (
                    "JSONDecodeError",
                    "SAIL refused request (HTTP 429)",
                    "SAIL refused request (HTTP 503)",
                )
            ):
                break
            if retry < 2:
                time.sleep(3 * (retry + 1))
        raise RuntimeError(f"unscored episode {order}/{task}; see {path}")

    def cohort(self, sha, workers, limit):
        # All child simulators inherit this process group. One GPU lease counts
        # elapsed time once and observes all cohort children as the same job.
        cells = self.cases(sha)
        if limit:
            cells = cells[:limit]
        workers = cohort_width(self.directory, sha, workers)
        save(
            self.directory / "launchers" / f"cohort-{time.time_ns()}.json",
            dict(revision=sha, workers=workers, cells=len(cells), started=time.time()),
        )
        print(
            f"Dispatch {len(cells)} cells for {sha[:10]} with {workers} workers",
            flush=True,
        )
        bounded(cells, workers, lambda cell: self.episode(sha, cell))

    def dispatch(self, sha, workers, limit=0):
        recovery_attempts = 0
        while self.cases(sha):
            self.reconcile()
            try:
                run_on_gpu(
                    self.directory,
                    self.command(
                        "cohort", sha, "--workers", str(workers), "--limit", str(limit)
                    ),
                    final=True,
                    timeout=48 * 3600,
                )
                return
            except subprocess.CalledProcessError:
                if (
                    not self.ledger.summary()["uncertain_calls"]
                    or recovery_attempts >= 2
                ):
                    raise
                recovery_attempts += 1
                print(
                    "Cohort ended with an unresolved SAIL call. Recovering the original request.",
                    flush=True,
                )
                continue
            except RuntimeError as error:
                if str(error) != "another job started on GPU 0":
                    raise
                print(
                    "External GPU process detected; releasing GPU and reconciling.",
                    flush=True,
                )
            time.sleep(5)

    def measure(self, sha):
        self.dispatch(sha, self.workers)
        totals = dict.fromkeys(TASKS, 0)
        for order, tasks in self.orders().items():
            for task in tasks:
                row = read_case(
                    self.case(sha, order, task), self.identity(sha, order, task)
                )
                totals[task] += int(row["passed"])
        return {task: count / len(self.orders()) for task, count in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "cohort", "episode"])
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--order", type=int)
    parser.add_argument("--task")
    parser.add_argument(
        "--workers", type=int, choices=range(1, 2 * len(TASKS) + 1), default=6
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    study = ParallelStudy(args.run)
    if runtime_hashes() != study.manifest["source_hashes"]:
        raise ValueError("frozen episode runtime changed")
    if args.action == "episode":
        study.worker(args.revision, args.order, args.task)
    elif args.action == "cohort":
        if not os.environ.get("CASTLE_PILOT_GPU_UUID"):
            raise RuntimeError("GPU 0 lease required")
        study.cohort(args.revision, args.workers, args.limit)
    else:
        with (study.directory / "study.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stop = threading.Event()
            observer = threading.Thread(
                target=observe_gpu, args=(study.directory, stop), daemon=True
            )
            observer.start()
            study.reconcile()
            stamp = study.directory / "parallel-smoke.json"
            if not stamp.exists():
                before = study.cases(study.repo.base)
                study.dispatch(study.repo.base, 2, limit=2)
                tested = [
                    cell for cell in before if cell not in study.cases(study.repo.base)
                ]
                for order, task in tested:
                    read_case(
                        study.case(study.repo.base, order, task),
                        study.identity(study.repo.base, order, task),
                    )
                save(stamp, dict(cells=tested, workers=2))
            study.workers = pool_width(study.directory, args.workers)
            print(
                f"Using {study.workers} workers after the GPU memory probe", flush=True
            )
            run_search(
                study.directory,
                study.repo,
                study.measure,
                study.reflect,
                rounds=study.manifest["rounds"],
                merge_limit=study.manifest["merge_limit"],
            )


if __name__ == "__main__":
    main()
