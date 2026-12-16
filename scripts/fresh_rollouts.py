"""Run a registered Castle cohort using the frozen physical actor and evaluator."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from castle_harness import agent, paper_study, sail
from castle_harness.candidates import CandidateRepo
from castle_harness.evolution import read, save
from castle_harness.paper_study import Study, file_hash, read_case, runtime_hashes
from castle_harness.pilot_gpu import run_on_gpu
from castle_harness.sail import Ledger
from castle_harness.tools import ToolDispatcher
from scripts.parallel_episodes import RecordedBackend

PILOTS = [(1, "U0002"), (0, "U0024")]
PILOT_PARENT = "4899bff849ff699b20d26b90be9f0bbe72395b22"
ADAPTER_SHA256 = file_hash(Path(__file__))
SERVICE_ERRORS = (
    "SAIL refused request (HTTP 429)",
    "SAIL refused request (HTTP 503)",
    "SAIL submission uncertain",
    "Original SAIL call uncertain",
    "SAIL confirmed a zero-token failure",
)


class InvalidArguments(dict):
    """Retain the original wire arguments for the trace and the next model turn."""


class PhysicalToolDispatcher(ToolDispatcher):
    def dispatch(self, name, arguments):
        if isinstance(arguments, InvalidArguments):
            self.n_calls += 1
            raise ValueError(arguments["error"])
        return super().dispatch(name, arguments)


class PhysicalBackend(RecordedBackend):
    def respond(self, messages, tools):
        # No simulator tool has run while the transport is waiting for a reply.
        # If a reply is lost, a fresh reservation bounds the replacement call.
        for delay in (0, 2, 8):
            if delay:
                time.sleep(delay)
            try:
                return super().respond(messages, tools)
            except RuntimeError as error:
                if delay == 8 or not str(error).startswith(SERVICE_ERRORS):
                    raise

    @staticmethod
    def parse_completion(data):
        choice = data["choices"][0]
        message = choice["message"]
        turn = {"content": message.get("content") or "", "tool_calls": []}
        for call in message.get("tool_calls") or []:
            function = call["function"]
            raw = function.get("arguments", "{}")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
                if not isinstance(args, dict):
                    raise ValueError("expected a JSON object of named arguments")
            except ValueError as error:
                hint = (
                    " The model output limit was reached."
                    if choice.get("finish_reason") == "length"
                    else ""
                )
                args = InvalidArguments(
                    raw_arguments=raw,
                    error=(
                        f"{function['name']} was not executed. Invalid arguments: {error}.{hint} "
                        "Resend this call with a complete JSON object."
                    ),
                )
            turn["tool_calls"].append(
                {"id": call["id"], "name": function["name"], "arguments": args}
            )
        usage = data["usage"]
        return turn, {
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
        }


class EpisodeLedger(Ledger):
    """Use one dollar ledger for all study arms, including failed attempts."""

    def __init__(self, path, label, limit=2_000_000_000, *, max_output=4096):
        # The original limits row describes the historical campaign. Keep it
        # readable by the frozen sampler. The active authorization is additive.
        super().__init__(path, 20, 6500)
        self.label, self.episode_limit = label, limit
        if max_output not in (4096, 8192):
            raise ValueError("Unsupported physical reply budget")
        self.reservation = 1048576 * sail.INPUT + max_output * sail.OUTPUT
        with self.db:
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS episode_requests(id TEXT PRIMARY KEY, episode TEXT NOT NULL)"
            )
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS episode_lookup ON episode_requests(episode)"
            )
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS sail_authorizations(name TEXT PRIMARY KEY, dollars_nusd INTEGER, request_cap INTEGER)"
            )
            self.db.execute(
                "INSERT OR IGNORE INTO sail_authorizations VALUES ('fresh-gepa',?,NULL)",
                (self.limit,),
            )
            if self.db.execute(
                "SELECT dollars_nusd,request_cap FROM sail_authorizations WHERE name='fresh-gepa'"
            ).fetchone() != (self.limit, None):
                raise ValueError("Shared SAIL authorization differs on resume")

    def reserve(self, final, reserve_calls, reserve_dollars):
        key = str(uuid.uuid4())
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            total = self.db.execute(
                "SELECT coalesce(sum(cost),0) FROM requests"
            ).fetchone()[0]
            local = self.db.execute(
                "SELECT coalesce(sum(cost),0) FROM requests JOIN episode_requests USING(id) WHERE episode=?",
                (self.label,),
            ).fetchone()[0]
            if total + self.reservation > self.limit:
                raise RuntimeError("SAIL cumulative dollar ceiling")
            if (
                self.episode_limit is not None
                and local + self.reservation > self.episode_limit
            ):
                raise RuntimeError("SAIL episode dollar ceiling")
            self.db.execute(
                "INSERT INTO requests VALUES (?,?,?,?,?)",
                (key, "uncertain", self.reservation, None, "final"),
            )
            self.db.execute(
                "INSERT INTO episode_requests VALUES (?,?)", (key, self.label)
            )
        return key


def register(shared, arm, mode):
    if mode not in {"search", "pilot", "matched"}:
        raise ValueError("Unknown physical evaluation condition")
    manifest = read(shared / "manifest.json")
    if runtime_hashes() != manifest["source_hashes"]:
        raise ValueError("Use the frozen Castle runtime as the physical import root")
    revision = PILOT_PARENT if mode == "pilot" else manifest["base"]
    cells = (
        PILOTS
        if mode == "pilot"
        else [
            (order, task)
            for order in manifest["order_seeds"]
            for task in manifest["orders"][str(order)]
        ]
    )
    budgets = dict(manifest["budgets"])
    if mode in {"pilot", "matched"}:
        budgets["max_total_tokens"] = 8_000_000
    spec = dict(
        mode=mode,
        actor_at_start=revision,
        cells=[list(v) for v in cells],
        budgets=budgets,
        paired_manifest_sha256=file_hash(shared / "manifest.json"),
        provider=manifest["model"],
        cumulative_usd=20,
        request_cap=None,
        pilot_usd=2 if mode == "pilot" else None,
        parallel_workers=len(cells),
        paired_states={},
    )
    for order, task in cells:
        case = shared / "episodes" / revision / str(order) / task
        reference = read(case / "receipt.json")
        if reference["identity"] != dict(
            revision=revision,
            order=order,
            target=task,
            trial=manifest["trial"],
            config=spec["paired_manifest_sha256"],
        ):
            raise ValueError("Paired reference identity differs")
        if (
            file_hash(case / "initial-state.json") != reference["initial_state_sha256"]
            or file_hash(case / "episode.jsonl") != reference["trace_sha256"]
        ):
            raise ValueError("Paired evidence hash mismatch")
        spec["paired_states"][f"{order}/{task}"] = dict(
            initial=reference["initial_state_sha256"],
            receipt=file_hash(case / "receipt.json"),
        )
    if mode == "matched":
        spec["max_output_tokens"] = 8192
    record = arm / "physical-registration.json"
    if record.exists() and read(record) != spec:
        raise ValueError("Physical registration changed")
    save(record, spec)
    # The 4M evaluation uses byte-identical provenance for imported base receipts.
    if mode in {"pilot", "matched"}:
        manifest = dict(
            manifest,
            budgets=budgets,
            paired_manifest_sha256=spec["paired_manifest_sha256"],
        )
        if mode == "matched":
            manifest["decoding"] = dict(manifest["decoding"], max_output_tokens=8192)
        path = arm / "manifest.json"
        if path.exists() and read(path) != manifest:
            raise ValueError("Existing physical manifest differs")
        save(path, manifest)
    elif not (arm / "manifest.json").exists():
        (arm / "manifest.json").write_bytes((shared / "manifest.json").read_bytes())
    return spec


def configure_reply_limit(manifest):
    # Only called inside the dedicated physical worker or the identified smoke.
    limit = manifest["decoding"]["max_output_tokens"]
    if limit not in (4096, 8192):
        raise ValueError("Unsupported physical reply budget")
    sail.MAX_OUTPUT = limit


class PhysicalStudy(Study):
    def __init__(self, shared, arm, revision, order, task, spec):
        self.directory = arm
        self.shared = shared
        self.manifest = read(arm / "manifest.json")
        self.repo = CandidateRepo(
            shared / "git" if spec["mode"] == "pilot" else arm / "git"
        )
        label = f"{arm.resolve()}:{revision}/{order}/{task}"
        self.ledger = EpisodeLedger(
            shared / "sail.sqlite",
            label,
            limit=2_000_000_000 if spec["mode"] == "pilot" else None,
            max_output=self.manifest["decoding"]["max_output_tokens"],
        )

    def backend(self):
        return PhysicalBackend(self.ledger, self.shared)


def command(action, shared, arm, revision, *args):
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        action,
        str(shared),
        str(arm),
        revision,
        *map(str, args),
    ]


def missing(arm, revision, cells):
    return [
        (order, task)
        for order, task in cells
        if not (
            arm / "episodes" / revision / str(order) / task / "receipt.json"
        ).is_file()
    ]


def retryable_logs(arm, revision, cells):
    for order, task in cells:
        logs = sorted((arm / "logs" / revision / str(order)).glob(task + "-*.log"))
        if not logs or not any(
            r in logs[-1].read_text(errors="replace")[-3500:] for r in SERVICE_ERRORS
        ):
            return False
    return bool(cells)


def record_episode_cost(ledger, case):
    counts = ledger.db.execute(
        """SELECT count(*), coalesce(sum(CASE WHEN status='settled' THEN cost END), 0),
                  count(CASE WHEN status='uncertain' THEN 1 END),
                  coalesce(sum(CASE WHEN status='uncertain' THEN cost END), 0)
           FROM requests JOIN episode_requests USING(id) WHERE episode=?""",
        (ledger.label,),
    ).fetchone()
    save(
        case / "sail-cost.json",
        dict(
            requests=counts[0],
            cost_nusd=counts[1],
            uncertain=counts[2],
            reserved_nusd=counts[3],
            physical_adapter_sha256=ADAPTER_SHA256,
        ),
    )


def launch(shared, arm, revision, spec):
    delay = 5
    while cells := missing(arm, revision, spec["cells"]):
        # EpisodeLedger reserves against settled charges plus every open hold.
        # A missing provider receipt affects reporting, not GPU admission.
        try:
            run_on_gpu(
                shared,
                command("cohort", shared, arm, revision),
                final=True,
                timeout=3 * 3600 + 420,
            )
        except subprocess.CalledProcessError:
            if not retryable_logs(arm, revision, missing(arm, revision, cells)):
                raise
            delay = min(delay * 2, 120)
        except RuntimeError as error:
            if str(error) != "another job started on GPU 0":
                raise
        if missing(arm, revision, cells):
            time.sleep(delay)


def run(shared, arm, revision, action, cell):
    spec = read(arm / "physical-registration.json")
    mode = spec["mode"]
    if mode == "pilot" and revision != PILOT_PARENT:
        raise ValueError("Pilot actor differs from registration")
    if action == "launch":
        if runtime_hashes() != read(shared / "manifest.json")["source_hashes"]:
            raise ValueError("Frozen runtime mismatch")
        return launch(shared, arm, revision, spec)
    if not os.environ.get("CASTLE_PILOT_GPU_UUID"):
        raise RuntimeError("Active GPU 0 lease required")
    if action == "cohort":

        def dispatch(pair):
            order, task = pair
            log = arm / "logs" / revision / str(order) / f"{task}-{time.time_ns()}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("w") as stream:
                subprocess.run(
                    command("episode", shared, arm, revision, order, task),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=3 * 3600 + 300,
                )

        with ThreadPoolExecutor(spec["parallel_workers"]) as pool:
            list(pool.map(dispatch, missing(arm, revision, spec["cells"])))
        return
    order, task = int(cell[0]), cell[1]
    if [order, task] not in spec["cells"]:
        raise ValueError("Unregistered cell")
    # Only this dedicated episode process sees this registered budget override.
    paper_study.PAPER_BUDGETS = dataclasses.replace(
        paper_study.PAPER_BUDGETS, **spec["budgets"]
    )
    study = PhysicalStudy(shared, arm, revision, order, task, spec)
    configure_reply_limit(study.manifest)
    # The worker is a dedicated process running the pinned physical episode loop.
    agent.ToolDispatcher = PhysicalToolDispatcher
    study.worker(revision, order, task)
    case = study.case(revision, order, task)
    if (
        file_hash(case / "initial-state.json")
        != spec["paired_states"][f"{order}/{task}"]["initial"]
    ):
        raise ValueError("Physical reset differs from the paired historical receipt")
    read_case(case, study.identity(revision, order, task))
    record_episode_cost(study.ledger, case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["register", "launch", "cohort", "episode"])
    parser.add_argument("shared", type=Path)
    parser.add_argument("arm", type=Path)
    parser.add_argument("revision")
    parser.add_argument("cell", nargs="*")
    args = parser.parse_args()
    if args.action == "register":
        register(args.shared.resolve(), args.arm.resolve(), args.revision)
    else:
        run(
            args.shared.resolve(),
            args.arm.resolve(),
            args.revision,
            args.action,
            args.cell,
        )
