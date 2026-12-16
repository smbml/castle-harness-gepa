"""Two reflective GEPA proposals followed by frozen-checkpoint evaluation."""

import json
import os
import tempfile
from pathlib import Path

import gepa
from gepa.core.adapter import EvaluationBatch
from gepa.utils.stop_condition import MaxCandidateProposalsStopper

from castle_harness.candidates import canonical

TRAIN = "U0324 U0146 U0295 U0271 U0116 U0469 U0330 U0089 U0174 U0034".split()
VALIDATION = "U0485 U0043 U0157 U0241 U0332".split()
TEST = "U0297 U0337 U0236 U0078 U0396 U0161 U0094 U0256 U0290 U0158".split()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def read(path):
    return json.loads(Path(path).read_text())


class ScheduledBatch:
    def next_minibatch_ids(self, loader, state):
        return list(loader.all_ids())[5 * state.i : 5 * (state.i + 1)]


class CastleAdapter:
    def __init__(self, directory, repo, episode, reflect):
        self.directory = Path(directory)
        self.repo = repo
        self.episode = episode
        self.reflect = reflect
        self.shas = {canonical(repo.load(repo.base).components()): repo.base}
        self.round = 0
        self.records = []

    def evaluate(self, batch, candidate, capture_traces=False):
        sha = self.shas[canonical(candidate)]
        outcomes, scores, traces = [], [], []
        for task in batch:
            if task not in TRAIN + VALIDATION:
                raise ValueError("unknown development task")
            row, digest = self.episode(sha, task)
            outcomes.append(row)
            scores.append(
                float(row["passed"]) + 0.1 * row["parts_correct"] / row["parts"]
            )
            traces.append({"outcome": row, "actions": digest})
        return EvaluationBatch(
            outputs=outcomes,
            scores=scores,
            trajectories=traces if capture_traces else None,
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {name: eval_batch.trajectories for name in components_to_update}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        self.round += 1
        parent = self.shas[canonical(candidate)]
        examples = reflective_dataset[components_to_update[0]]
        path = self.directory / f"proposal-{self.round}.json"
        if path.exists():
            proposal = read(path)
            if proposal["parent"] != parent or proposal["targets"] != [
                x["outcome"]["target_id"] for x in examples
            ]:
                raise ValueError("proposal provenance differs on resume")
            child = self.repo.load(proposal["proposed"])
        else:
            diagnostic = None
            try:
                child = self.reflect(self.repo.load(parent), examples)
            except (
                ValueError,
                SyntaxError,
                KeyError,
                TypeError,
                AttributeError,
            ) as exc:
                child = self.repo.load(parent)
                diagnostic = f"invalid proposal: {type(exc).__name__}: {str(exc)[:240]}"
            sha = self.repo.commit(parent, child)
            proposal = {
                "round": self.round,
                "parent": parent,
                "proposed": sha,
                "targets": [x["outcome"]["target_id"] for x in examples],
                "diagnostic": diagnostic,
            }
            save(path, proposal)
        self.shas.setdefault(canonical(child.components()), proposal["proposed"])
        return child.components()

    def on_iteration_end(self, event):
        # GEPA also invokes this callback during exception unwinding.
        path = self.directory / f"proposal-{event['iteration']}.json"
        if not path.exists():
            return
        state = event["state"]
        scores = state.program_full_scores_val_set
        best = max(range(len(scores)), key=scores.__getitem__)
        self.records.append(
            {
                **read(path),
                "selected": self.shas[canonical(state.program_candidates[best])],
                "accepted": bool(event["proposal_accepted"]),
                "validation_scores": scores,
            }
        )


def evolve(directory, repo, episode, reflect):
    directory = Path(directory)
    frozen = directory / "checkpoints.json"
    if frozen.is_file():
        result = read(frozen)
        if result["base"] != repo.base or len(result["rounds"]) != 2:
            raise ValueError("checkpoint history does not match the study")
        return result["rounds"]
    adapter = CastleAdapter(directory, repo, episode, reflect)
    gepa.optimize(
        seed_candidate=repo.load(repo.base).components(),
        trainset=TRAIN,
        valset=VALIDATION,
        adapter=adapter,
        batch_sampler=ScheduledBatch(),
        module_selector="all",
        seed=0,
        skip_perfect_score=False,
        perfect_score=1.1,
        stop_callbacks=MaxCandidateProposalsStopper(2),
        max_metric_calls=35,
        candidate_selection_strategy="pareto",
        frontier_type="instance",
        acceptance_criterion="strict_improvement",
        raise_on_exception=True,
        callbacks=[adapter],
    )
    if [row["round"] for row in adapter.records] != [1, 2]:
        raise RuntimeError("two completed GEPA rounds are required")
    save(frozen, {"base": repo.base, "rounds": adapter.records})
    return adapter.records
