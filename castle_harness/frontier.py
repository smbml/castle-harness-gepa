"""Full-suite GEPA search over Git revisions of the Castle actor."""

import bisect
import random
from pathlib import Path

from gepa.gepa_utils import find_dominator_programs
from gepa.proposer.merge import (
    does_triplet_have_desirable_predictors,
    sample_and_attempt_merge_programs_by_common_predictors,
)

from castle_harness.candidates import Candidate, canonical
from castle_harness.evolution import read, save
from castle_harness.tasks import DEFAULT_TASKS

TASKS = DEFAULT_TASKS.split(",")


def frontier(scores):
    revisions = list(scores)
    values = [scores[sha] for sha in revisions]
    winners = {}
    for task in TASKS:
        best = max(row[task] for row in values)
        winners[task] = {i for i, row in enumerate(values) if row[task] == best}
    parents = find_dominator_programs(winners, [sum(row.values()) for row in values])
    return sorted(revisions[i] for i in parents)


def sampled_pairs(parents, limit, rng):
    """Map uniform pair ranks to two indices without constructing all pairs."""
    names = sorted(parents)
    size = len(names)
    if size < 2 or limit == 0:
        return []
    starts = [i * (2 * size - i - 1) // 2 for i in range(size)]
    count = starts[-1]
    ranks = rng.sample(range(count), min(limit, count))
    result = []
    for rank in sorted(ranks):
        i = bisect.bisect_right(starts, rank) - 1
        j = i + 1 + rank - starts[i]
        result.append((names[i], names[j]))
    return result


def modules(candidate):
    result = {"prompt": candidate.prompt, "orchestration": candidate.orchestration}
    result.update({f"skill/{k}": v for k, v in candidate.skills.items()})
    result.update({f"tool/{k}": v for k, v in candidate.tools.items()})
    return result


def merge_inputs(repo, a, b, scores):
    ancestor = repo.git("merge-base", a, b)
    if ancestor in (a, b):
        return None
    revisions = [ancestor, a, b]
    totals = [sum(scores[sha].values()) for sha in revisions]
    if totals[0] > min(totals[1:]):
        return None
    parts = [modules(repo.load(sha)) for sha in revisions]
    keys = sorted(set().union(*parts))
    aligned = [{k: row.get(k) for k in keys} for row in parts]
    if not does_triplet_have_desirable_predictors(aligned, 0, 1, 2):
        return None
    return revisions, totals, aligned


def merge_candidate(repo, a, b, scores, seed):
    inputs = merge_inputs(repo, a, b, scores)
    if inputs is None:
        return None
    revisions, totals, aligned = inputs
    # There is exactly one Git merge base here. A constant offset preserves
    # score ordering and avoids zero total sampling weight in GEPA 0.1.4.
    result = sample_and_attempt_merge_programs_by_common_predictors(
        [x + 1 for x in totals],
        random.Random(seed),
        [1, 2],
        ([], []),
        aligned,
        [[None], [0], [0]],
    )
    if result is None:
        return None
    merged = result[0]
    sources = {
        k: [sha for sha, parent in zip((a, b), aligned[1:]) if parent[k] == v]
        for k, v in merged.items()
    }
    skills = {
        k.removeprefix("skill/"): v
        for k, v in merged.items()
        if k.startswith("skill/") and v is not None
    }
    tools = {
        k[5:]: v for k, v in merged.items() if k.startswith("tool/") and v is not None
    }
    candidate = Candidate(skills, tools, merged["prompt"], merged["orchestration"])
    return candidate, {"ancestor": revisions[0], "module_sources": sources}


class Abstained(Exception):
    """The proposal was reviewed and no supported child was produced."""


def run_search(directory, repo, measure, reflect, *, rounds=2, merge_limit=3, seed=0, review_merge=None):
    """Run or resume under the caller's study lock. Only complete rows vote."""
    if merge_limit < 0 or rounds < 0:
        raise ValueError("negative round or merge limit")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "search.json"
    config = dict(base=repo.base, rounds=rounds, merge_limit=merge_limit, seed=seed)
    state = read(path) if path.exists() else dict(config=config, scores={}, rounds=[])
    if state["config"] != config:
        raise ValueError("search configuration differs on resume")
    scores = state["scores"]

    def checkpoint():
        save(path, state)

    def score(sha):
        if sha in scores:
            return
        row = measure(sha)
        if set(row) != set(TASKS) or any(not 0 <= v <= 1 for v in row.values()):
            raise ValueError("incomplete or invalid task-score vector")
        scores[sha] = row
        checkpoint()

    score(repo.base)
    for number in range(1, rounds + 1):
        if len(state["rounds"]) < number:
            state["rounds"].append(
                dict(
                    number=number,
                    opening=frontier(scores),
                    proposals=[],
                    samples={},
                    complete=False,
                )
            )
            checkpoint()
        record = state["rounds"][number - 1]
        if record["complete"]:
            continue

        def propose(kind, parents):
            proposals = record["proposals"]
            op = next(
                (p for p in proposals if (p["kind"], p["parents"]) == (kind, parents)),
                None,
            )
            if op is None:
                op = dict(kind=kind, parents=parents, status="pending")
                proposals.append(op)
                checkpoint()
            if op["status"] == "pending":
                try:
                    if kind == "mutation":
                        candidate = reflect(parents[0], number)
                    else:
                        candidate, provenance = merge_candidate(
                            repo, *parents, scores, canonical([seed, number, *parents])
                        )
                        op.update(provenance)
                        if review_merge is not None:
                            candidate = review_merge(parents, number, candidate)
                    sha = repo.commit(
                        parents[0],
                        candidate,
                        second_parent=parents[1] if kind == "merge" else None,
                    )
                    op.update(
                        revision=sha,
                        status="unchanged" if sha in parents else "proposed",
                    )
                except Abstained as error:
                    op.update(status="abstained", reason=str(error))
                except (
                    ValueError,
                    SyntaxError,
                    KeyError,
                    TypeError,
                    AttributeError,
                ) as error:
                    op.update(
                        status="invalid", reason=f"{type(error).__name__}: {error}"
                    )
                checkpoint()
            if op["status"] == "proposed":
                score(op["revision"])
                op["status"] = "scored"
                checkpoint()

        def merges(phase, parents):
            if phase not in record["samples"]:
                tried = {
                    tuple(p["parents"])
                    for p in record["proposals"]
                    if p["kind"] == "merge"
                }
                remaining = max(0, merge_limit - len(tried))
                sampled = sampled_pairs(
                    parents,
                    4 * merge_limit if remaining else 0,
                    random.Random(canonical([seed, number, phase])),
                )

                def preference(pair):
                    x, y = (scores[sha] for sha in pair)
                    return -min(
                        sum(x[t] > y[t] for t in TASKS), sum(y[t] > x[t] for t in TASKS)
                    ), pair

                choices = []
                for a, b in sorted(sampled, key=preference):
                    if (a, b) not in tried and merge_inputs(repo, a, b, scores):
                        choices.append([a, b])
                        if len(choices) == remaining:
                            break
                record["samples"][phase] = dict(
                    parents=parents,
                    possible=len(parents) * (len(parents) - 1) // 2,
                    inspected=[list(t) for t in sampled],
                    chosen=choices,
                )
                checkpoint()
            for pair in record["samples"][phase]["chosen"]:
                propose("merge", pair)

        # Opening merges may be evaluated now, but their children do not act
        # as parents until the next round.
        merges("opening", record["opening"])
        for parent in record["opening"]:
            propose("mutation", [parent])
        if "after_mutations" not in record:
            merge_children = {
                op["revision"]
                for op in record["proposals"]
                if op["kind"] == "merge" and op["status"] == "scored"
            }
            record["after_mutations"] = frontier(
                {k: v for k, v in scores.items() if k not in merge_children}
            )
            checkpoint()
        merges("after_mutations", record["after_mutations"])
        record.update(
            complete=True,
            frontier=frontier(scores),
            best=max(scores, key=lambda s: sum(scores[s].values())),
        )
        checkpoint()
    return state
