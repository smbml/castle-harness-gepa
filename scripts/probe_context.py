"""Recover the actor-visible inputs used by a recorded Castle tool probe."""

import json


def observed_inputs(rows):
    """Yield executable probe contexts after each observed turn, up to submission."""
    task = state = None
    task_turn = observation_turn = None
    for row in rows:
        turn = row["turn"]
        for result in row["tool_results"]:
            if result["name"] == "submit":
                return
            if result["name"] == "get_task":
                task, task_turn = result["result"], turn
            if result["name"] == "observe":
                state, observation_turn = result["result"], turn
        if task is not None and state is not None:
            yield {
                "through_turn": turn,
                "task_turn": task_turn,
                "observation_turn": observation_turn,
                "task_spec": task,
                "state": state,
                "last_results": row["tool_results"],
            }


def proposal_inputs(examples, hypothesis):
    """Bind two supporting episodes and a successful comparison to replayable input."""
    sources = {source.attempt_id: (source, case) for source, case in examples}
    anchors = {}
    for ref in hypothesis["support"]:
        anchors.setdefault(ref["attempt_id"], ref["end_event"])
        if len(anchors) == 2:
            break
    for ref in hypothesis["counterexamples"]:
        if sources[ref["attempt_id"]][1]["status"] == "pass":
            anchors.setdefault(ref["attempt_id"], ref["end_event"])
            break
    packets = []
    for attempt, end in anchors.items():
        source, case = sources[attempt]
        packet = dict(
            attempt_id=attempt,
            task=case["task"],
            order=case["order"],
            trace_sha256=source.source_hash,
            cited_end_turn=end,
        )
        # Prefer the last available input through the cited turn. If the citation
        # predates the first observation, identify the first usable turn explicitly.
        chosen = None
        for snapshot in observed_inputs(map(json.loads, source.text.splitlines())):
            if snapshot["through_turn"] > end and chosen is not None:
                break
            chosen = snapshot
            if snapshot["through_turn"] >= end:
                break
        if chosen is None:
            packet["available"] = False
        else:
            turns = (
                chosen["task_turn"],
                chosen["observation_turn"],
                chosen["through_turn"],
            )
            packet.update(
                chosen,
                available=True,
                source_turn_hashes={
                    str(turn): source.references[turn - 1][0]["payload_hash"]
                    for turn in turns
                },
            )
        packets.append(packet)
    return packets
