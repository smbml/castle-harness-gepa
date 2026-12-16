# Instruction-only orchestration: short nudges that keep the actor in the castle_next loop.
import json


def _s(x):
    try:
        return json.dumps(x, default=str)[-4000:].lower()
    except Exception:
        return str(x)[-4000:].lower()


def run(args):
    try:
        turn = int(args.get('turn', 0) or 0)
        last = args.get('last_results') or []
    except Exception:
        return None
    if not last:
        if turn <= 1:
            return {"instruction": "Start now: call castle_next with {} and then execute its moves with move_part, copying the numbers exactly."}
        return None
    txt = _s(last)
    if 'all parts at target' in txt or 'no further safe moves' in txt:
        return {"instruction": "castle_next says the build is finished: call submit() now."}
    if 'castle_next' not in txt and any(w in txt for w in ('rejected', '"ok": false', 'planning_cpu_budget',
                                                            'no_feasible', 'execution_guard', 'traceback')):
        return {"instruction": "That move did not succeed. Do not retry it yourself: call castle_next with {} now and follow its new moves."}
    return None
