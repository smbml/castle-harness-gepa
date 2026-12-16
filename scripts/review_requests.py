"""Serve a Crafter read-only review request using the existing Castle SAIL ledger."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
from urllib.error import HTTPError

from castle_harness.evolution import read, save
from castle_harness.sail import Ledger, MODEL
from scripts.parallel_episodes import RecordedBackend


def complete(study, cache, request, *, submit=None):
    ledger_path = study / "sail.sqlite"
    if not ledger_path.is_file():
        raise FileNotFoundError("Review requires the existing study ledger")
    if not isinstance(request["request_id"], str) or not request["request_id"]:
        raise ValueError("A stable review request ID is required")
    ledger = Ledger(ledger_path, 20, 6500)
    # Only a schema and plain text are accepted. No verifier or simulator tools.
    messages = [
        {
            "role": "system",
            "content": "Return only JSON conforming to this schema. "
            + json.dumps(request["schema"], sort_keys=True),
        },
        *request["messages"],
    ]
    if any(
        set(m) != {"role", "content"}
        or m["role"] not in {"system", "user", "assistant"}
        or not isinstance(m["content"], str)
        for m in messages
    ):
        raise ValueError("Expected read-only text review messages")
    identity = hashlib.sha256(request["request_id"].encode()).hexdigest()
    directory = cache / "requests" / identity
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload = dict(
        model=MODEL,
        messages=messages,
        request_id=request["request_id"],
        ledger=str(ledger_path.resolve()),
    )
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        packet = directory / "packet.json"
        if packet.exists() and read(packet) != payload:
            raise ValueError("Review request content changed under an existing ID")
        save(packet, payload)
        association = directory / "reservation.json"
        answer = directory / "answer.json"
        backend = RecordedBackend(ledger, study, submit=submit)
        keys = read(association) if association.exists() else []
        cached = False
        if keys:
            key = keys[-1]
            row = ledger.db.execute(
                "SELECT status,cost,usage FROM requests WHERE id=?", (key,)
            ).fetchone()
            cached = (
                row
                and row[0] == "settled"
                and answer.exists()
                and read(answer)["key"] == key
            )
            refusal = directory / (key + ".refusal.json")
            retry = (
                row
                and row[0] == "refused"
                and row[1] == 0
                and refusal.exists()
                and read(refusal)["http_status"] in (429, 503)
            )
            failed = (
                row
                and row[0] == "settled"
                and row[1] == 0
                and json.loads(row[2]).get("status") == "failed"
            )
            if not cached and not ((retry or failed) and len(keys) < 3):
                raise RuntimeError(
                    "Prior review response unavailable or uncertain; reconcile before retry"
                )
        if not cached:

            def transport(body, key):
                keys.append(key)
                save(association, keys)
                try:
                    raw = backend.record_submit(body, key)
                except HTTPError as error:
                    save(
                        directory / (key + ".refusal.json"), {"http_status": error.code}
                    )
                    raise
                save(answer, {"key": key, "raw": raw})
                return raw

            backend.transport = transport
            backend.respond(messages, [])
        raw = read(answer)["raw"]
        choice = raw["choices"][0]
        return {
            "status": "completed"
            if choice.get("finish_reason") == "stop"
            else "incomplete",
            "id": raw["id"],
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": choice["message"].get("content") or "",
                        }
                    ],
                }
            ],
            "usage": {
                "input_tokens": raw["usage"]["prompt_tokens"],
                "output_tokens": raw["usage"]["completion_tokens"],
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(complete(args.study, args.cache, json.load(sys.stdin))))
