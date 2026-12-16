import json

import pytest

from castle_harness.pilot import load_episode, file_hash
from castle_harness.evolution import save


def test_immutable_receipt_records_identity_and_trace(tmp_path):
    log = tmp_path / "episode.jsonl"
    log.write_text(json.dumps({"turn": 1, "tool_calls": [], "tool_results": []}) + "\n")
    identity = {"commit": "abc", "target": "U0324", "config": "xyz"}
    save(
        tmp_path / "receipt.json",
        {
            "identity": identity,
            "trace_sha256": file_hash(log),
            "row": {"target_id": "U0324", "passed": False},
        },
    )
    assert not load_episode(tmp_path, identity)[0]["passed"]
    with pytest.raises(ValueError, match="identity"):
        load_episode(tmp_path, {**identity, "commit": "other"})
    log.write_text("changed")
    with pytest.raises(ValueError, match="trace"):
        load_episode(tmp_path, identity)
