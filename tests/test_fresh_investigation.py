import pytest
from scripts.fresh_investigation import verify_case


def test_rejects_trace_substitution(tmp_path):
    from castle_harness.evolution import save

    (tmp_path / "episode.jsonl").write_text('{"turn":1}\n')
    save(
        tmp_path / "receipt.json",
        {"identity": {"target": "U0008"}, "trace_sha256": "changed", "row": {}},
    )
    with pytest.raises(ValueError, match="trace"):
        verify_case(tmp_path, {"target": "U0008"})


def test_cost_distinguishes_settled_charges_from_open_reservations(tmp_path):
    from scripts.fresh_investigation import settled_cost
    from castle_harness.evolution import save

    save(
        tmp_path / "sail-cost.json", dict(uncertain=1, cost_nusd=95_600_640, requests=2)
    )
    assert settled_cost(tmp_path) is None
    save(
        tmp_path / "sail-cost.json", dict(uncertain=0, cost_nusd=42_000_000, requests=5)
    )
    assert settled_cost(tmp_path) == 0.042
