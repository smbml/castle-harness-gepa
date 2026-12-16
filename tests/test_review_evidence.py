import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from scripts.review_evidence import case_source, cited_events


@unittest.skipUnless(
    importlib.util.find_spec("crafter_meta_harness"),
    "run with the pinned Crafter reviewer environment",
)
class EvidenceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.study = Path(temporary.name)
        case = self.study / "episodes" / "abc" / "0" / "U"
        case.mkdir(parents=True)
        self.case = case
        raw = '{"turn":1,"message":"café"}\n{"turn":2}\n'.encode()
        self.identity = dict(
            revision="abc", order=0, target="U", trial=0, config="hash"
        )
        self.receipt = dict(
            identity=self.identity,
            trace_sha256=hashlib.sha256(raw).hexdigest(),
            row=dict(
                passed=False,
                parts=2,
                parts_correct=1,
                sim_steps=45,
                budget_exhausted="total_tokens",
            ),
        )
        receipt = json.dumps(self.receipt).encode()
        (case / "receipt.json").write_bytes(receipt)
        (case / "episode.jsonl").write_bytes(raw)
        self.note = dict(
            order=0,
            task="U",
            receipt_sha256=hashlib.sha256(receipt).hexdigest(),
            trace_sha256=self.receipt["trace_sha256"],
        )

    def test_citations_bind_unicode_turns_to_exact_source(self):
        source, outcome = case_source(self.study, self.identity, self.note)
        self.assertEqual(outcome["reason"], "total_tokens")
        ref = dict(attempt_id=source.attempt_id, start_event=1, end_event=2)
        evidence = cited_events({source.attempt_id: source}, [ref])
        self.assertEqual([x["turn"] for x in evidence], [1, 2])
        self.assertEqual(evidence[0]["event"]["message"], "café")
        self.assertEqual(evidence[0]["sha256"], source.references[0][0]["payload_hash"])
        with self.assertRaises(ValueError):
            cited_events({source.attempt_id: source}, [{**ref, "end_event": 3}])

    def test_modified_source_rejected(self):
        (self.case / "episode.jsonl").write_text('{"turn":1}\n')
        with self.assertRaisesRegex(ValueError, "hash"):
            case_source(self.study, self.identity, self.note)
