import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("crafter_meta_harness"), "requires pinned Crafter"
)
class ReflectionTest(unittest.TestCase):
    def test_review_packet_identifies_actor_and_registered_output_allowance(self):
        from scripts.review_workflow import episode_packet

        history = {"base": "original", "parent": "child1", "diff": "+actor change"}
        packet = episode_packet(history, {"brief": "read all events"}, {"passed": False}, {"passed": True})
        self.assertEqual(packet["trace_actor_revision"], "child1")
        self.assertEqual(packet["matched_baseline_revision"], "original")
        self.assertEqual(packet["response_budget"]["maximum_output_tokens"], 4096)
        self.assertLess(packet["response_budget"]["target_output_tokens"], 2048)
        self.assertEqual(packet["candidate_diff"], "+actor change")
        self.assertEqual(packet["investigation"]["brief"], "read all events")

    def test_hypotheses_require_distinct_sources_and_a_successful_counterexample(self):
        from scripts.review_workflow import evidence_for_hypothesis
        from crafter_meta_harness.episode import Source
        import hashlib
        import json

        examples = []

        def ref(i):
            return {"attempt_id": str(i), "start_event": 1, "end_event": 1}

        for i in range(3):
            line = json.dumps({"turn": 1, "example": i}) + "\n"
            digest = hashlib.sha256(line.encode()).hexdigest()
            src = Source(
                str(i),
                line,
                digest,
                digest,
                (str(i),),
                (({**ref(i), "payload_hash": digest}, len(line)),),
            )
            examples.append((src, {"status": "pass" if i == 2 else "fail"}))
        hypo = {
            "decision": "propose",
            "support": [ref(0), ref(1)],
            "counterexamples": [ref(2)],
        }
        evidence = evidence_for_hypothesis(examples, hypo)
        self.assertEqual([r["event"]["example"] for r in evidence], [0, 1, 2])
        for bad in (
            {**hypo, "support": [ref(1), ref(1)]},
            {**hypo, "counterexamples": [ref(1)]},
        ):
            with self.assertRaises(ValueError):
                evidence_for_hypothesis(examples, bad)
        self.assertEqual(evidence_for_hypothesis(examples, {"decision": "abstain"}), [])


@unittest.skipUnless(importlib.util.find_spec("crafter_meta_harness"), "requires pinned reviewer")
def test_block_stacking_instructions_preserve_original_trace_data():
    from scripts.review_workflow import block_stacking_messages
    from crafter_meta_harness import reviews

    quoted = {"role": "user", "content": "Crafter appeared in one historical report."}
    adapted = block_stacking_messages([{"role": "system", "content": reviews._PROMPT}, quoted])
    assert "Crafter" not in adapted[0]["content"]
    assert "block-stacking" in adapted[0]["content"] and "part poses" in adapted[0]["content"]
    assert adapted[1] == quoted and "Crafter" in reviews._PROMPT
