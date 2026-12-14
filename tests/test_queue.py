import copy
import unittest
from pathlib import Path

from label_audit.agents.queue import QueueAgent
from label_audit.models import Record, load_taxonomy
from label_audit.pipeline import apply_feedback, run_audit
from label_audit.provider import DemoProvider

ROOT = Path(__file__).resolve().parents[1]


def finding(record_id, action, confidence=0.9, neighbors=None, conflict=False):
    neighbors = neighbors or []
    return {
        "id": record_id,
        "text": f"Обращение {record_id}",
        "decision": {"action": action, "confidence": confidence, "reason": "test"},
        "consistency": {
            "conflict": conflict,
            "neighbors": neighbors,
            "neighbor_ids": [item["id"] for item in neighbors],
        },
    }


class LLMQueueProvider:
    mode = "llm"

    def __init__(self, response):
        self.response = response
        self.payload = None

    def ask(self, role, payload):
        self.payload = payload
        return self.response(payload)


class QueueAgentTests(unittest.TestCase):
    def test_related_feedback_targets_take_slots_before_unrelated_errors(self):
        rows = [finding("unrelated", "change"), finding("related", "keep")]

        result = QueueAgent().run(rows, DemoProvider(), budget=1, related_ids=["related"])

        self.assertEqual(result["selected_ids"], ["related"])
        self.assertEqual(result["remaining_ids"], ["unrelated"])

    def test_model_selection_must_include_related_target_even_when_compacted(self):
        rows = [finding(f"error-{index:03}", "change") for index in range(100)]
        rows.append(finding("related", "keep"))

        def omit_related(payload):
            ids = [item["id"] for item in payload["candidates"]]
            self.assertEqual(payload["selection_size"], 1)
            self.assertIn("related", ids)
            return {"selected_ids": [next(item for item in ids if item != "related")], "reason": "model"}

        provider = LLMQueueProvider(omit_related)
        result = QueueAgent().run(rows, provider, budget=1, related_ids=["related"])

        self.assertEqual(result["selected_ids"], ["related"])
        self.assertIn("пропустил связанные", result["reason"])

    def test_two_manual_reviews_revisit_related_group_without_mutating_source(self):
        taxonomy = load_taxonomy(ROOT / "data/taxonomy.json")
        text = "Не могу войти после смены пароля."
        source = run_audit([
            Record("a", text, "delivery"),
            Record("b", text, "account"),
            Record("c", text, "payment"),
        ], taxonomy, DemoProvider(), budget=1)
        source_before = copy.deepcopy(source)

        first = apply_feedback(source, "a", "account", DemoProvider())
        first_before_second_review = copy.deepcopy(first)
        self.assertTrue({"b", "c"}.issubset(first["feedback"][-1]["recheck_ids"]))
        self.assertEqual(len(first["queue"]["selected_ids"]), 1)
        second_record_id = first["queue"]["selected_ids"][0]
        self.assertIn(second_record_id, {"b", "c"})

        second = apply_feedback(first, second_record_id, "account", DemoProvider())
        remaining_related = ({"b", "c"} - {second_record_id})

        self.assertEqual(source, source_before)
        self.assertEqual(first, first_before_second_review)
        self.assertEqual([item["label"] for item in second["input_records"]], ["delivery", "account", "payment"])
        self.assertTrue(remaining_related.issubset(set(second["feedback"][-1]["recheck_ids"])))
        self.assertTrue(remaining_related.issubset(set(second["queue"]["selected_ids"])))
        self.assertEqual(len([item for item in second["trace"] if item.get("tool") == "feedback"]), 2)


if __name__ == "__main__":
    unittest.main()
