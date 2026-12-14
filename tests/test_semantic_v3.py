import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from label_audit.agents.semantic import SemanticAgent
from label_audit.models import Record
from label_audit.provider import DemoProvider


class SemanticV3Tests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "data/taxonomy.json"
        self.spec = json.loads(path.read_text(encoding="utf-8-sig"))
        self.agent = SemanticAgent()

    def demo(self, text):
        return self.agent.run(Record("id", text, "delivery"), self.spec, DemoProvider())

    def llm(self, **fields):
        record = Record("id", "Не могу войти", "delivery")
        provider = Mock(mode="llm")
        answer = dict(labels=["account"], evidence="войти", reason="Вход",
                      confidence=0.9, needs_neighbors=False)
        answer.update(fields)
        provider.ask.return_value = answer
        original = answer.copy()
        result = self.agent.run(record, self.spec, provider)
        payload = provider.ask.call_args.args[1]
        self.assertEqual(set(payload), {"text", "classes", "rules", "additional_evidence"})
        self.assertEqual(original, provider.ask.return_value)
        return result

    def test_resolved(self):
        self.assertEqual(self.demo("Оплата теперь проходит, но курьер пропал.")["labels"], ["delivery"])

    def test_no_substring(self):
        self.assertNotIn("payment", self.demo("Счётчик завис")["labels"])

    def test_independent(self):
        result = self.demo("Смените пароль и пришлите чек")
        self.assertEqual(set(result["labels"]), {"account", "payment"})
        self.assertTrue(result["needs_neighbors"])

    def test_unknown(self):
        self.assertEqual(self.demo("Добрый день")["confidence"], 0)

    def test_other_taxonomy(self):
        self.spec["version"] = "custom"
        self.spec["classes"] = [{"id": "custom", "keywords": ["банк"]}]
        self.assertEqual(self.demo("банк")["labels"], ["custom"])

    def test_high_confidence_multiple(self):
        result = self.llm(labels=["account", "technical"])
        self.assertLess(result["confidence"], 0.65)
        self.assertTrue(result["needs_neighbors"])

    def test_empty_labels(self):
        self.assertEqual(self.llm(labels=[])["confidence"], 0)

    def test_low_confidence(self):
        self.assertTrue(self.llm(confidence=0.4)["needs_neighbors"])

    def test_threshold(self):
        self.assertFalse(self.llm(confidence=0.65)["needs_neighbors"])

    def test_empty_reason(self):
        self.assertEqual(self.llm(reason="  ")["labels"], [])

    def test_huge_number(self):
        self.assertEqual(self.llm(confidence=10**400)["confidence"], 0)

