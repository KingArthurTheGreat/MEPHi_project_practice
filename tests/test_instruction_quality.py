import unittest
from types import SimpleNamespace

from evaluation.score_instruction import score
from label_audit.agents.instruction import InstructionAgent


class InstructionQuality(unittest.TestCase):
    def test_quality(self):
        metrics = score("test")
        self.assertGreaterEqual(metrics["tp"], 10)
        self.assertEqual(metrics["fp"], 0)

    def test_local_findings_survive_llm(self):
        taxonomy = dict(version="1", rules=[], classes=[
            dict(id="a", name="А", definition="Первый", keywords=["Счёт"]),
            dict(id="b", name="Б", definition="Второй", keywords=["счет"])])
        provider = SimpleNamespace(mode="llm", ask=lambda *_: dict(issues=[], questions=[]))
        result = InstructionAgent().run(taxonomy, provider)
        self.assertIn("счет", result["issues"][0])
        self.assertEqual(len(result["questions"]), 1)
        self.assertEqual(result["classes"][0]["keywords"], ["Счёт"])
