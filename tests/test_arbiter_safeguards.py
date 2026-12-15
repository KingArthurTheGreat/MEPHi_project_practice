"""Regression checks for arbitration confidence and provisional labels."""
import unittest
from copy import deepcopy
from types import SimpleNamespace
from label_audit.agents.arbiter import ArbiterAgent


class ArbiterSafeguardTests(unittest.TestCase):
    def decide(self, action, confidence, proposal, recheck_allowed=True):
        self.semantic = {"labels": ["a"], "confidence": .95}
        before = deepcopy(self.semantic)
        provider = SimpleNamespace(mode="llm", ask=lambda *args: {
            "action": action, "confidence": confidence,
            "proposed_label": proposal, "reason": "Проверка"})
        result = ArbiterAgent().run(
            SimpleNamespace(text="Обращение", label="a"), self.semantic, {},
            {"classes": [{"id": "a"}, {"id": "b"}], "rules": []},
            provider, recheck_allowed=recheck_allowed)
        self.assertEqual(self.semantic, before)
        return result

    def test_uncertain_keep_requires_human(self):
        for confidence in [0, .64, .649999]:
            with self.subTest(confidence=confidence):
                result = self.decide("keep", confidence, "a")
                self.assertEqual(result["action"], "review")
                self.assertIsNone(result["proposed_label"])

    def test_keep_threshold_is_inclusive(self):
        for confidence in [.65, 1]:
            with self.subTest(confidence=confidence):
                result = self.decide("keep", confidence, None)
                self.assertEqual(result["action"], "keep")
                self.assertEqual(result["proposed_label"], "a")

    def test_recheck_discards_provisional_label(self):
        result = self.decide("recheck", .8, "b")
        self.assertEqual(result["action"], "recheck")
        self.assertIsNone(result["proposed_label"])

    def test_exhausted_recheck_still_requires_human(self):
        result = self.decide("recheck", .8, "b", recheck_allowed=False)
        self.assertEqual(result["action"], "review")
        self.assertIsNone(result["proposed_label"])
