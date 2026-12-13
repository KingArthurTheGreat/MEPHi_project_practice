import math
import unittest
from pathlib import Path
from unittest.mock import Mock

from label_audit.agents.consistency import ConsistencyAgent
from label_audit.models import Record, load_taxonomy
from label_audit.provider import DemoProvider, InvalidModelResponse, ProviderError, response_schema
from label_audit.retrieval import NeighborIndex, features
from scripts.consistency_cases import stress_rows


SPEC = load_taxonomy(Path(__file__).resolve().parents[1] / "data/taxonomy.json")


class RetrievalTests(unittest.TestCase):
    def test_exact_cosine_and_ties(self):
        rows = [Record(i, text, "payment") for i, text in
                [("z", "Нет счёта"), ("a", "НЕТ счета!"), ("m", "Номер счета"),
                 ("x", "Другой текст"), ("q", "Нет счета")]]
        for order in (rows, rows[::-1]):
            index = NeighborIndex(order)
            self.assertEqual([x["id"] for x in index.search(rows[-1], 2)], ["a", "z"])
            for row in rows:
                query = index.vector(features(row.text))
                expected = []
                for other in rows:
                    if row.id != other.id:
                        vector = index.vector(features(other.text))
                        dot = sum(w * vector.get(t, 0) for t, w in query.items())
                        if dot:
                            expected.append((-round(dot, 6), other.id))
                self.assertEqual([(-n["similarity"], n["id"]) for n in index.search(row, 10)],
                                 sorted(expected))

    def test_short_unicode_and_empty(self):
        index = NeighborIndex([Record("b", "QR", "payment")])
        query = Record("a", "ＱＲ", "account")
        self.assertEqual(index.search(query)[0]["similarity"], 1.)
        for k in (-1, 0):
            self.assertEqual(index.search(query, k), [])
        for text in ("?!", "", "abc"):
            self.assertEqual(index.search(Record("q", text, "account")), [])

    def test_snapshot_and_self_exclusion(self):
        rows = [Record("a", "Платёж", "payment")]
        index = NeighborIndex(rows)
        rows.clear()
        self.assertEqual(index.search(Record("a", "Платеж", "refund")), [])
        self.assertEqual(len(index.search(Record("b", "Платеж", "refund"))), 1)


class ConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.rows = [Record(i, "Не работает оплата", label) for i, label in
                     [("q", "payment"), ("b", "technical"), ("a", "payment")]]
        self.provider = Mock(mode="llm")
        self.valid = dict(conflict=True, neighbor_ids=["b"], confidence=.8, reason="Разные метки")

    def compare(self):
        return ConsistencyAgent().run(self.rows[0], {"needs_neighbors": True},
                                      NeighborIndex(self.rows), SPEC, self.provider)

    def test_eligible_ids_and_schema(self):
        self.provider.ask.return_value = self.valid
        result = self.compare()
        self.assertEqual(result["neighbor_ids"], ["b"])
        role, payload = self.provider.ask.call_args.args
        self.assertEqual(role, "consistency")
        self.assertEqual(set(payload["record"]), {"id", "text", "label"})
        schema = response_schema(role, payload)["properties"]["neighbor_ids"]
        self.assertEqual(schema["items"]["enum"], ["b"])
        payload["neighbors"] = []
        self.assertEqual(response_schema(role, payload)["properties"]["neighbor_ids"]["maxItems"], 0)

    def test_invalid_evidence(self):
        for ids in (["q"], ["a"], ["b", "b"], [], ["unknown"], [{}], "b"):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.provider.ask.return_value = dict(self.valid, neighbor_ids=ids)
                self.compare()

    def test_inconsistent_flag_and_invalid_json_shape(self):
        for response in (None, [], "{}", dict(self.valid, conflict=False), dict(self.valid, conflict=1)):
            with self.subTest(response=response), self.assertRaises(ValueError):
                self.provider.ask.return_value = response
                self.compare()

    def test_reason_and_confidence(self):
        for field, values in [("reason", [None, " ", 5]),
                              ("confidence", [True, math.nan, math.inf, -.1, 1.1, "1"])]:
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.provider.ask.return_value = {**self.valid, field: value}
                    self.compare()

    def test_provider_errors_are_visible(self):
        for error in (InvalidModelResponse("bad JSON"), ProviderError("offline")):
            with self.subTest(error=error), self.assertRaises(type(error)):
                self.provider.ask.side_effect = error
                self.compare()

    def test_no_unrequested_llm_call(self):
        result = ConsistencyAgent().run(self.rows[0], {"needs_neighbors": False},
                                        NeighborIndex(self.rows[:1]), SPEC, self.provider)
        self.provider.ask.assert_not_called()
        self.assertFalse(result["conflict"])

    def test_demo_cases(self):
        misses = []
        for name, why, rows, relevant in stress_rows():
            with self.subTest(name=name, why=why):
                expected = {r.id for r in rows if r.id in relevant and r.label != rows[0].label}
                result = ConsistencyAgent().run(rows[0], {"needs_neighbors": False},
                                                NeighborIndex(rows), SPEC, DemoProvider())
                self.assertTrue(result["reason"].strip())
                self.assertEqual(result["conflict"], bool(result["neighbor_ids"]))
                actual = set(result["neighbor_ids"])
                self.assertFalse(actual - expected)
                if expected - actual:
                    misses.append(name)
        self.assertLessEqual(set(misses), {"access", "paraphrase"})
