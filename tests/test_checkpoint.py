import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from label_audit.checkpoint import open_checkpoint
from label_audit.models import Record, load_taxonomy
from label_audit.pipeline import inspect_with_trace, run_audit
from label_audit.provider import DemoProvider


class RecoveryTests(unittest.TestCase):
    def test_interrupted_record_is_retried_and_finished_rows_are_reused(self):
        rows = [Record(str(i), "Не могу войти", "account") for i in range(3)]
        taxonomy = load_taxonomy(Path(__file__).resolve().parents[1] / "data/taxonomy.json")
        provider = DemoProvider()
        visited = []

        def interrupt(record, *args):
            visited.append(record.id)
            if record.id == "1":
                raise RuntimeError("interrupted")
            return inspect_with_trace(record, *args)

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with open_checkpoint(directory, {"test": 1}, provider) as cp:
                with patch("label_audit.pipeline.inspect_with_trace", side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        run_audit(rows, taxonomy, provider, checkpoint=cp)
            self.assertEqual(visited, ["0", "1"])
            with open_checkpoint(directory, {"test": 1}, provider) as cp:
                with patch("label_audit.pipeline.inspect_with_trace", wraps=inspect_with_trace) as inspect:
                    resumed = run_audit(rows, taxonomy, provider, checkpoint=cp)
                self.assertEqual([call.args[0].id for call in inspect.call_args_list], ["1", "2"])
            full = run_audit(rows, taxonomy, DemoProvider())
            for key in ("findings", "queue", "trace", "usage"):
                self.assertEqual(resumed[key], full[key])
            with self.assertRaisesRegex(ValueError, "отличаются"):
                with open_checkpoint(directory, {"test": 2}, provider):
                    self.fail("unexpected checkpoint reuse")

    def test_completed_export_preserves_later_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            report = directory / "report.json"
            with open_checkpoint(directory, {}, DemoProvider()) as cp:
                cp.step("export", lambda: report.write_text("{}"))
            report.write_text(json.dumps({"feedback": ["confirmed"]}))
            with open_checkpoint(directory, {}, DemoProvider()) as cp:
                cp.step("export", lambda: self.fail("duplicate export"))
            self.assertEqual(json.loads(report.read_text())["feedback"], ["confirmed"])
