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

    def test_process_exit_inside_record_then_cli_resume_and_feedback(self):
        import csv
        import sqlite3
        import subprocess
        import sys

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "source.csv"
            original = 'id,text,label\na,"Не могу войти,\nзабыл пароль",delivery\nb,"Не могу войти,\nзабыл пароль",account\n'
            source.write_text(original)
            out = folder / "run"

            def cli(*args, script=None, code=0):
                command = ["-c", script] if script else ["-m", "label_audit"]
                p = subprocess.run([sys.executable, *command, *args], cwd=root, capture_output=True, text=True)
                self.assertEqual(p.returncode, code, p.stderr)
                return p.stdout

            audit = ["audit", "--input", source, "--out", out]
            resume = [*audit, "--resume"]
            cli(*resume, code=73, script="""
import os
from label_audit.cli import main
from label_audit.agents.arbiter import ArbiterAgent
run = ArbiterAgent.run
def stop(self, record, *args, **kwargs):
    if record.id == 'b':
        os._exit(73)
    return run(self, record, *args, **kwargs)
ArbiterAgent.run = stop
main()
""")
            def steps():
                db = sqlite3.connect(out / "audit.sqlite3")
                try:
                    self.assertEqual(db.execute("PRAGMA integrity_check").fetchone(), ("ok",))
                    return dict(db.execute("SELECT name, seconds FROM steps"))
                finally:
                    db.close()

            before = steps()
            self.assertEqual(set(before), {"created_at", "instruction", "record/a"})
            cli(*resume, "--budget", "1", code=2)
            cli(*resume)
            after = steps()
            self.assertEqual(set(after) - set(before), {"record/b", "queue", "export"})
            self.assertTrue(before.items() <= after.items())
            cli(*audit, code=2)

            def confirm(key, label):
                return json.loads(cli("feedback", "--run", out, "--id", key, "--label", label))

            first = confirm("a", "account")
            self.assertEqual(first["recheck_ids"], ["b"])
            self.assertEqual(confirm("b", "account")["recheck_ids"], [])
            snapshot = {p: p.read_bytes() for p in out.glob("*") if p.suffix != ".sqlite3"}
            self.assertEqual(confirm("a", "account"), first)
            cli(*resume)
            for p, content in snapshot.items():
                self.assertEqual(p.read_bytes(), content)
            self.assertEqual(confirm("a", "refund")["previous_label"], "account")
            result = json.loads((out / "report.json").read_text())
            self.assertEqual(len(result["feedback"]), 3)
            self.assertEqual(len(result["feedback_usage"]), 3)
            for key in ("trace", "feedback"):
                lines = (out / (key + ".jsonl")).read_text().splitlines()
                self.assertEqual(list(map(json.loads, lines)), result[key])
            for name, column, labels in [("reviewed", "label", ["refund", "account"]),
                                         ("recommendations", "original_label", ["delivery", "account"])]:
                with (out / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([r[column] for r in rows], labels)
                self.assertEqual([(r["id"], r["text"]) for r in rows],
                                 [(r["id"], r["text"]) for r in result["input_records"]])
            self.assertEqual(source.read_bytes(), original.encode())
