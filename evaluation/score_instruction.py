"""Run from project root with python -m evaluation.score_instruction."""
import csv
from pathlib import Path
from types import SimpleNamespace

from label_audit.agents import instruction


def score(split):
    tp = fp = fn = tn = questions = 0
    with Path(__file__).with_name("instruction_cases.tsv").open(encoding="utf8") as f:
        for group, target, field, a, b in csv.reader(f, delimiter="\t"):
            if group != split:
                continue
            classes = []
            for key, definition, value in [("A", "Сбой авторизации", a), ("B", "Отмена покупки", b)]:
                item = dict(id=key, name=key, definition=definition)
                item[dict(k="keywords", n="name", d="definition")[field]] = [value] if field == "k" else value
                classes.append(item)
            result = instruction.InstructionAgent().run(
                dict(version="1", classes=classes, rules=[]), SimpleNamespace(mode="demo"))
            hit = bool(result["issues"])
            positive = target == "1"
            tp += positive and hit
            fp += not positive and hit
            fn += positive and not hit
            tn += not positive and not hit
            questions += positive and bool(result["questions"])
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, questions=questions,
                precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn))


if __name__ == "__main__":
    if hasattr(instruction, "THRESHOLD"):
        default = instruction.THRESHOLD
        results = {}
        for threshold in (0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0):
            instruction.THRESHOLD = threshold
            results[threshold] = score("dev")["f1"]
        print("dev F1", results)
        best = max(results, key=lambda t: (results[t], t))
        instruction.THRESHOLD = default
        print("selected", best, "configured", default)
    print("test", score("test"))
