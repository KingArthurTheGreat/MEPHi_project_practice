"""Offline by default. Run in project root. Compare prompts only with --live."""
import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

from label_audit.agents.semantic import SemanticAgent
from label_audit.config import load_env
from label_audit.models import Record
from label_audit.provider import DemoProvider, OpenAICompatibleProvider, PROMPTS

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def run(provider, cases, variant, spec):
    rows = []
    for i, (text, expected) in enumerate(cases, 1):
        # The true labels are only used after prediction.
        result = SemanticAgent().run(Record(str(i), text, ""), spec, provider)
        matched = set(expected) == set(result["labels"])
        rows.append([variant, i, text, ",".join(expected), ",".join(result["labels"]),
                     int(matched), result["confidence"], result["needs_neighbors"], result["reason"]])
    print(variant, sum(row[5] for row in rows), "/", len(rows))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send synthetic examples to the configured LLM twice")
    parser.add_argument("--limit", type=int, default=5, choices=range(1, 61))
    args = parser.parse_args()
    spec = read("data/taxonomy.json")
    examples = read("fresh40.json")
    context = read("context20.json")
    out = ROOT / "runtime/semantic_v3"
    out.mkdir(parents=True, exist_ok=True)
    if args.live:
        load_env(ROOT / ".env")
        cases = (context + examples)[:args.limit]
        provider = OpenAICompatibleProvider(out / "cache", max_calls=2 * len(cases))
        original = (ROOT / "original_prompt.txt").read_text(encoding="utf-8")
        with patch.dict(PROMPTS, {"semantic": original}):
            rows = run(provider, cases, "main_prompt", spec)
        rows += run(provider, cases, "v3_prompt", spec)
        print(provider.usage())
        target = out / "prompts.csv"
    else:
        provider = DemoProvider()
        rows = run(provider, examples, "fresh40", spec)
        rows += run(provider, context, "context20", spec)
        target = out / "demo.csv"
    with target.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["Набор", "№", "Текст", "Эталон", "Ответ", "Совпадение",
                         "Уверенность", "Запрос соседей", "Объяснение"])
        writer.writerows(rows)
    print(target)


if __name__ == "__main__":
    main()

