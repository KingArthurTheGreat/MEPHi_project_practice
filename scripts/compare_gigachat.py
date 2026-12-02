"""Run from the repository root with python -m scripts.compare_gigachat."""
import argparse
import json
import random
from pathlib import Path

from label_audit.config import load_env
from label_audit.evaluation import evaluate_ranking, load_gold
from label_audit.models import load_taxonomy, parse_csv, records_hash, write_json
from label_audit.provider import OpenAICompatibleProvider

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gigachat_comparison"


def score(actions, order, gold):
    metrics = evaluate_ranking(order, gold, actions, k=20)
    metrics["strict_correct"] = sum(
        decision["action"] == gold[rid]["expected_action"]
        and (decision["action"] == "review" or decision["proposed_label"] in gold[rid]["acceptable_labels"])
        for rid, decision in actions.items()
    )
    return metrics


def run_single(records, taxonomy, model):
    provider = OpenAICompatibleProvider(ROOT / "runtime/gigachat_comparison_cache", max_calls=150)
    if not (provider.is_gigachat and provider.model == model):
        raise ValueError("Для сравнения требуются одинаковые модель, данные и инструкция.")
    actions = {}
    labels = {item["id"] for item in taxonomy["classes"]}
    for record in records:
        decision = provider.ask("single_audit", {"text": record.text, "current_label": record.label,
                                "classes": taxonomy["classes"], "rules": taxonomy["rules"]})
        action, label = decision["action"], decision["proposed_label"]
        if not ((action == "keep" and label == record.label)
                or (action == "change" and label in labels and label != record.label)
                or (action == "review" and label is None)):
            decision = {**decision, "raw_response": decision, "action": "review",
                        "proposed_label": None, "confidence": 0.0, "reason": "Нарушен контракт ответа"}
        actions[record.id] = decision
    return actions, provider.usage()


def main():
    parser = argparse.ArgumentParser(description="Сравнить способы аудита на new_requests.csv")
    parser.add_argument("--score-only", action="store_true", help="Оценить сохранённые ответы без API")
    args = parser.parse_args()
    taxonomy = load_taxonomy(ROOT / "data/taxonomy.json")
    records = parse_csv((ROOT / "data/new_requests.csv").read_text(encoding="utf-8-sig"), taxonomy)
    multi = json.loads((ROOT / "results/gigachat2_new_requests/report.json").read_text())
    if multi["data_sha256"] != records_hash(records) or multi["taxonomy"] != taxonomy:
        raise ValueError("Различаются данные или инструкция.")
    if args.score_only:
        actions = json.loads((OUT / "single_predictions.json").read_text())
        usage = json.loads((OUT / "metrics.json").read_text())["single_run_usage"]
    else:
        load_env(ROOT / ".env")
        actions, usage = run_single(records, taxonomy, multi["usage"]["model"])
        write_json(OUT / "single_predictions.json", actions)
    priority = {"change": 0, "review": 1, "keep": 2}
    def rank_by_decision(decisions):
        return sorted(decisions, key=lambda rid: (
            priority[decisions[rid]["action"]], -decisions[rid]["confidence"], rid))

    single_order = rank_by_decision(actions)
    multi_actions = {row["id"]: row["decision"] for row in multi["findings"]}
    multi_order = multi["queue"]["selected_ids"] + multi["queue"]["remaining_ids"]
    multi_order += sorted(set(actions) - set(multi_order))
    gold = load_gold(ROOT / "evaluation/new_requests_gold.json")

    def disagreement(row):
        return max((n["similarity"] for n in row["consistency"]["neighbors"]
                    if n["label"] != row["label"]), default=0)

    neighbors = sorted(multi["findings"], key=lambda row: (-disagreement(row), row["id"]))
    neighbor_metrics = evaluate_ranking([row["id"] for row in neighbors], gold, {}, k=20)
    random_hits = []
    for seed in range(100):
        order = sorted(actions)
        random.Random(seed).shuffle(order)
        random_hits.append(evaluate_ranking(order, gold, {}, k=20)["errors_found_at_k"])
    write_json(OUT / "metrics.json", {"data_sha256": records_hash(records), "model": multi["usage"]["model"],
               "single": score(actions, single_order, gold), "multi": score(multi_actions, multi_order, gold),
               "multi_same_ranking": score(multi_actions, rank_by_decision(multi_actions), gold),
               "neighbors": neighbor_metrics, "random_mean_errors_at_20": sum(random_hits) / len(random_hits),
               "single_run_usage": usage, "multi_run_usage": multi["usage"]})


if __name__ == "__main__":
    main()
