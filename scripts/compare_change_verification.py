"""Score a verify_changes audit against the archived GigaChat run on the same input."""
import argparse
import json
from pathlib import Path

from label_audit.agents.queue import QueueAgent
from label_audit.evaluation import load_gold
from label_audit.models import write_json
from scripts.compare_gigachat import ROOT, OUT, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    base = json.loads((ROOT / "results/gigachat2_new_requests/report.json").read_text())
    checked = json.loads(args.report.read_text())
    if not (checked["arbitration"] == "verify_changes" and checked["data_sha256"] == base["data_sha256"]
            and checked["taxonomy"] == base["taxonomy"] and checked["usage"]["model"] == base["usage"]["model"]
            and not checked["feedback"]):
        raise ValueError("Для сравнения нужны два исходных прогона на одинаковых данных и модели.")
    gold = load_gold(ROOT / "evaluation/new_requests_gold.json")
    result = {"usage": checked["usage"], "data_sha256": checked["data_sha256"]}
    for name, run in [("before", base), ("after", checked)]:
        actions = {r["id"]: r["decision"] for r in run["findings"]}
        queue = QueueAgent().run(run["findings"], None, goal="errors", budget=20)
        order = queue["selected_ids"] + queue["remaining_ids"]
        order.extend(sorted(set(actions) - set(order)))
        metrics = score(actions, order, gold)
        changes = [rid for rid, d in actions.items() if d["action"] == "change"]
        metrics["proposals"] = len(changes)
        metrics["correct_changes"] = sum(gold[i]["is_label_error"] and actions[i]["proposed_label"]
                                         in gold[i]["acceptable_labels"] for i in changes)
        metrics["changes_on_clean"] = sum(not gold[i]["needs_review"] for i in changes)
        result[name] = metrics
    result["verified_decisions"] = {e["record_id"]: e["result"] for e in checked["trace"]
                                    if e["agent"] == "verify_change"}
    write_json(OUT / "change_verification.json", result)


if __name__ == "__main__":
    main()
