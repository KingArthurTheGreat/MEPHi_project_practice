"""Replay both arbitration policies using identical cached GigaChat responses."""
from label_audit.config import load_env
from label_audit.evaluation import load_gold
from label_audit.models import load_taxonomy, parse_csv, write_json
from label_audit.pipeline import run_audit
from scripts.compare_gigachat import OUT, ROOT, score
from scripts.compare_orchestrators import CachedGigaChat


class ReplayProvider(CachedGigaChat):
    tokens = 0

    def read_cached_response(self, path):
        response = super().read_cached_response(path)
        self.tokens += response["usage"]["prompt_tokens"] + response["usage"]["completion_tokens"]
        return response


def main():
    load_env(ROOT / ".env")
    taxonomy = load_taxonomy(ROOT / "data/taxonomy.json")
    records = parse_csv((ROOT / "data/new_requests.csv").read_text(encoding="utf-8-sig"), taxonomy)
    runs = {}
    for policy in ("full", "selective"):
        provider = ReplayProvider(ROOT / "runtime/cache")
        run = run_audit(records, taxonomy, provider, arbitration=policy)
        actions = {row["id"]: row["decision"] for row in run["findings"]}
        order = run["queue"]["selected_ids"] + run["queue"]["remaining_ids"]
        order.extend(sorted(set(actions) - set(order)))
        runs[policy] = (run, actions, order, provider.tokens)

    gold = load_gold(ROOT / "evaluation/new_requests_gold.json")
    report = {}
    for policy, (run, actions, order, tokens) in runs.items():
        report[policy] = {
            "metrics": score(actions, order, gold),
            "model_requests": run["usage"]["cache_hits"],
            "tokens_from_recorded_responses": tokens,
            "skipped_arbitrations": sum(e["agent"] == "keep_existing" for e in run["trace"]),
        }
    full, selective = runs["full"][1], runs["selective"][1]
    report["changed_decisions"] = [
        {"id": rid, "full": full[rid], "selective": selective[rid], "expected": gold[rid]["expected_action"]}
        for rid in full if any(full[rid][key] != selective[rid][key] for key in ("action", "proposed_label"))
    ]
    write_json(OUT / "arbitration.json", report)


if __name__ == "__main__":
    main()
