"""Compare LangGraph with the pre-migration pipeline in Git, with no network calls."""
import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

from label_audit.config import load_env
from label_audit.models import load_taxonomy, parse_csv, write_json
from label_audit.pipeline import run_audit
from label_audit.provider import DemoProvider, OpenAICompatibleProvider


ROOT = Path(__file__).resolve().parents[1]
REVISION = "fe70a38cbc6ea212a84f3b0d7fa61110721b8151"


class CachedGigaChat(OpenAICompatibleProvider):
    def authorization(self):
        raise RuntimeError("Для сравнения нужен сохранённый ответ. Сетевые запросы отключены.")


def main():
    load_env(ROOT / ".env")
    taxonomy = load_taxonomy(ROOT / "data/taxonomy.json")
    records = parse_csv((ROOT / "data/new_requests.csv").read_text(encoding="utf-8-sig"), taxonomy)
    source = subprocess.check_output(["git", "show", f"{REVISION}:label_audit/pipeline.py"], cwd=ROOT)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "pipeline.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("label_audit.previous_pipeline", path)
        previous = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(previous)

    archive = json.loads((ROOT / "results/gigachat2_new_requests/report.json").read_text())
    summary = {"previous_pipeline_commit": REVISION, "records": len(records)}
    fields = ("spec", "findings", "queue", "trace")
    for mode in ("demo", "cached_gigachat"):
        def provider():
            return DemoProvider() if mode == "demo" else CachedGigaChat(ROOT / "runtime/cache")

        old = previous.run_audit(records, taxonomy, provider(), budget=20)
        graph = run_audit(records, taxonomy, provider(), budget=20, queue_goal="coverage")
        identical = {field: old[field] == graph[field] for field in fields}
        summary[mode] = {"identical": identical, "usage": graph["usage"],
                         "old_elapsed_seconds": old["elapsed_seconds"],
                         "graph_elapsed_seconds": graph["elapsed_seconds"]}
        if mode == "cached_gigachat":
            summary[mode]["matches_archived_run"] = all(graph[k] == archive[k] for k in fields)
        if not all(identical.values()) or summary[mode].get("matches_archived_run") is False:
            raise ValueError(f"Обнаружено расхождение в режиме {mode}")
    write_json(ROOT / "results/gigachat_comparison/orchestrators.json", summary)


if __name__ == "__main__":
    main()
