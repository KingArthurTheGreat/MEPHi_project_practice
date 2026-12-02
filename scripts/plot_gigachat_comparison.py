"""Render the saved comparison. Requires matplotlib."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

OUT = Path(__file__).resolve().parents[1] / "results/gigachat_comparison"


def main():
    data = json.loads((OUT / "metrics.json").read_text())
    parity = json.loads((OUT / "orchestrators.json").read_text())
    if not parity["cached_gigachat"]["matches_archived_run"]:
        raise ValueError("Для третьей серии требуется проверка эквивалентности.")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.subplots_adjust(left=.21, right=.97, top=.7, bottom=.22, wspace=.28)
    fig.text(.035, .91, "Аудит разметки с GigaChat-2", fontsize=22, weight="bold")
    fig.text(.035, .82, "120 синтетических обращений   ·   25 ошибочных меток   ·   очередь из 20 строк",
             fontsize=11, color="#455366")
    for i, (axis, key, title, maximum) in enumerate(zip(
        axes, ["errors_found_at_k", "strict_correct"],
        ["Ошибок в первых 20", "Верных решений из 120"], [20, 120]
    )):
        values = [data[method][key] for method in ("single", "multi", "multi")]
        bars = axis.barh(range(3), values, height=.55, color=["#4876a6", "#16796d", "#16796d"])
        axis.bar_label(bars, padding=4, fontsize=11, weight="bold")
        axis.set(xlim=(0, maximum), yticks=range(3))
        axis.set_yticklabels(["Одиночная LLM", "Пять агентов", "Они же с LangGraph"] if i == 0 else [])
        axis.invert_yaxis()
        axis.set_title(title, fontsize=13, loc="left")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        axis.grid(axis="x", color="#e2e8ee")
        axis.set_axisbelow(True)
        axis.tick_params(length=0, pad=5)
        axis.spines[:].set_visible(False)
    fig.text(.035, .065, "LangGraph воспроизвёл сохранённые ответы пяти агентов. Эталоны синтетические.",
             fontsize=10, color="#455366")
    fig.savefig(OUT / "comparison.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
