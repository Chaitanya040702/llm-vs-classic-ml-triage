"""Bar chart of accuracy by method, from results/metrics.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"nearest_example": "Copy the most similar\npast message", "classic": "Simple model\n(TF-IDF + logistic regression)",
         "llm_zero_shot": "LLM, topic list only", "llm_with_examples": "LLM + 10 similar\npast messages"}

m = json.loads((ROOT / "results/metrics.json").read_text())
rows = [(NAMES[k], v["accuracy_pct"]) for k, v in m["methods"].items() if k in NAMES]
fig, ax = plt.subplots(figsize=(8, 0.8 + 0.75 * len(rows)))
bars = ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], 0.55, color="#257de0")
ax.bar_label(bars, fmt="%.1f%%", padding=4, color="#191919")
ax.set_xlim(0, 100)
ax.set_xticks([])
for s in ["top", "right", "bottom"]:
    ax.spines[s].set_visible(False)
ax.set_title(f"Messages sorted correctly ({m['messages']} test messages, {m['topics']} topics)", loc="left", fontweight="bold")
fig.savefig(ROOT / "images/accuracy.png", dpi=150, bbox_inches="tight", facecolor="white")
