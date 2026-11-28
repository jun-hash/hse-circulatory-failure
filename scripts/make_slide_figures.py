"""Task 2 발표용 요약 그림: 경보 리드타임, lactate 절제 실험 (output/prediction csv에서 읽음).

실행: 레포 루트에서 `uv run python scripts/make_slide_figures.py`
출력: output/figures/pred_lead_time.png, output/figures/pred_ablation_lactate.png
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import viz
out = pathlib.Path("output")
a = pd.read_csv(out / "prediction/alarm_metrics.csv").set_index("model")
fig, ax = plt.subplots(figsize=(8, 4.6))
cats = ["Any alarm in\nprior 8 h", "First alarm\n≥ 2 h ahead", "First alarm\n≥ 4 h ahead"]
cols = [("event_recall", ""), ("event_recall_lead_2h", "_lead_2h"), ("event_recall_lead_4h", "_lead_4h")]
x = np.arange(3); w = 0.26
for j, (m, c) in enumerate([("logistic", viz.SERIES[0]), ("lightgbm", viz.SERIES[7]), ("grud", viz.SERIES[6])]):
    vals = [a.loc[m, k] * 100 for k, _ in cols]
    lo = [a.loc[m, f"{k}_lo"] * 100 for k, _ in cols]; hi = [a.loc[m, f"{k}_hi"] * 100 for k, _ in cols]
    ax.bar(x + (j - 1) * w, vals, w * 0.92, color=c, label=viz.MODEL_NAMES[m],
           yerr=[np.subtract(vals, lo), np.subtract(hi, vals)], capsize=3, error_kw={"elinewidth": 1, "ecolor": viz.INK2})
    for xi, v in zip(x + (j - 1) * w, vals):
        ax.text(xi, 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=10, color="white", fontweight="bold")
ax.set_xticks(x, cats, fontsize=11); ax.set_ylim(0, 85); ax.set_ylabel("Share of 179 test onsets (%)")
ax.set_title("Event recall by lead time (95% CI, 4-h alarm silencing)"); ax.legend(frameon=False, ncol=3, loc="upper right")
ax.grid(axis="x", visible=False)
viz.save(fig, out / "figures/pred_lead_time.png")

ab = pd.read_csv(out / "prediction/metrics_ablation_no_lactate.csv")
fig, ax = plt.subplots(figsize=(8, 4.6))
subs = ["all test hours", "fully normal", "lactate ≥ 2 only"]; names = ["All test hours", "All criteria normal", "Lactate ≥ 2 only"]
for j, (m, c, lab) in enumerate([("lightgbm", viz.SERIES[7], "LightGBM (all features)"), ("lightgbm_no_lactate", viz.MUTED, "Without lactate features")]):
    r = ab[ab.model == m].set_index("subset").loc[subs]
    xs = np.arange(3) + (j - 0.5) * 0.36
    ax.bar(xs, r.auroc, 0.33, color=c, label=lab, yerr=[r.auroc - r.auroc_lo, r.auroc_hi - r.auroc], capsize=3, error_kw={"elinewidth": 1, "ecolor": viz.INK2})
    for xi, v in zip(xs, r.auroc):
        ax.text(xi, 0.515, f"{v:.3f}", ha="center", va="bottom", fontsize=10, color="white", fontweight="bold")
ax.set_xticks(np.arange(3), names, fontsize=11); ax.set_ylim(0.5, 1.0); ax.set_ylabel("Test AUROC (95% CI)")
ax.set_title("Removing lactate lowers overall AUROC, not within-state AUROC"); ax.legend(frameon=False, loc="upper right")
ax.grid(axis="x", visible=False)
viz.save(fig, out / "figures/pred_ablation_lactate.png")
print("ok")
