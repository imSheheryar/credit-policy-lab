"""Build the LinkedIn hero image (1200x627) from the pipeline artifacts.

Run after `make all`:  python linkedin/make_hero.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "linkedin" / "hero.png"

s = json.loads((ART / "policy_summary.json").read_text())
e = json.loads((ART / "experiments.json").read_text())
tab = {r["policy"]: r for r in s["leaderboard"]}
lp, hist, orc = tab["lp_guardrails"], tab["historical"], tab["oracle_lp"]
uplift = lp["true_value"] - hist["true_value"]
cuped = {r["estimator"]: r for r in e["cuped"]["table"]}
var_red = cuped["CUPED (3-month spend)"]["var_reduction_pct"]
heur_profit = tab["heuristic_scorecard"]["forced_total_profit_uplift_pct"]

BG, FG, MUTED, ACC = "#0b1220", "#f9fafb", "#9ca3af", "#34d399"
fig = plt.figure(figsize=(12, 6.27), dpi=100)
fig.patch.set_facecolor(BG)
fig.text(0.04, 0.86, "Credit Policy Lab", color=FG, fontsize=30, fontweight="bold")
fig.text(0.04, 0.75, "Dynamic credit-limit & promo-APR policy under risk and interference",
         color=MUTED, fontsize=15)
fig.text(0.04, 0.68, "Causal ML  |  Off-policy evaluation  |  Constrained optimisation  |  Production MLOps",
         color=MUTED, fontsize=11.5)
kpis = [
    (f"+{uplift:.1f} NT$", "per account-month, causal policy vs today\n(simulator ground truth)"),
    (f"{var_red:.0f}%", "CUPED variance reduction\n(77k -> 14k users per arm)"),
    (f"+{100 * heur_profit:.0f}%", "portfolio profit, 6-cycle rollout\nconservative policy vs today"),
]
for i, (big, small) in enumerate(kpis):
    x = 0.04 + i * 0.33
    fig.text(x, 0.53, big, color=ACC, fontsize=30, fontweight="bold")
    fig.text(x, 0.43, small, color=FG, fontsize=11, va="top")
img = Image.open(ROOT / "reports" / "figures" / "10_policy_leaderboard.png").convert("RGB")
ax = fig.add_axes([0.04, 0.02, 0.92, 0.22])
ax.imshow(img)
ax.axis("off")
fig.savefig(OUT, dpi=100, facecolor=BG)
print("saved", OUT)
