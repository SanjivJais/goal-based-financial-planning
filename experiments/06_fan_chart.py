"""Percentile fan chart for the baseline two-goal scenario."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gbmc.engine import run_simulation
from experiments.config import *


res = run_simulation(n_simulations=30_000, seed=42, **base_kwargs(GOALS_TWO))
pp = res["percentile_paths"]
yrs = [d["year"] for d in pp["p50"]]
p5, p50, p95 = ([d["value"] for d in pp[k]] for k in ("p5", "p50", "p95"))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.fill_between(yrs, p5, p95, alpha=0.2, color="tab:blue", label="5th-95th percentile range")
ax.plot(yrs, p50, color="tab:blue", lw=2, label="Median (50th percentile)")
ax.plot(yrs, p5, color="tab:blue", lw=0.8, ls="--"); ax.plot(yrs, p95, color="tab:blue", lw=0.8, ls="--")
for g in GOALS_TWO:
    ax.axvline(g.target_year, color="gray", ls=":", lw=1)
    ax.annotate(g.name, xy=(g.target_year, ax.get_ylim()[1]), rotation=90, va="top", ha="right", fontsize=8, color="gray")
ax.set_xlabel("Year"); ax.set_ylabel("Portfolio Value (NPR)"); ax.set_title("Percentile Fan Chart: Simulated Portfolio Trajectories")
ax.legend(loc="upper left", fontsize=9); ax.ticklabel_format(style="plain", axis="y")
fig.tight_layout(); fig.savefig("figures/percentile_fan_chart.png", dpi=150)
print("saved figures/percentile_fan_chart.png")
