"""Section 6.2 Convergence: empirical vs theoretical Monte Carlo standard error. Produces the convergence table and figure."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gbmc.engine import run_simulation
from experiments.config import *

NS = [200, 1000, 5000, 20000, 80000]
R = 20   # independent replications per N
rows, probs_by_n = [], []
for N in NS:
    probs, meds = [], []
    for r in range(R):
        res = run_simulation(n_simulations=N, seed=1000 * N + r, **base_kwargs(GOALS_HOUSE))
        probs.append(res["goal_success"][0]["success_probability"] / 100.0)
        meds.append(res["percentile_paths"]["p50"][-1]["value"])
    probs = np.array(probs); p = probs.mean()
    rows.append((N, p * 100, np.sqrt(p * (1 - p) / N) * 100, probs.std(ddof=1) * 100, np.std(meds, ddof=1)))
    probs_by_n.append(probs * 100)

lines = [f"{'N':>7} | {'p_hat':>8} | {'theory SE':>10} | {'empirical SE':>13} | {'SE(median wealth)':>18}"]
for N, p, th, em, sm in rows:
    lines.append(f"{N:7d} | {p:7.2f}% | {th:9.3f}% | {em:12.3f}% | {sm:18,.0f}")
print("\n".join(lines)); open("results/02_convergence.txt", "w").write("\n".join(lines) + "\n")

means = [r[1] for r in rows]; emp = [r[3] for r in rows]; th = [r[2] for r in rows]
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.errorbar(NS, means, yerr=emp, fmt="o-", capsize=4, color="tab:red", label="Empirical mean ± empirical SE")
ax.errorbar(NS, means, yerr=th, fmt="none", capsize=2, alpha=0.5, color="tab:blue", label="± theoretical binomial SE")
ax.set_xscale("log"); ax.set_xlabel("Number of simulation paths (N)"); ax.set_ylabel("Goal success probability (%)")
ax.set_title("Convergence of Success Probability Estimate"); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig("figures/convergence_analysis.png", dpi=150)
