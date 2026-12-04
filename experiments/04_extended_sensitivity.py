"""
Section 6.4 Extended sensitivity: independent-Gaussian vs correlated-Gaussian vs Student-t returns.

Risk metric = FUNDING RATIO at the goal year = (portfolio value just BEFORE the goal is paid) / (inflated target).
Why not terminal wealth? After liquidation, successful paths drop to a small remainder (portfolio - target), so low
percentiles of post-liquidation wealth mostly describe successful paths, not downside risk. The funding ratio is
unaffected by liquidation. Ratio < 1 means failure; ratio < 0.5 means a severe shortfall.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from gbmc.extensions import simulate_baseline, simulate_correlated, simulate_fat_tailed
from experiments.config import *

out = []
def log(s=""): print(s); out.append(s)
def stats(fr):
    return dict(p1=np.percentile(fr, 1), p5=np.percentile(fr, 5), p10=np.percentile(fr, 10), p50=np.percentile(fr, 50),
                p95=np.percentile(fr, 95), shortfall=np.mean(fr < 0.5), success=np.mean(fr >= 1.0))
def run_all(goals, N, seed):
    kw = dict(n_simulations=N, horizon=HORIZON, seed=seed, **base_kwargs(goals))
    return {"independent Gaussian": simulate_baseline(**kw),
            "correlated Gaussian": simulate_correlated(corr_matrix=CORR, **kw),
            f"Student-t (df={T_DF})": simulate_fat_tailed(df=T_DF, **kw)}
HOUSE = "House Purchase"

# (A) Main result: house-only scenario, N=100,000, seed 42
N = 100_000
log(f"(A) House-only scenario, N={N}, seed=42. Funding ratio = pre-liquidation portfolio / inflated target (NPR {GOAL_HOUSE.current_value*(1+INFLATION)**HORIZON:,.0f}).")
log(f"{'model':<24}{'p1':>7}{'p5':>7}{'p10':>7}{'p50':>7}{'p95':>7} | {'P(ratio<0.5)':>13} {'P(success)':>11}")
runs = run_all(GOALS_HOUSE, N, 42); base = None
for name, r in runs.items():
    s = stats(r["funding_ratio"][HOUSE]); base = base or s
    log(f"{name:<24}{s['p1']:7.3f}{s['p5']:7.3f}{s['p10']:7.3f}{s['p50']:7.3f}{s['p95']:7.3f} | {s['shortfall']*100:12.2f}% {s['success']*100:10.2f}%")

# (B) Same comparison in the two-goal scenario (house evaluated after the education goal has been paid)
log(f"\n(B) Two-goal scenario, N={N}, seed=42 (House Purchase funding ratio after education goal paid; also education success).")
for name, r in run_all(GOALS_TWO, N, 42).items():
    s = stats(r["funding_ratio"][HOUSE]); edu = [g for g in r["goal_success"] if g["name"] == GOAL_EDU.name][0]["success_probability"]
    log(f"{name:<24}{s['p1']:7.3f}{s['p5']:7.3f}{s['p10']:7.3f}{s['p50']:7.3f}{s['p95']:7.3f} | {s['shortfall']*100:12.2f}% {s['success']*100:10.2f}%   (education success {edu:.2f}%)")

# (C) Robustness: 10 independent replications (house-only, N=100,000 each): mean +/- SD across seeds
REPS = 10
log(f"\n(C) Robustness over {REPS} independent seeds (house-only, N={N} each): mean (SD across seeds)")
acc = {}
for rep in range(REPS):
    for name, r in run_all(GOALS_HOUSE, N, 5000 + rep).items():
        s = stats(r["funding_ratio"][HOUSE])
        for k, v in s.items(): acc.setdefault(name, {}).setdefault(k, []).append(v)
log(f"{'model':<24}{'p5':>16}{'p1':>16}{'P(ratio<0.5) %':>20}{'P(success) %':>18}")
for name, d in acc.items():
    f = lambda k, m=1: f"{np.mean(d[k])*m:.3f} ({np.std(d[k], ddof=1)*m:.3f})"
    log(f"{name:<24}{f('p5'):>16}{f('p1'):>16}{f('shortfall',100):>20}{f('success',100):>18}")
open("results/04_extended_sensitivity.txt", "w").write("\n".join(out) + "\n")
