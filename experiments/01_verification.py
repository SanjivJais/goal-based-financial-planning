"""Section 6.1 Verification: zero-volatility check, cross-engine equivalence, seed reproducibility."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gbmc.engine import run_simulation, RiskProfile
from gbmc.extensions import simulate_baseline
from gbmc.reference_loop import run_simulation_loop
from experiments.config import *

out = []
def log(s=""):
    print(s); out.append(s)

# TEST 1: zero volatility -> every path identical, equal to closed-form deterministic compounding
zero = {k: RiskProfile(v.mean_return, 0.0) for k, v in RISK_PROFILES.items()}
kw = base_kwargs(GOALS_TWO); kw["risk_profiles"] = zero
res = run_simulation(n_simulations=50, seed=1, **kw)
blended = sum(RISK_WEIGHTS[c] * zero[c].mean_return for c in RISK_WEIGHTS)
p, c0, expect = CURRENT_SAVINGS, MONTHLY_CONTRIBUTION * 12, []
for t in range(1, HORIZON + 1):
    p = max(0.0, p * (1 + blended) + c0 * (1 + CONTRIBUTION_GROWTH) ** (t - 1))
    for g in GOALS_TWO:
        if g.target_year - CURRENT_YEAR == t and p >= g.current_value * (1 + INFLATION) ** t:
            p -= g.current_value * (1 + INFLATION) ** t
    expect.append(p)
got = [d["value"] for d in res["percentile_paths"]["p50"][1:]]
spread = max(abs(a["value"] - b["value"]) for a, b in zip(res["percentile_paths"]["p5"], res["percentile_paths"]["p95"]))
maxerr = max(abs(a - b) for a, b in zip(got, expect))
log(f"TEST 1 zero-vol: max |engine - closed form| = {maxerr:.4f} NPR (rounding to 2dp); p5-p95 spread = {spread:.4f}")
assert maxerr < 0.01 and spread < 0.01

# TEST 2: statistical equivalence loop engine vs vectorized engine
N = 20_000
probs, paths = run_simulation_loop(n_simulations=N, seed=11, **base_kwargs(GOALS_TWO))
vec = run_simulation(n_simulations=N, seed=12, **base_kwargs(GOALS_TWO))
log("TEST 2 loop vs vectorized (N=20000, independent seeds):")
for g in vec["goal_success"]:
    log(f"   {g['name']}: loop={probs[g['name']]:.2f}%  vectorized={g['success_probability']:.2f}%")
med_loop = np.percentile(paths[:, -1], 50); med_vec = vec["percentile_paths"]["p50"][-1]["value"]
log(f"   final median wealth: loop={med_loop:,.0f} vectorized={med_vec:,.0f} (diff {abs(med_loop-med_vec)/med_loop*100:.2f}%)")

# TEST 3: run_simulation vs extension baseline simulator share identical logic
a = run_simulation(n_simulations=5000, seed=77, **base_kwargs(GOALS_TWO))["goal_success"]
b = simulate_baseline(n_simulations=5000, horizon=HORIZON, seed=77, **base_kwargs(GOALS_TWO))["goal_success"]
same = [x["success_probability"] for x in a] == [y["success_probability"] for y in b]
log(f"TEST 3 run_simulation == simulate_baseline under same seed: {same}"); assert same

# TEST 4: seed reproducibility
r1 = run_simulation(n_simulations=5000, seed=777, **base_kwargs(GOALS_TWO))
r2 = run_simulation(n_simulations=5000, seed=777, **base_kwargs(GOALS_TWO))
log(f"TEST 4 same seed -> identical output: {r1 == r2}"); assert r1 == r2

# TEST 5: Box-Muller moments
from gbmc.engine import box_muller_transform
z = box_muller_transform(0.0, 1.0, (2_000_000,), np.random.default_rng(5))
log(f"TEST 5 Box-Muller (n=2e6): mean={z.mean():+.4f} std={z.std():.4f} excess kurtosis={((z**4).mean()-3):+.4f}")

open("results/01_verification.txt", "w").write("\n".join(out) + "\n")
