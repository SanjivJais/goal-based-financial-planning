"""Section 6.3 Sensitivity: one-at-a-time sweeps around the baseline. Produces the sensitivity table."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gbmc.engine import run_simulation, RiskProfile
from experiments.config import *

N, SEED = 30_000, 7
def run(monthly=MONTHLY_CONTRIBUTION, infl=INFLATION, vol_scale=1.0, weights=RISK_WEIGHTS):
    kw = base_kwargs(GOALS_HOUSE)
    kw.update(monthly_contribution=monthly, inflation_rate=infl, risk_weights=weights,
              risk_profiles={k: RiskProfile(v.mean_return, v.volatility * vol_scale) for k, v in RISK_PROFILES.items()})
    return run_simulation(n_simulations=N, seed=SEED, **kw)["goal_success"][0]["success_probability"]

out = []
def sweep(title, items):
    out.append(f"=== {title} ==="); 
    for label, val in items: out.append(f"  {label:<28} -> {val:6.2f}%")
sweep("Monthly contribution (NPR)", [(f"{m:,}", run(monthly=m)) for m in [10000, 15000, 20000, 25000, 30000, 40000]])
sweep("Inflation rate", [(f"{i:.2f}", run(infl=i)) for i in [0.02, 0.04, 0.06, 0.08, 0.10]])
sweep("Volatility scale (all classes)", [(f"{v:.2f}", run(vol_scale=v)) for v in [0.5, 0.75, 1.0, 1.25, 1.5]])
def w(aw): r = 1 - aw; return {"conservative": r * 0.4, "moderate": r * 0.6, "aggressive": aw}
sweep("Aggressive weight (rest 40/60 cons/mod)", [(f"{a:.2f}", run(weights=w(a))) for a in [0.0, 0.15, 0.30, 0.45, 0.60]])
print("\n".join(out)); open("results/03_sensitivity.txt", "w").write("\n".join(out) + "\n")
