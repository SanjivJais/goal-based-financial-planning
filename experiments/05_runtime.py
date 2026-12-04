"""Section 6.5 Runtime: loop engine vs vectorized engine. NOTE: absolute times depend on the machine."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time, platform
from gbmc.engine import run_simulation, Goal
from gbmc.reference_loop import run_simulation_loop
from experiments.config import *

REPEATS = 3
def best(f):
    ts = []
    for _ in range(REPEATS):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return min(ts)

out = [f"Machine: {platform.processor() or platform.machine()} | Python {platform.python_version()}"]
out.append(f"{'N':>7} {'H':>3} | {'loop (s)':>9} | {'vectorized (s)':>14} | speedup")
for N, goals in [(1000, GOALS_HOUSE), (5000, GOALS_HOUSE), (15000, GOALS_HOUSE),
                 (15000, [Goal("Retirement", 25_000_000, 2066)]), (50000, [Goal("Retirement", 25_000_000, 2066)])]:
    H = max(g.target_year for g in goals) - CURRENT_YEAR
    kw = base_kwargs(goals)
    tl = best(lambda: run_simulation_loop(n_simulations=N, seed=1, **kw))
    tv = best(lambda: run_simulation(n_simulations=N, seed=1, **kw))
    out.append(f"{N:7d} {H:3d} | {tl:9.3f} | {tv:14.4f} | {tl/tv:5.1f}x")
print("\n".join(out)); open("results/05_runtime.txt", "w").write("\n".join(out) + "\n")
