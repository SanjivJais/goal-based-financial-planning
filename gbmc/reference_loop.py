"""
Reference implementation: a straightforward per-path Python-loop
version of the engine (scalar Box-Muller, nested for-loops over paths and years).

It exists ONLY to (a) cross-check the vectorized engine in gbmc/engine.py and
(b) provide the baseline for the runtime comparison. It is deliberately simple
and slow.
"""
import math
import random
import numpy as np


class _ScalarBoxMuller:
    """Scalar Box-Muller that caches the second variate of each pair."""
    def __init__(self, seed=None):
        self._rng = random.Random(seed)
        self._extra = None

    def normal(self, mu, sigma):
        if self._extra is not None:
            z, self._extra = self._extra, None
        else:
            u1 = 1.0 - self._rng.random()
            u2 = 1.0 - self._rng.random()
            r = math.sqrt(-2.0 * math.log(u1))
            theta = 2.0 * math.pi * u2
            z, self._extra = r * math.cos(theta), r * math.sin(theta)
        return mu + z * sigma


def run_simulation_loop(goals, current_savings, monthly_contribution, contribution_growth_rate,
                        risk_weights, risk_profiles, inflation_rate, n_simulations,
                        seed=None, current_year=2026):
    """Loop-based engine. Same inputs as gbmc.engine.run_simulation. Returns (success_probs, paths)."""
    gen = _ScalarBoxMuller(seed)
    annual_contribution = monthly_contribution * 12
    prepared = []
    for g in goals:
        t = g.target_year - current_year
        if t < 0:
            continue
        prepared.append({"name": g.name, "t": t, "fv": g.current_value * (1 + inflation_rate) ** t, "ok": 0})
    prepared.sort(key=lambda x: x["t"])
    horizon = max(g["t"] for g in prepared)
    paths = np.zeros((n_simulations, horizon + 1))
    paths[:, 0] = current_savings
    for i in range(n_simulations):
        contrib = annual_contribution
        value = current_savings
        for y in range(1, horizon + 1):
            r = sum(risk_weights[c] * gen.normal(rp.mean_return, rp.volatility)
                    for c, rp in risk_profiles.items())
            value = max(0.0, value * (1 + r) + contrib)
            for g in prepared:
                if g["t"] == y and value >= g["fv"]:
                    g["ok"] += 1
                    value -= g["fv"]
            paths[i, y] = value
            contrib *= (1 + contribution_growth_rate)
    probs = {g["name"]: 100.0 * g["ok"] / n_simulations for g in prepared}
    return probs, paths
