"""
Goal-Based Financial Planning Monte Carlo Engine.

Reproducible, vectorized Monte Carlo simulation for probabilistic goal-based
financial planning, with sequential goal liquidation and a hand-implemented
(non-library) Box-Muller transform for Gaussian return sampling.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np


@dataclass
class Goal:
    name: str
    current_value: float
    target_year: int


@dataclass
class RiskProfile:
    """Mean and volatility of annual return for one risk category."""
    mean_return: float
    volatility: float


def box_muller_transform(mean: float, volatility: float, shape: tuple, rng: np.random.Generator) -> np.ndarray:
    """
    Hand-implemented, vectorized Box-Muller transform.

    Generates an array of `shape` i.i.d. draws from N(mean, volatility^2) by
    transforming pairs of Uniform(0,1] draws, exactly as in the scalar
    formulation: Z1 = sqrt(-2 ln U1) cos(2*pi*U2), Z2 = sqrt(-2 ln U1) sin(2*pi*U2).
    Not a call to np.random.normal — the transform itself is implemented here.
    """
    n = int(np.prod(shape))
    m = (n + 1) // 2  # Box-Muller yields 2 normals per pair of uniforms
    u1 = 1.0 - rng.random(m)  # avoid exact 0.0 (log domain error)
    u2 = 1.0 - rng.random(m)
    r = np.sqrt(-2.0 * np.log(u1))
    theta = 2.0 * np.pi * u2
    z = np.empty(2 * m)
    z[0::2] = r * np.cos(theta)
    z[1::2] = r * np.sin(theta)
    z = z[:n].reshape(shape)
    return mean + volatility * z


def run_simulation(
    goals: list[Goal],
    current_savings: float,
    monthly_contribution: float,
    contribution_growth_rate: float,
    risk_weights: dict,          # {"conservative": w_c, "moderate": w_m, "aggressive": w_a}, sums to 1
    risk_profiles: dict,         # {"conservative": RiskProfile, "moderate": RiskProfile, "aggressive": RiskProfile}
    inflation_rate: float,
    n_simulations: int,
    seed: Optional[int] = None,
    current_year: Optional[int] = None,
) -> dict:
    """
    Run the full Monte Carlo goal-based planning simulation.

    Returns a dict with:
      - "goal_success": list of {name, inflated_target, target_year, success_probability}
      - "percentile_paths": {"p5": [...], "p50": [...], "p95": [...]}, each a
        list of {"year": int, "value": float} across the simulation horizon.
    """
    rng = np.random.default_rng(seed)
    current_year = current_year or datetime.now().year
    annual_contribution = monthly_contribution * 12

    prepared_goals = []
    for g in goals:
        years_to_goal = g.target_year - current_year
        if years_to_goal < 0:
            continue
        inflated_target = g.current_value * ((1 + inflation_rate) ** years_to_goal)
        prepared_goals.append({
            "name": g.name,
            "years_to_goal": years_to_goal,
            "target_year": g.target_year,
            "inflated_target": inflated_target,
            "success_count": 0,
        })
    prepared_goals.sort(key=lambda x: x["years_to_goal"])

    if not prepared_goals:
        return {"goal_success": [], "percentile_paths": {"p5": [], "p50": [], "p95": []}}

    horizon = max(g["years_to_goal"] for g in prepared_goals)

    # Pre-generate all returns for all paths and years at once (vectorized).
    shape = (n_simulations, horizon)
    returns_by_class = {
        cls: box_muller_transform(rp.mean_return, rp.volatility, shape, rng)
        for cls, rp in risk_profiles.items()
    }
    blended_returns = sum(risk_weights[cls] * returns_by_class[cls] for cls in risk_weights)

    contributions = annual_contribution * (1 + contribution_growth_rate) ** np.arange(horizon)

    all_paths = np.zeros((n_simulations, horizon + 1))
    all_paths[:, 0] = current_savings

    goals_by_year: dict[int, list[int]] = {}
    for idx, g in enumerate(prepared_goals):
        goals_by_year.setdefault(g["years_to_goal"], []).append(idx)

    success_flags = np.zeros((n_simulations, len(prepared_goals)), dtype=bool)
    portfolio = all_paths[:, 0].copy()

    for t in range(1, horizon + 1):
        portfolio = portfolio * (1 + blended_returns[:, t - 1]) + contributions[t - 1]
        portfolio = np.maximum(0.0, portfolio)

        # Sequential goal liquidation: on success, deduct the goal amount
        # from the portfolio before continuing simulation.
        if t in goals_by_year:
            for idx in goals_by_year[t]:
                target = prepared_goals[idx]["inflated_target"]
                met = portfolio >= target
                success_flags[:, idx] = met
                portfolio = np.where(met, portfolio - target, portfolio)

        all_paths[:, t] = portfolio

    for idx, g in enumerate(prepared_goals):
        g["success_count"] = int(success_flags[:, idx].sum())

    goal_success = [{
        "name": g["name"],
        "inflated_target": round(g["inflated_target"], 2),
        "target_year": g["target_year"],
        "success_probability": round((g["success_count"] / n_simulations) * 100, 2),
    } for g in prepared_goals]

    p5 = np.percentile(all_paths, 5, axis=0)
    p50 = np.percentile(all_paths, 50, axis=0)
    p95 = np.percentile(all_paths, 95, axis=0)
    years = [current_year + t for t in range(horizon + 1)]
    percentile_paths = {
        "p5": [{"year": y, "value": round(float(v), 2)} for y, v in zip(years, p5)],
        "p50": [{"year": y, "value": round(float(v), 2)} for y, v in zip(years, p50)],
        "p95": [{"year": y, "value": round(float(v), 2)} for y, v in zip(years, p95)],
    }

    return {"goal_success": goal_success, "percentile_paths": percentile_paths}


if __name__ == "__main__":
    goals = [
        Goal(name="Child Education Fund", current_value=3_000_000, target_year=2040),
        Goal(name="House Purchase", current_value=10_000_000, target_year=2048),
    ]
    risk_weights = {"conservative": 0.2, "moderate": 0.5, "aggressive": 0.3}
    risk_profiles = {
        "conservative": RiskProfile(mean_return=0.08, volatility=0.04),
        "moderate": RiskProfile(mean_return=0.09, volatility=0.10),
        "aggressive": RiskProfile(mean_return=0.12, volatility=0.18),
    }
    result = run_simulation(
        goals=goals, current_savings=800_000, monthly_contribution=20_000,
        contribution_growth_rate=0.07, risk_weights=risk_weights, risk_profiles=risk_profiles,
        inflation_rate=0.06, n_simulations=20_000, seed=123, current_year=2026,
    )
    for g in result["goal_success"]:
        print(g)
    print("Final median wealth:", result["percentile_paths"]["p50"][-1])
