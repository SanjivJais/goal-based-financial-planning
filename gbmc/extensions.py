"""
Extensions to the core engine (engine.py) for sensitivity analysis:
  1. Correlated risk-class returns (Cholesky decomposition of an assumed
     correlation matrix), vs. the baseline independence assumption.
  2. Fat-tailed (Student-t) returns, vs. the baseline Gaussian assumption.
  3. Formal convergence analysis with Monte Carlo standard error bars.

All added parameters (correlation matrix, degrees of freedom) are explicitly
illustrative / literature-typical, not fitted to a specific real dataset.
This is disclosed in the paper's methodology and limitations sections.
"""
import numpy as np
from gbmc.engine import box_muller_transform, Goal, RiskProfile


# --- Extension 1: correlated returns via Cholesky decomposition ---

def correlated_returns(risk_profiles: dict, corr_matrix: np.ndarray, shape: tuple, rng: np.random.Generator) -> dict:
    """
    Draw correlated returns for the risk classes in risk_profiles (order
    matters: must match the row/col order of corr_matrix), using a
    Cholesky decomposition of the (assumed, illustrative) correlation matrix
    applied to independent standard normals from our own Box-Muller.
    """
    classes = list(risk_profiles.keys())
    k = len(classes)
    n = int(np.prod(shape))

    L = np.linalg.cholesky(corr_matrix)  # corr_matrix must be positive semi-definite

    # k independent standard normal draws, using our own hand-rolled transform
    z = np.stack([box_muller_transform(0.0, 1.0, (n,), rng) for _ in range(k)], axis=0)  # (k, n)
    correlated_z = L @ z  # (k, n), now correlated standard normals

    result = {}
    for i, cls in enumerate(classes):
        rp = risk_profiles[cls]
        result[cls] = (rp.mean_return + rp.volatility * correlated_z[i]).reshape(shape)
    return result


# --- Extension 2: fat-tailed (Student-t) returns ---

def student_t_matrix(mean: float, volatility: float, df: int, shape: tuple, rng: np.random.Generator) -> np.ndarray:
    """
    Hand-rolled Student-t draws: T = Z / sqrt(V/df), where Z ~ N(0,1) and
    V ~ chi-squared(df) is built as the sum of df squared standard normals
    (all from our own box_muller_transform, not a library t-distribution).

    T is then rescaled by sqrt((df-2)/df) so its variance matches `volatility`
    exactly, isolating the effect of excess kurtosis (heavier tails) from any
    change in overall spread -- a fair comparison against the Gaussian baseline.
    """
    assert df > 2, "df must be > 2 for finite variance"
    n = int(np.prod(shape))
    z = box_muller_transform(0.0, 1.0, (n,), rng)
    chi_sq = sum(box_muller_transform(0.0, 1.0, (n,), rng) ** 2 for _ in range(df))
    t = z / np.sqrt(chi_sq / df)
    t_standardized = t * np.sqrt((df - 2) / df)  # unit variance, heavy tails preserved
    return (mean + volatility * t_standardized).reshape(shape)


# --- Shared simulation core, parameterized by a pre-built blended-returns matrix ---
# (extracted from run_simulation so all three variants -- baseline, correlated,
#  fat-tailed -- share identical compounding/liquidation logic and only differ
#  in how the return matrix was generated)

def _simulate_from_returns(goals, current_savings, monthly_contribution, contribution_growth_rate,
                            blended_returns, inflation_rate, current_year):
    n_simulations, horizon = blended_returns.shape
    annual_contribution = monthly_contribution * 12

    prepared_goals = []
    for g in goals:
        years_to_goal = g.target_year - current_year
        if years_to_goal < 0 or years_to_goal > horizon:
            continue
        inflated_target = g.current_value * ((1 + inflation_rate) ** years_to_goal)
        prepared_goals.append({"name": g.name, "years_to_goal": years_to_goal,
                                "target_year": g.target_year, "inflated_target": inflated_target, "success_count": 0})
    prepared_goals.sort(key=lambda x: x["years_to_goal"])

    contributions = annual_contribution * (1 + contribution_growth_rate) ** np.arange(horizon)
    all_paths = np.zeros((n_simulations, horizon + 1))
    all_paths[:, 0] = current_savings

    goals_by_year = {}
    for idx, g in enumerate(prepared_goals):
        goals_by_year.setdefault(g["years_to_goal"], []).append(idx)

    success_flags = np.zeros((n_simulations, len(prepared_goals)), dtype=bool)
    portfolio = all_paths[:, 0].copy()
    # Portfolio value immediately BEFORE each goal is evaluated/liquidated. Needed for tail metrics:
    # post-liquidation wealth is a poor risk measure because successful paths drop to a small remainder.
    funding_ratio = {}

    for t in range(1, horizon + 1):
        portfolio = portfolio * (1 + blended_returns[:, t - 1]) + contributions[t - 1]
        portfolio = np.maximum(0.0, portfolio)
        if t in goals_by_year:
            for idx in goals_by_year[t]:
                target = prepared_goals[idx]["inflated_target"]
                funding_ratio[prepared_goals[idx]["name"]] = portfolio / target
                met = portfolio >= target
                success_flags[:, idx] = met
                portfolio = np.where(met, portfolio - target, portfolio)
        all_paths[:, t] = portfolio

    for idx, g in enumerate(prepared_goals):
        g["success_count"] = int(success_flags[:, idx].sum())

    goal_success = [{"name": g["name"], "success_probability": round((g["success_count"] / n_simulations) * 100, 2)}
                     for g in prepared_goals]
    return {"goal_success": goal_success, "all_paths": all_paths, "funding_ratio": funding_ratio}


def simulate_baseline(goals, current_savings, monthly_contribution, contribution_growth_rate,
                       risk_weights, risk_profiles, inflation_rate, n_simulations, horizon, seed, current_year):
    rng = np.random.default_rng(seed)
    shape = (n_simulations, horizon)
    returns_by_class = {cls: box_muller_transform(rp.mean_return, rp.volatility, shape, rng)
                         for cls, rp in risk_profiles.items()}
    blended = sum(risk_weights[cls] * returns_by_class[cls] for cls in risk_weights)
    return _simulate_from_returns(goals, current_savings, monthly_contribution, contribution_growth_rate,
                                   blended, inflation_rate, current_year)


def simulate_correlated(goals, current_savings, monthly_contribution, contribution_growth_rate,
                         risk_weights, risk_profiles, corr_matrix, inflation_rate, n_simulations, horizon, seed, current_year):
    rng = np.random.default_rng(seed)
    shape = (n_simulations, horizon)
    returns_by_class = correlated_returns(risk_profiles, corr_matrix, shape, rng)
    blended = sum(risk_weights[cls] * returns_by_class[cls] for cls in risk_weights)
    return _simulate_from_returns(goals, current_savings, monthly_contribution, contribution_growth_rate,
                                   blended, inflation_rate, current_year)


def simulate_fat_tailed(goals, current_savings, monthly_contribution, contribution_growth_rate,
                         risk_weights, risk_profiles, df, inflation_rate, n_simulations, horizon, seed, current_year):
    rng = np.random.default_rng(seed)
    shape = (n_simulations, horizon)
    returns_by_class = {cls: student_t_matrix(rp.mean_return, rp.volatility, df, shape, rng)
                         for cls, rp in risk_profiles.items()}
    blended = sum(risk_weights[cls] * returns_by_class[cls] for cls in risk_weights)
    return _simulate_from_returns(goals, current_savings, monthly_contribution, contribution_growth_rate,
                                   blended, inflation_rate, current_year)
