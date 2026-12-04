"""Single source of truth for every scenario/parameter used in the paper."""
import numpy as np
from gbmc.engine import Goal, RiskProfile

CURRENT_YEAR = 2026   # fixed (not datetime.now()) so results never drift with the calendar

GOAL_EDU = Goal(name="Child Education Fund", current_value=3_000_000, target_year=2040)
GOAL_HOUSE = Goal(name="House Purchase", current_value=10_000_000, target_year=2048)
GOALS_TWO = [GOAL_EDU, GOAL_HOUSE]
GOALS_HOUSE = [GOAL_HOUSE]

CURRENT_SAVINGS = 800_000
MONTHLY_CONTRIBUTION = 20_000
CONTRIBUTION_GROWTH = 0.07
INFLATION = 0.06
HORIZON = 22          # 2048 - 2026

RISK_WEIGHTS = {"conservative": 0.2, "moderate": 0.5, "aggressive": 0.3}
RISK_PROFILES = {
    "conservative": RiskProfile(mean_return=0.08, volatility=0.04),
    "moderate": RiskProfile(mean_return=0.09, volatility=0.10),
    "aggressive": RiskProfile(mean_return=0.12, volatility=0.18),
}
# ILLUSTRATIVE correlation matrix (order: conservative, moderate, aggressive). NOT fitted to data.
CORR = np.array([[1.00, 0.40, 0.25],
                 [0.40, 1.00, 0.70],
                 [0.25, 0.70, 1.00]])
T_DF = 5              # Student-t degrees of freedom (illustrative)


def base_kwargs(goals):
    """Keyword args shared by gbmc.engine.run_simulation and the extension simulators."""
    return dict(goals=goals, current_savings=CURRENT_SAVINGS, monthly_contribution=MONTHLY_CONTRIBUTION,
                contribution_growth_rate=CONTRIBUTION_GROWTH, risk_weights=RISK_WEIGHTS,
                risk_profiles=RISK_PROFILES, inflation_rate=INFLATION, current_year=CURRENT_YEAR)
