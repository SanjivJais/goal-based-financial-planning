# Reproducible Monte Carlo Framework for Goal-Based Financial Planning

[![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25007146.svg)](https://doi.org/10.5281/zenodo.25007146.svg)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24978478)](https://doi.org/10.5281/zenodo.24978478)

Code accompanying the preprint **"A Reproducible Monte Carlo Framework for Probabilistic Goal-Based Financial
Planning with Sequential Goal Liquidation"**.

The engine simulates portfolio trajectories under stochastic returns, evaluates multiple financial goals in
sequence (a goal that is met is *deducted* from the portfolio before simulation continues), and reports goal-success
probabilities and percentile wealth paths. The Gaussian generator (Box-Muller) and its correlated (Cholesky) and
Student-t extensions are implemented directly from their definitions rather than calling a library sampler.
All results are seed-reproducible.

> **Scope note.** Return means, volatilities, the correlation matrix and the Student-t degrees of freedom are
> *illustrative assumptions*, not calibrated to a market dataset. This is a methods/implementation paper, not an
> empirical calibration study.

## Quick start

**Locally:**
```bash
git clone https://github.com/SanjivJais/goal-based-financial-planning
cd goal-based-financial-planning
pip install -r requirements.txt
python run_all.py          # regenerates every table and figure (~30 s)
```

Minimal usage:
```python
from gbmc import Goal, RiskProfile, run_simulation

result = run_simulation(
    goals=[Goal("House", current_value=10_000_000, target_year=2048)],
    current_savings=800_000, monthly_contribution=20_000, contribution_growth_rate=0.07,
    risk_weights={"conservative": 0.2, "moderate": 0.5, "aggressive": 0.3},
    risk_profiles={"conservative": RiskProfile(0.08, 0.04),
                   "moderate": RiskProfile(0.09, 0.10),
                   "aggressive": RiskProfile(0.12, 0.18)},
    inflation_rate=0.06, n_simulations=20_000, seed=123, current_year=2026)
print(result["goal_success"])
```

## Repository map

| Path | Contents |
|---|---|
| `gbmc/engine.py` | Core vectorized engine: Box-Muller, blending, compounding, sequential liquidation |
| `gbmc/extensions.py` | Correlated (Cholesky) and Student-t return models; funding-ratio output |
| `gbmc/reference_loop.py` | Slow, simple loop implementation used only for cross-checks and the runtime baseline |
| `experiments/config.py` | **All** scenario parameters and seeds used in the paper |
| `experiments/01..06_*.py` | One script per evaluation subsection (below) |
| `results/` | Text output of each experiment (the numbers quoted in the paper) |
| `figures/` | Figures used in the paper |

## Paper element -> script

| Paper element | Script | Output |
|---|---|---|
| Sec. 6.1 Verification | `experiments/01_verification.py` | `results/01_verification.txt` |
| Sec. 6.2, convergence table and figure | `experiments/02_convergence.py` | `results/02_convergence.txt`, `figures/convergence_analysis.png` |
| Sec. 6.3, sensitivity table | `experiments/03_sensitivity.py` | `results/03_sensitivity.txt` |
| Sec. 6.4, correlated / fat-tailed table | `experiments/04_extended_sensitivity.py` | `results/04_extended_sensitivity.txt` |
| Sec. 6.5, runtime table | `experiments/05_runtime.py` | `results/05_runtime.txt` |
| Sec. 6.6, percentile fan chart | `experiments/06_fan_chart.py` | `figures/percentile_fan_chart.png` |

## Reproducibility notes

* Every stochastic result uses an explicit integer seed (see each script). `current_year` is fixed at 2026 in
  `experiments/config.py`, so results do not drift with the calendar.
* The convergence, sensitivity and extended-sensitivity tables and all figures are bit-for-bit reproducible given the same seeds and NumPy generator (`PCG64`).
* **Runtime numbers (`05_runtime`) depend on hardware** and will differ from machine to machine; the *ratio* is what
  matters. The paper reports figures measured on a local machine (Intel i5 11th Gen, 4 Cores).
* Tested with Python 3.12/3.13, NumPy 2.x, Matplotlib 3.x.

## License and citation

MIT License (see `LICENSE`). Please cite the preprint; see `CITATION.cff`.
