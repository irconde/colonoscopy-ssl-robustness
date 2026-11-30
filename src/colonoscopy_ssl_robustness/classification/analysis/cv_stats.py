"""Statistics of the cross-validation analysis (docs/revision/analysis_plan.md, section 4).

* Corrected repeated k-fold t-test (Nadeau and Bengio 2003; Bouckaert and Frank 2004): for J paired
  per-cell differences d with mean m and sample variance s^2, se = sqrt((1/J + n_test/n_train) s^2),
  t = m / se with J - 1 degrees of freedom.
* TOST at margin delta with the same corrected standard error and degrees of freedom.
* Bayesian correlated t-test (Corani and Benavoli 2015): posterior of the mean difference is Student t
  with J - 1 degrees of freedom, location m and scale se (same correction, rho = n_test / n_total).
* Holm step-down adjustment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PairedTest:
    n: int
    mean: float
    sd: float
    se: float
    t: float
    df: int
    p_two: float
    p_tost: float
    p_better: float  # posterior P(theta < -margin): first model better by more than the margin
    p_rope: float  # posterior P(|theta| <= margin)
    p_worse: float  # posterior P(theta > margin)


def corrected_se(diffs: Sequence[float], test_train_ratio: float) -> float:
    d = np.asarray(diffs, dtype=float)
    n = d.size
    if n < 2:
        raise ValueError("at least two paired differences are needed")
    var = d.var(ddof=1)
    return math.sqrt((1.0 / n + float(test_train_ratio)) * var)


def paired_test(diffs: Sequence[float], *, test_train_ratio: float, margin: float) -> PairedTest:
    d = np.asarray(diffs, dtype=float)
    n = int(d.size)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = corrected_se(d, test_train_ratio)
    df = n - 1
    if se == 0:
        t = math.copysign(math.inf, m) if m else 0.0
        p_two = 0.0 if m else 1.0
        p_tost = 0.0 if abs(m) < margin else 1.0
        inside = 1.0 if abs(m) <= margin else 0.0
        better = 1.0 if m < -margin else 0.0
        return PairedTest(n, m, sd, se, t, df, p_two, p_tost, better, inside, 1.0 - inside - better)
    t = m / se
    p_two = float(2.0 * stats.t.sf(abs(t), df))
    p_lower = float(stats.t.sf((m + margin) / se, df))  # H0: theta <= -margin
    p_upper = float(stats.t.cdf((m - margin) / se, df))  # H0: theta >= +margin
    p_tost = max(p_lower, p_upper)
    post = stats.t(df, loc=m, scale=se)
    p_better = float(post.cdf(-margin))
    p_worse = float(post.sf(margin))
    p_rope = float(1.0 - p_better - p_worse)
    return PairedTest(n, m, sd, se, t, df, p_two, p_tost, p_better, p_rope, p_worse)


def holm(pvalues: Dict[str, float]) -> Dict[str, float]:
    """Holm-adjusted p-values (monotone, capped at 1)."""

    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[str, float] = {}
    running = 0.0
    for i, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[key] = running
    return adjusted


def outcome(mean: float, p_two_holm: float, p_tost_holm: float, alpha: float = 0.05) -> str:
    if p_two_holm < alpha and mean < 0:
        return "superiority"
    if p_tost_holm < alpha:
        return "equivalence"
    if p_two_holm < alpha and mean > 0:
        # Not one of the three registered outcomes: a significant difference favouring the control.
        return "inferiority"
    return "inconclusive"


__all__: List[str] = ["PairedTest", "corrected_se", "paired_test", "holm", "outcome"]
