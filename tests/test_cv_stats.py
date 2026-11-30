import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from colonoscopy_ssl_robustness.classification.analysis.cv_stats import holm, outcome, paired_test


def test_corrected_t_matches_hand_computation():
    # d = (1, 2, 3, 4, 5): mean 3, sample variance 2.5, J = 5, ratio 0.25
    # se = sqrt((1/5 + 0.25) * 2.5) = sqrt(1.125) = 1.0606601717798212; t = 3 / se = 2.8284271247461903
    res = paired_test([1, 2, 3, 4, 5], test_train_ratio=0.25, margin=0.5)
    assert res.se == pytest.approx(math.sqrt(1.125))
    assert res.t == pytest.approx(2.8284271247461903)
    assert res.df == 4
    # two-sided p for t = 2.828427 with 4 df (tables: 0.0474)
    assert res.p_two == pytest.approx(0.04742, abs=2e-5)


def test_tost_and_posterior_are_consistent():
    res = paired_test([0.001, -0.002, 0.0, 0.003, -0.001, 0.002], test_train_ratio=40 / 120, margin=0.02)
    assert res.p_tost < 0.05
    assert res.p_rope > 0.95
    assert res.p_better + res.p_rope + res.p_worse == pytest.approx(1.0)


def test_holm_adjustment():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adj == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})


def test_outcome_rules():
    assert outcome(-0.03, 0.01, 0.9) == "superiority"
    assert outcome(0.001, 0.9, 0.01) == "equivalence"
    assert outcome(0.03, 0.01, 0.9) == "inferiority"
    assert outcome(0.03, 0.2, 0.3) == "inconclusive"
