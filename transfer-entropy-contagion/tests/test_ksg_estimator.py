"""
Sanity tests for the KSG Transfer Entropy estimator.

These validate against the two textbook cases used throughout the
information-theoretic causality literature:

1. Two independent noise series -> TE should be close to zero in both
   directions (within finite-sample estimator noise).
2. A directionally coupled AR(1) system where X drives Y with a one-step
   lag -> TE_X->Y should be reliably, substantially greater than TE_Y->X.

Run with: pytest tests/test_ksg_estimator.py -v
"""

import numpy as np
import pytest

from src.entropy.ksg_transfer_entropy import KSGTransferEntropy, rolling_net_contagion_signal


def test_independent_series_have_near_zero_te():
    rng = np.random.default_rng(42)
    x = rng.normal(size=3000)
    y = rng.normal(size=3000)

    est = KSGTransferEntropy(k=5, source_embed_dim=1, target_embed_dim=1, random_state=0)
    te_xy = est.compute(x, y).te
    te_yx = est.compute(y, x).te

    # KSG estimates on finite samples of pure noise are small but not
    # exactly zero; both directions should be well below the signal we
    # see in the coupled test below.
    assert abs(te_xy) < 0.05
    assert abs(te_yx) < 0.05


def test_coupled_ar_process_detects_correct_direction():
    rng = np.random.default_rng(1)
    n = 5000
    x = np.zeros(n)
    y = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.5 * x[t - 1] + rng.normal(scale=1.0)
        y[t] = 0.5 * y[t - 1] + 0.7 * x[t - 1] + rng.normal(scale=1.0)

    est = KSGTransferEntropy(k=5, source_embed_dim=1, target_embed_dim=1, random_state=0)
    te_xy = est.compute(x, y).te
    te_yx = est.compute(y, x).te

    assert te_xy > 0
    assert te_xy > te_yx
    # the coupling here is strong (0.7 loading) -- demand a clear margin,
    # not just te_xy > te_yx by a hair
    assert (te_xy - te_yx) > 0.05


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        KSGTransferEntropy(k=0)


def test_too_short_series_raises():
    est = KSGTransferEntropy(k=5, source_embed_dim=3, target_embed_dim=3, embed_lag=2)
    with pytest.raises(ValueError):
        est.compute(np.arange(5, dtype=float), np.arange(5, dtype=float))


def test_rolling_net_contagion_signal_shape_and_direction():
    rng = np.random.default_rng(7)
    n = 1200
    x = np.zeros(n)
    y = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.5 * x[t - 1] + rng.normal(scale=1.0)
        y[t] = 0.5 * y[t - 1] + 0.7 * x[t - 1] + rng.normal(scale=1.0)

    df = rolling_net_contagion_signal(
        x, y, window=400, step=200, k=5, source_embed_dim=1, target_embed_dim=1, random_state=0
    )

    assert set(["TE_X_to_Y", "TE_Y_to_X", "Net_Contagion_Signal"]).issubset(df.columns)
    assert len(df) > 0
    # on average across windows, the true X->Y coupling should dominate
    assert df["Net_Contagion_Signal"].mean() > 0
