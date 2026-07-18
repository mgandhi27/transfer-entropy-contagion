"""
ksg_transfer_entropy.py
------------------------
Phase 2: The Transfer Entropy Engine.

Implements Transfer Entropy (Schreiber, 2000) as a Conditional Mutual
Information (CMI) estimated with the Kraskov-Stogbauer-Grassberger (KSG)
nearest-neighbor method, generalized to the conditional case following
Frenzel & Pompe (2007) / Vejmelka & Palus (2008).

    TE_{X->Y} = I( Y_future ; X_past | Y_past )

We do NOT bin the data. We never call np.histogram, np.digitize, or pd.cut.
Instead we work directly in continuous embedded phase space and estimate
the required entropies via k-NN distances, using the max-norm (Chebyshev /
L-infinity) metric exactly as prescribed by Kraskov et al. (2004), and the
digamma function (scipy.special.digamma) for the entropy correction terms.

Mathematical basis
-------------------
For three continuous random vectors A, B, C, the KSG "Algorithm 1"
generalization to conditional mutual information I(A;B|C) is:

    I(A;B|C) = psi(k) - < psi(n_AC(i) + 1) + psi(n_BC(i) + 1) - psi(n_C(i) + 1) >_i

where, for each sample i:
  * eps_i is the distance (max-norm) from point i to its k-th nearest
    neighbor in the FULL joint space (A, B, C);
  * n_AC(i) is the number of points strictly within eps_i of point i,
    measured only in the (A, C) marginal subspace (excluding i itself);
  * n_BC(i), n_C(i) are defined analogously for the (B, C) and (C) subspaces;
  * <.>_i denotes an average over all i.

For Transfer Entropy, we set:
    A = Y_future  (the target's value h steps ahead)
    B = X_past    (a kx-dimensional delay embedding of the source's history)
    C = Y_past    (a ky-dimensional delay embedding of the target's history)

so that TE_{X->Y} = I(A;B|C) exactly captures "how much does the source's
past reduce uncertainty about the target's future, beyond what the
target's own past already explains."

References
----------
Schreiber, T. (2000). Measuring Information Transfer. Phys. Rev. Lett. 85, 461.
Kraskov, A., Stogbauer, H., & Grassberger, P. (2004). Estimating mutual
    information. Phys. Rev. E 69, 066138.
Frenzel, S., & Pompe, B. (2007). Partial Mutual Information for Coupling
    Analysis of Multivariate Time Series. Phys. Rev. Lett. 99, 204101.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import digamma


@dataclass
class KSGTransferEntropyResult:
    """Container for a single TE estimate."""
    te: float
    n_samples: int
    k: int


class KSGTransferEntropy:
    """
    Manual KSG estimator for Transfer Entropy between two continuous,
    (approximately) stationary time series.

    Parameters
    ----------
    k : int
        Number of nearest neighbors used in the joint space search.
        3-10 is standard in the literature; smaller k = lower bias but
        higher variance, larger k = the reverse. Default 4.
    source_embed_dim : int
        kx, the embedding dimension for the source's past (X_past).
    target_embed_dim : int
        ky, the embedding dimension for the target's past (Y_past).
    embed_lag : int
        Sample spacing between consecutive embedding coordinates.
    horizon : int
        h, how many steps ahead Y_future is measured relative to the
        "present" sample of the embeddings.
    noise_std : float
        Standard deviation of tiny Gaussian noise added before estimation.
        KSG's derivation assumes strictly continuous (tie-free) data; real
        market data (e.g. a DVI of exactly 0.0 on a zero-volume-imbalance
        bar) produces exact ties that silently bias the neighbor counts.
        A small dithering noise (default 1e-10, several orders of
        magnitude below the signal's scale) is standard practice to
        restore the continuity assumption without altering the signal.
    random_state : Optional[int]
        Seed for the dithering noise, for reproducibility.
    """

    def __init__(
        self,
        k: int = 4,
        source_embed_dim: int = 1,
        target_embed_dim: int = 1,
        embed_lag: int = 1,
        horizon: int = 1,
        noise_std: float = 1e-10,
        random_state: Optional[int] = None,
    ):
        if k < 1:
            raise ValueError("k must be >= 1")
        if source_embed_dim < 1 or target_embed_dim < 1:
            raise ValueError("embedding dimensions must be >= 1")
        if embed_lag < 1:
            raise ValueError("embed_lag must be >= 1")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")

        self.k = k
        self.kx = source_embed_dim
        self.ky = target_embed_dim
        self.lag = embed_lag
        self.h = horizon
        self.noise_std = noise_std
        self._rng = np.random.default_rng(random_state)

    # ------------------------------------------------------------------ #
    # Embedding construction
    # ------------------------------------------------------------------ #
    def _prepare_embeddings(
        self, x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build the (X_past, Y_past, Y_future) arrays via explicit index
        arithmetic (no pandas / binning helpers involved).

        For a valid "present" index t:
            x_past[t]   = [x[t], x[t-L], ..., x[t-(kx-1)L]]   (most recent first)
            y_past[t]   = [y[t], y[t-L], ..., y[t-(ky-1)L]]
            y_future[t] = y[t + h]
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.shape != y.shape:
            raise ValueError("source and target series must have the same shape")
        n = len(x)

        if self.noise_std > 0:
            x = x + self._rng.normal(0.0, self.noise_std, size=x.shape)
            y = y + self._rng.normal(0.0, self.noise_std, size=y.shape)

        L, kx, ky, h = self.lag, self.kx, self.ky, self.h

        t_min = max((kx - 1) * L, (ky - 1) * L)
        t_max = n - 1 - h
        if t_max < t_min:
            raise ValueError(
                f"Series of length {n} is too short for "
                f"kx={kx}, ky={ky}, lag={L}, horizon={h}"
            )

        t_idx = np.arange(t_min, t_max + 1)
        m = len(t_idx)

        x_past = np.empty((m, kx), dtype=float)
        for d in range(kx):
            x_past[:, d] = x[t_idx - d * L]

        y_past = np.empty((m, ky), dtype=float)
        for d in range(ky):
            y_past[:, d] = y[t_idx - d * L]

        y_future = y[t_idx + h].reshape(-1, 1)

        return x_past, y_past, y_future

    # ------------------------------------------------------------------ #
    # Core KSG conditional mutual information estimator
    # ------------------------------------------------------------------ #
    def compute(self, source: np.ndarray, target: np.ndarray) -> KSGTransferEntropyResult:
        """
        Estimate TE_{source -> target} = I(target_future ; source_past | target_past).

        Uses cKDTree with p=np.inf (Chebyshev / max-norm distance) for both
        the joint-space k-NN search and the marginal-space radius counts,
        and scipy.special.digamma for the entropy bias-correction terms.
        No histogram, np.digitize, or pd.cut is used anywhere.
        """
        x_past, y_past, y_future = self._prepare_embeddings(source, target)
        n = len(y_future)
        if n <= self.k:
            raise ValueError(f"Not enough samples ({n}) for k={self.k}")

        # A = Y_future, B = X_past, C = Y_past
        A, B, C = y_future, x_past, y_past

        joint = np.hstack([A, B, C])
        AC = np.hstack([A, C])
        BC = np.hstack([B, C])

        # --- Step 1: k-th neighbor distance in the FULL joint space -----
        tree_joint = cKDTree(joint)
        # k+1 because index 0 of the returned neighbors is the point itself
        dists, _ = tree_joint.query(joint, k=self.k + 1, p=np.inf)
        eps = dists[:, -1]

        # Guard against zero-radius balls (can occur with duplicate rows
        # even after dithering, e.g. extremely low-variance windows).
        eps = np.maximum(eps, 1e-300)

        # --- Step 2: strict-radius neighbor counts in each marginal -----
        # We subtract a relative epsilon before counting to approximate a
        # strictly-open ball (distance < eps_i) rather than a closed ball
        # (distance <= eps_i), matching the KSG derivation and avoiding
        # floating point boundary ties.
        eps_strict = eps * (1.0 - 1e-12)

        tree_AC = cKDTree(AC)
        tree_BC = cKDTree(BC)
        tree_C = cKDTree(C)

        n_AC = tree_AC.query_ball_point(AC, r=eps_strict, p=np.inf, return_length=True) - 1
        n_BC = tree_BC.query_ball_point(BC, r=eps_strict, p=np.inf, return_length=True) - 1
        n_C = tree_C.query_ball_point(C, r=eps_strict, p=np.inf, return_length=True) - 1

        # --- Step 3: KSG / Frenzel-Pompe conditional MI formula ---------
        te = digamma(self.k) - np.mean(
            digamma(n_AC + 1) + digamma(n_BC + 1) - digamma(n_C + 1)
        )

        return KSGTransferEntropyResult(te=float(te), n_samples=n, k=self.k)


# ---------------------------------------------------------------------- #
# Rolling Net Contagion Signal
# ---------------------------------------------------------------------- #
def rolling_net_contagion_signal(
    x: pd.Series,
    y: pd.Series,
    window: int,
    step: int = 1,
    k: int = 4,
    source_embed_dim: int = 1,
    target_embed_dim: int = 1,
    embed_lag: int = 1,
    horizon: int = 1,
    noise_std: float = 1e-10,
    random_state: Optional[int] = None,
) -> pd.DataFrame:
    """
    Slide a window of length `window` across x and y (assumed already
    aligned on a common index, e.g. the DVI series from Phase 1),
    estimating TE in both directions at each step and returning:

        TE_X_to_Y, TE_Y_to_X, Net_Contagion_Signal = TE_X_to_Y - TE_Y_to_X

    A positive Net_Contagion_Signal at time t means, over the trailing
    `window` bars, X's order flow explained more of Y's near-term future
    than Y's own order flow explained of X's -- i.e. X is "leading."

    Each window is refit independently (no incremental/online update),
    which is deliberately conservative: it avoids leaking information
    across window boundaries at the cost of O(n_windows) KD-tree builds.
    For 1-minute bars over a single trading session this is cheap; for
    multi-day rolls, consider vectorizing further or subsampling `step`.
    """
    if isinstance(x, pd.Series):
        index = x.index
    else:
        index = None

    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n = len(x_arr)
    if len(y_arr) != n:
        raise ValueError("x and y must be the same length")

    estimator = KSGTransferEntropy(
        k=k,
        source_embed_dim=source_embed_dim,
        target_embed_dim=target_embed_dim,
        embed_lag=embed_lag,
        horizon=horizon,
        noise_std=noise_std,
        random_state=random_state,
    )

    rows = []
    labels = []
    for end in range(window, n + 1, step):
        start = end - window
        xw = x_arr[start:end]
        yw = y_arr[start:end]
        try:
            te_xy = estimator.compute(xw, yw).te
            te_yx = estimator.compute(yw, xw).te
        except ValueError:
            te_xy, te_yx = np.nan, np.nan
        rows.append((te_xy, te_yx, te_xy - te_yx if te_xy == te_xy else np.nan))
        labels.append(end - 1)

    out = pd.DataFrame(rows, columns=["TE_X_to_Y", "TE_Y_to_X", "Net_Contagion_Signal"])
    if index is not None:
        out.index = index[labels]
    else:
        out.index = labels
    return out
