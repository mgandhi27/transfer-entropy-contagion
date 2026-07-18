# Transfer Entropy for Cross-Asset Order Flow Contagion

Measuring the *directional*, *nonlinear* flow of information between two assets' order flow — before it shows up in price — using a manually-implemented Kraskov-Stogbauer-Grassberger (KSG) Transfer Entropy estimator, feeding a PyTorch LSTM that forecasts short-horizon returns.

Case study: **SPY -> QQQ** intraday order-flow contagion.

---

## 1. Why Transfer Entropy, not Correlation or Granger Causality

Pearson correlation is symmetric and linear: it cannot tell you *which* asset is leading, and it is blind to any nonlinear relationship. Granger causality is directional, but it is fundamentally a linear-VAR test — it asks whether past values of X improve a *linear* forecast of Y, and it will miss threshold effects, regime-dependent coupling, or volatility-driven information transfer, all of which are common in intraday microstructure.

**Transfer Entropy** (Schreiber, 2000) asks a strictly more general question:

> How much does knowing the source's past reduce our uncertainty about the target's future, *beyond* what the target's own past already tells us?

Formally, for source X and target Y:

```
TE_{X->Y} = I( Y_future ; X_past | Y_past )
```

This is a **conditional mutual information (CMI)**. It makes no assumption of linearity, and because it conditions on the target's own history, it isolates genuinely new information contributed by the source rather than picking up shared autocorrelation.

The **Net Contagion Signal** used throughout this project is:

```
Net_Contagion_Signal = TE_{X->Y} - TE_{Y->X}
```

A positive value means X's order flow is, at that point in time, a stronger predictor of Y's near-term future than the reverse — i.e. X is leading.

---

## 2. The KSG Estimator (Phase 2 — `ksg_transfer_entropy.py`)

Naively, computing mutual information or CMI from continuous data requires binning it into a histogram and estimating a joint probability mass function. This is exactly what we avoid here, deliberately and completely — no `np.histogram`, `np.digitize`, or `pd.cut` appears anywhere in this codebase. Histogram-based estimators are extremely sensitive to bin width and bin placement, and financial order-flow signals are noisy enough that this bias routinely swamps the actual effect size.

Instead, `KSGTransferEntropy` implements the **Kraskov-Stogbauer-Grassberger** nearest-neighbor estimator (Kraskov, Stogbauer & Grassberger, 2004), generalized to the conditional case following **Frenzel & Pompe (2007)**.

### 2.1 The math

We construct three variables per time index `t`:

- **A** = `Y_future` — the target's value `h` steps ahead
- **B** = `X_past` — a `kx`-dimensional delay embedding of the source's history: `[X_t, X_{t-L}, ..., X_{t-(kx-1)L}]`
- **C** = `Y_past` — a `ky`-dimensional delay embedding of the target's own history

Transfer entropy is then exactly the conditional mutual information `I(A; B | C)`.

The KSG/Frenzel-Pompe estimator computes this as:

```
I(A;B|C) = psi(k) - < psi(n_AC(i)+1) + psi(n_BC(i)+1) - psi(n_C(i)+1) >_i
```

where `psi` is the digamma function, and for each sample `i`:

1. **eps_i** = the distance from point `i` to its `k`-th nearest neighbor, measured in the *full joint space* `(A, B, C)` using the **max-norm / Chebyshev (L-infinity) distance** — this is the specific metric choice from the original KSG paper that lets the marginal neighbor counts below be computed consistently across subspaces of different dimensionality.
2. **n_AC(i)** = the number of other points strictly within `eps_i` of point `i`, measured only in the `(A, C)` marginal subspace.
3. **n_BC(i)**, **n_C(i)** = the analogous counts in the `(B, C)` and `(C)`-only subspaces.

Intuitively: we find how "crowded" each point's joint neighborhood is, then check how much *less* crowded the same radius is once you drop down to each marginal subspace. Systematically less crowded marginals (relative to what independence would predict) is exactly the K-L-divergence-like signature of statistical dependence, and the digamma-based counting corrects for the small-sample bias that a naive count would carry.

### 2.2 Implementation choices, made explicit

- Neighbor search and radius counting both use `scipy.spatial.cKDTree` with `p=np.inf` (max-norm), exactly as specified.
- Entropy correction terms use `scipy.special.digamma`.
- Marginal counts use `query_ball_point(..., return_length=True)`, vectorized over all points at once rather than looped in Python, and computed with a `radius * (1 - 1e-12)` shrink to approximate the strictly-open ball the KSG derivation calls for (avoiding floating-point ties at the boundary).
- A small Gaussian dither (`noise_std=1e-10` by default) is added before estimation. KSG's derivation assumes continuous, tie-free data; a DVI value of exactly `0.0`, or a repeated tick price, produces exact ties that silently bias neighbor counts if left untreated. This is standard practice in the estimator literature (see e.g. the JIDT and IDTxl toolkits), not a deviation from it.

### 2.3 Validated behavior

`tests/test_ksg_estimator.py` checks the estimator against the two textbook references cases:

| Scenario | Result |
|---|---|
| Two independent Gaussian noise series | `TE_X->Y ≈ 0.010`, `TE_Y->X ≈ -0.001` (both within noise of zero) |
| AR(1) system where `Y_t = 0.5 Y_{t-1} + 0.7 X_{t-1} + noise` | `TE_X->Y ≈ 0.252`, `TE_Y->X ≈ 0.002` — correctly and strongly identifies X as the driver |

Run them yourself:

```bash
pytest tests/test_ksg_estimator.py -v
```

---

## 3. Order Flow Proxy: Directional Volume Imbalance (Phase 1)

Full Level-2 books tell you who initiated each trade. Without one, we fall back on the standard low-frequency proxy from the microstructure literature — a bar-level **tick rule**:

```
sign_t          = sign(close_t - close_{t-1})     # zero-change bars inherit prior sign
signed_volume_t = sign_t * volume_t
DVI_t           = rolling_sum(signed_volume, window) / rolling_sum(volume, window)
```

`DVI_t ∈ [-1, 1]`: +1 means all recent volume printed on up-ticks (aggressive buying pressure), -1 the reverse. This is the continuous variable fed into the TE estimator as both the source and target signal — TE is computed on order-flow imbalance, not on price itself, which is the entire point: we want to detect the information flow in *flow*, ahead of its eventual reflection in price.

---

## 4. LSTM Predictive Layer (Phase 3)

`ContagionLSTM` is a small stacked-LSTM regressor (`src/models/lstm_predictor.py`) predicting Y's 5-minute forward log return from a rolling sequence window of:

- `y_ret_1m` — Y's own recent 1-minute returns
- `y_dvi` — Y's own order-flow imbalance
- `net_contagion_signal` — the Phase 2 TE signal (omitted in the baseline variant)

The model is deliberately kept small (default `hidden_size=64`) so that the ablation study in Phase 4 compares *feature information content*, not model capacity.

---

## 5. Ablation Study (Phase 4)

`run_ablation_study` (`src/evaluation/backtest.py`) trains the identical architecture with and without the Net Contagion Signal on the same chronological train/val/test splits, and reports:

- **RMSE** of the 5-minute forward return prediction
- **Directional F1-score** — did the model get the sign of the move right? This is arguably the more decision-relevant metric for a signal whose claimed value is *directional* edge, not point-forecast accuracy.

```bash
python scripts/run_pipeline.py --config config.yaml
```

---

## 6. Institutional Value / Why This Matters

Order flow contagion between highly correlated instruments (SPY/QQQ, index futures/ETFs, sector ETFs and their largest constituents) is a real and well-documented microstructure phenomenon: informed flow in one venue or instrument frequently precedes a comparable move in a related one, on the timescale of seconds to minutes. Desks that trade cross-asset or manage basis risk between an index and its components care about exactly this: **is one leg's flow currently leading the other, and by how much?**

A framework like this one is directly relevant to:

- **Statistical arbitrage / pairs and basis trading** — timing entries using a leading indicator of imminent price adjustment in the lagging leg, rather than reacting after the spread has already moved.
- **Execution / market impact** — an execution algorithm trading the lagging asset can use a live contagion signal to anticipate short-term adverse selection risk.
- **Risk management** — a rising Net Contagion Signal between two correlated books is an early warning that one is about to catch up to a move already underway in the other, ahead of any correlation-based risk metric noticing it.

Methodologically, the project also demonstrates something increasingly expected of quant research candidates: the ability to go past off-the-shelf statistical tools (correlation, Granger, `mutual_info_regression`) and correctly implement an information-theoretic estimator from its underlying probability theory — including the specific KSG neighbor-counting scheme, not just a mutual-information approximation of it.

---

## 7. Repository Structure

```
transfer-entropy-contagion/
├── README.md
├── requirements.txt
├── config.yaml
├── .gitignore
├── data/
│   ├── raw/                      # gitignored — place source CSVs here
│   └── processed/                # gitignored — pipeline outputs land here
├── src/
│   ├── data_engineering/
│   │   └── ingest.py             # Phase 1: OHLCV loading + DVI construction
│   ├── entropy/
│   │   └── ksg_transfer_entropy.py   # Phase 2: KSG Transfer Entropy engine
│   ├── models/
│   │   └── lstm_predictor.py     # Phase 3: PyTorch LSTM predictor
│   └── evaluation/
│       ├── backtest.py           # Phase 4: ablation study / evaluation
│       └── plotting.py           # results dashboard plots (signal + ablation)
├── scripts/
│   ├── run_pipeline.py            # orchestrates Phases 1 -> 4 end to end
│   ├── generate_report_plots.py   # runs the pipeline and saves results/ plots
│   ├── fetch_data_yfinance.py     # pulls real 1-min SPY/QQQ bars for a quick smoke test
│   ├── split_combined_csv.py      # splits a multi-ticker long-format CSV into per-ticker files
│   └── tune_window_size.py        # diagnostic for picking a stable rolling_window size
├── results/                       # generated plots (net_contagion_signal.png, ablation_comparison.png)
├── tests/
│   └── test_ksg_estimator.py     # correctness tests vs. synthetic ground truth
└── notebooks/                    # exploratory analysis / dashboarding
```

## 8. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v
```

Place your 1-minute OHLCV CSVs (Polygon.io, Alpaca, or a yfinance `.history(interval="1m")` export renamed to have a `timestamp` column) at the paths configured in `config.yaml`, then:

```bash
python scripts/run_pipeline.py --config config.yaml
```

The results in Section 10 below used the "Cleaned SPY & QQQ 1-Minute Data" dataset from Kaggle (`kaggle.com/datasets/cesarecastro/cleaned-spy-and-qqq-1-minute-data`), which ships as a single long-format file with an `instrument` column rather than one file per ticker -- `scripts/split_combined_csv.py` handles that split. Its column names (`time`, `Volume`) also differ slightly from the canonical schema; `ingest.py`'s `COLUMN_ALIASES` handles that automatically.

### Getting real data quickly

`scripts/fetch_data_yfinance.py` pulls 1-minute bars straight from Yahoo Finance into the exact schema `ingest.py` expects:

```bash
python scripts/fetch_data_yfinance.py --tickers SPY QQQ --period 7d
```

Yahoo only serves 1-minute intraday data for the trailing ~7-8 days, so this is meant to get you a real, correctly-shaped dataset to validate the pipeline end-to-end -- not a serious backtest sample. For real history, use Polygon.io or Alpaca's historical bar endpoints instead, which serve years of 1-minute data, and point `config.yaml` at those CSVs.

### Choosing `rolling_window`

The right size for `transfer_entropy.rolling_window` in `config.yaml` is a stability/resolution trade-off: too short and the KSG estimate is dominated by sampling noise (it will flip sign meaninglessly), too long and you lose the timing resolution that makes the signal useful. `scripts/tune_window_size.py` automates the check -- it runs the estimator at several candidate window sizes and reports how much the signal's variance and sign-flip rate drop as the window grows, flagging the point where it flattens out:

```bash
python scripts/tune_window_size.py --dvi-x data/processed/x_dvi.csv --dvi-y data/processed/y_dvi.csv
# or, with no data yet, run it on a synthetic coupled series to see the report shape:
python scripts/tune_window_size.py
```

## 10. Results

`scripts/generate_report_plots.py` runs Phases 1-4 and saves two plots to `results/`:

```bash
python scripts/generate_report_plots.py --config config.yaml
```

**These are real results**, run on real SPY/QQQ 1-minute bars (regular trading hours, March 31 - April 10, 2025; 3,125 aligned bars, 596 rolling TE estimates at `rolling_window=150`, chosen via `scripts/tune_window_size.py` on this data's own DVI series).

![Net Contagion Signal](results/net_contagion_signal.png)

![Ablation Comparison](results/ablation_comparison.png)

**Honest read of these numbers:** on the held-out test split (90 observations), the TE-augmented LSTM and the baseline are statistically indistinguishable on RMSE (0.00524 vs. 0.00529 — both models are effectively predicting close to zero, which is a defensible prior for 5-minute SPY/QQQ returns). The gap shows up on **directional F1-score: 0.261 (TE) vs. 0.209 (baseline)** — a real, if modest, edge in getting the sign of the move right, in the direction the hypothesis predicts.

**Don't oversell this.** Eight trading days is a small sample for a claim about market microstructure — 90 test-set observations is not enough to call this statistically significant on its own, and there's no walk-forward or out-of-sample-period validation here yet, just a single chronological train/val/test split. Treat this as a promising first result that justifies collecting more data (weeks-to-months of history, ideally from Polygon/Alpaca rather than a single Kaggle snapshot) and re-running with proper cross-validation across multiple time periods before treating the F1 gap as a real, tradable edge.

### Sanity-check plots (synthetic data)

Before trusting the estimator on the results above, `tests/test_ksg_estimator.py` and the synthetic mode of `generate_report_plots.py --synthetic` validate the KSG math against known ground truth: near-zero TE on independent noise, and a strongly asymmetric signal (TE_X->Y >> TE_Y->X) on a synthetic series where X is hard-coded to drive Y. See section 2.3 above for the numbers. This is the check that should happen *before* trusting any real-data result -- it confirms the estimator recovers a known-true direction before we ask it to find an unknown one.


## 9. References

- Schreiber, T. (2000). *Measuring Information Transfer.* Physical Review Letters, 85(2), 461.
- Kraskov, A., Stogbauer, H., & Grassberger, P. (2004). *Estimating mutual information.* Physical Review E, 69(6), 066138.
- Frenzel, S., & Pompe, B. (2007). *Partial Mutual Information for Coupling Analysis of Multivariate Time Series.* Physical Review Letters, 99(20), 204101.
- Lautier, D., Raynaud, F., & Vignal, T. — and the broader market microstructure literature on tick-rule trade classification (Lee & Ready, 1991) underlying the DVI proxy used here.
