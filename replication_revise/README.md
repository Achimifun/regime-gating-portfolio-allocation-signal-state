# Replication Package — Revision

**The Value of Regime Gating in Portfolio Allocation: A Signal–State Complementarity Approach**

This package reproduces the revised empirical results. The main change relative to the original submission is the replacement of the incomplete 868-stock extract (the archived data file contained only 24 codes) with a point-in-time panel of the full Shanghai/Shenzhen A-share universe, together with monthly HAC inference, correlation-inclusive second-order tests, a Markov-switching regime specification, and updated marginal-effect and robustness experiments.

## Contents

- `code/`: archived analysis modules plus the new scripts used in this revision.
- `data/`:
  - `panel_monthly.parquet`: 750,557 rows, 5,203 securities, 262 formation months (2005-01 to 2026-10), all point-in-time features, returns, tradability, and universe flags.
  - `index_daily.parquet`: monthly market environment and regime variables.
  - `securities.parquet`: security master with listing dates and industry.
  - `panel_manifest.json`, `download_manifest.json`: construction rules and retrieval metadata.
- `results/`: all revision outputs (window metrics, monthly return series, significance tests, channel tests, marginal effects, robustness, HMM, placebo, Oracle).
- `figures/`: manuscript figures in PDF and PNG.
- `original_868_results/`: archived results from the original 868-stock extract, retained for comparison.

The 712 MB of raw daily files are not included; they can be rebuilt with `code/download_akshare.py` and `code/build_panel_ak.py`.

## Reproduction order

Run from `replication_revise/` with Python 3.9+ and the packages in `requirements.txt`:

1. **Rebuild panel (optional; `data/panel_monthly.parquet` is already supplied):**
   `python code/download_akshare.py`
   `python -I code/build_panel_ak.py`
2. **Main rolling experiment (full sample, 12 windows, 3 seeds, 6-config validation grid):**
   `python -I code/run_experiments_full.py --data-dir data --first-test 2014 --last-test 2025 --seeds 7,19,42 --epochs 200 --tag full5203`
3. **Annual Sharpe tests:**
   `python -I code/stat_tests.py --dir results/annual_full5203 --metric sharpe --benchmark equal_weight`
4. **Monthly HAC / block-bootstrap inference:**
   `python -I code/monthly_inference.py --tag full5203 --block 6`
5. **Complementarity and channel tests:**
   `python -I code/correlation_channel.py`
   `python -I code/oracle_full.py`
   `python -I code/placebo_full.py`
6. **Markov-switching regimes:**
   `python -I code/hmm_regimes.py --data-dir data --run-gate`
7. **Marginal effects and robustness:**
   `python -I code/marginal_full.py`
   `python -I code/states_3seeds.py`
   `python -I code/train_3seeds.py`
   `python -I code/syseng_logit_full.py`
8. **Figures:**
   `python -I code/make_figures_v2.py`
   `python -I code/redo_figs.py`

The scripts resolve default paths from their locations in the checkout. Relative command-line paths, such as `--data-dir data`, are resolved from the working directory. The main experiment writes to `../analysis/results_full/`.

## Key results (full sample, 5,203 stocks, mean pool 1,845, 2014–2025)

| Object | Estimate |
|---|---|
| Gated (active target) Sharpe / CAGR | 0.871 / 18.98% |
| Equal-weight Sharpe / CAGR | 0.523 / 10.67% |
| Sharpe difference (95% CI), Holm p | +0.348 [0.145, 0.581], 0.022 |
| Monthly active return, IR, HAC t (p) | 6.91%, 1.22, 4.03 (<0.001) |
| Gated (absolute target) Sharpe / turnover | 1.012 / 0.522 |
| First-order Γ vs Θ (p) | 4.71e-4 vs 4.10e-4 (0.042) |
| Second-order volatility Γ vs Θ (p) | 6.04e-5 vs 6.07e-4 (0.464) |
| Second-order volatility+correlation (p) | 2.47e-3 vs 6.10e-3 (0.315) |
| Oracle / static / EW Sharpe | 0.626 / 0.606 / 0.523 |
| Cost slope per 10 bp | −0.0136 (p < 0.001) |
| Break-even cost | 266 bp (linear Sharpe), 296 bp (active-return) |
| Regime count S = 2/3/4 Sharpe | 0.849 / 0.846 / 0.870 |
| Training window 3/5/8y Sharpe | 0.815 / 0.871 / 0.783 |
| Random 868 Sharpe difference (annual Holm p) | +0.230 (0.255); monthly HAC 0.014 |
| Original 868 Sharpe difference (annual Holm p) | +0.115 (0.386) |
| Two-state HMM gate Sharpe / active return | 0.645 / 2.05% (HAC p = 0.122) |

## Important notes

- The original archived `a_share_daily.parquet` contained only 24 securities, so the original 868-stock numbers cannot be reproduced from it. The revision rebuilds the full universe from public Sina Finance data via AkShare. The 361 securities without usable history are mostly delisted or suspended names; this is a survivorship limitation.
- Turnover is the 20-day average daily turnover rate, and the liquidity filter uses average traded value, matching the archived `panel_ashare.py` rules.
- Limit-hit flags are inferred from adjusted daily returns because unadjusted prices are not provided by the feed.
- The archived 868 results are kept in `original_868_results/` for comparison; they are not overwritten.
