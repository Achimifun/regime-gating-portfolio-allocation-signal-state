"""Markov-switching (HMM) regime probabilities as a stochastic-process
alternative to the quantile regime partition.

A two-state Gaussian Markov-switching model with switching variance is
fitted on an expanding window ending two years before each test year.  The
Hamilton filter extracts point-in-time state probabilities, which are used
as gate inputs.  Parameters use only data available before the validation
year, and the filter at t uses observations up to t.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

BASE = Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis")
REPL = Path("/Users/yilewang/workspace/10-projects/29-resubmit/replication")
sys.path.insert(0, str(REPL / "code"))
sys.path.insert(0, str(BASE))

from model_stable import GateConfig, expert_confidence, expert_risk, expert_scores, expert_weights, predict_gate, recent_performance, train_gate  # noqa: E402
import backtest as bt  # noqa: E402
import experiments as ex  # noqa: E402
import panel_data as pdmod  # noqa: E402


def fit_two_state(y: np.ndarray):
    mod = MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
    res = mod.fit(disp=False, maxiter=500)
    k = 2
    P = np.asarray(res.regime_transition[:, :, 0], dtype=float)
    means = np.asarray(res.params[-2 * k:-k], dtype=float)
    var = np.asarray(res.params[-k:], dtype=float)
    return P, means, var, res


def hamilton_filter(y: np.ndarray, P: np.ndarray, means: np.ndarray, var: np.ndarray) -> np.ndarray:
    T, k = len(y), len(means)
    # stationary distribution
    A = P.T - np.eye(k)
    A = np.vstack([A, np.ones(k)])
    b = np.zeros(k + 1)
    b[-1] = 1.0
    pi0, *_ = np.linalg.lstsq(A, b, rcond=None)
    pi0 = np.clip(pi0, 1e-10, None)
    pi0 /= pi0.sum()
    probs = np.zeros((T, k))
    p = pi0
    for t in range(T):
        p_pred = p @ P
        loglik = -0.5 * (np.log(2 * np.pi * var) + (y[t] - means) ** 2 / var)
        loglik -= loglik.max()
        p_upd = p_pred * np.exp(loglik)
        s = p_upd.sum()
        p = p_upd / s if s > 1e-300 else p_pred
        probs[t] = p
    return probs


def expanding_filtered_probs(dates: pd.DatetimeIndex, y: np.ndarray, first_test: int, last_test: int) -> pd.DataFrame:
    years = dates.year.to_numpy()
    rows = []
    for ty in range(first_test, last_test + 1):
        fit_end = int(np.searchsorted(years, ty - 1, side="left"))  # up to end of ty-2
        tr = slice(0, fit_end)
        try:
            P, means, var, _ = fit_two_state(y[tr])
        except Exception:
            # fall back to the full sample before the test year
            fit_end = int(np.searchsorted(years, ty, side="left"))
            P, means, var, _ = fit_two_state(y[:fit_end])
        probs = hamilton_filter(y, P, means, var)
        end = len(y)
        df = pd.DataFrame({"date": dates[:end], "test_year": ty, "p_high_vol": probs[:, 1],
                           "P00": P[0, 0], "P11": P[1, 1], "mu0": means[0], "mu1": means[1],
                           "var0": var[0], "var1": var[1]})
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def run_hmm_gate(panel: pdmod.PanelData, probs_long: pd.DataFrame, *, seeds=(7, 19, 42), epochs=200,
                 tag="hmm") -> None:
    out = BASE / "results_full"
    out.mkdir(exist_ok=True)
    prob_mat = {}
    for ty, g in probs_long.groupby("test_year"):
        prob_mat[ty] = g.sort_values("date")["p_high_vol"].to_numpy()

    names = [n for n in ex.EXPERT_FEATURES if n in panel.features]
    scores = expert_scores({n: panel.features[n] for n in names})
    ew = expert_weights(scores, panel.in_universe)
    conf = expert_confidence(scores, panel.in_universe).T
    vol = panel.features.get("vol60", np.zeros_like(panel.in_universe))
    risk = expert_risk(ew, vol).T
    expert_ret = np.einsum("ktn,tn->tk", ew, np.nan_to_num(panel.ret_next))
    perf = recent_performance(expert_ret.T)
    windows = ex.make_windows(panel, 2014, 2025, train_years=5)

    rows, series = [], []
    for w in windows:
        tr_lo, tr_hi = w["train"]
        va_lo, va_hi = w["valid"]
        te_lo, te_hi = w["test"]
        p = prob_mat[w["test_year"]]
        # two columns: high-vol probability and its complement (or 1 column)
        reg = np.column_stack([p, 1.0 - p])
        for seed in seeds:
            best = None
            for rp, tp in ((0.1, 0.05), (0.3, 0.2), (0.6, 0.4)):
                cfg = GateConfig(seed=seed, risk_penalty=rp, turnover_penalty=tp, entropy_penalty=0.01,
                                 objective="active", epochs=epochs)
                model, diag = train_gate(reg[tr_lo:tr_hi], conf[tr_lo:tr_hi], risk[tr_lo:tr_hi],
                                         perf[:, tr_lo:tr_hi].T, ew[:, tr_lo:tr_hi], panel.ret_next[tr_lo:tr_hi], cfg)
                g_va = predict_gate(model, reg[va_lo:va_hi], conf[va_lo:va_hi], risk[va_lo:va_hi], perf[:, va_lo:va_hi].T)
                w_va = np.einsum("tk,ktn->tn", g_va, ew[:, va_lo:va_hi])
                res_va = bt.run_backtest(w_va, panel.ret_next[va_lo:va_hi], panel.tradable[va_lo:va_hi],
                                         panel.in_universe[va_lo:va_hi], cost_bps=10.0)
                score = bt.sharpe_from_series(res_va.net)
                if best is None or (np.isfinite(score) and score > best[0]):
                    best = (score, rp, tp, model, diag)
            _, rp, tp, model, diag = best
            g = predict_gate(model, reg, conf, risk, perf.T)
            w_all = np.einsum("tk,ktn->tn", g, ew)
            res = bt.run_backtest(w_all[te_lo:te_hi], panel.ret_next[te_lo:te_hi], panel.tradable[te_lo:te_hi],
                                  panel.in_universe[te_lo:te_hi], cost_bps=10.0)
            m = bt.performance(res.net, res.benchmark, res.turnover)
            m.update(res.diagnostics)
            rows.append({"model": "gate_hmm", "seed": seed, "test_year": w["test_year"], **m})
            series.append(pd.DataFrame({"model": "gate_hmm", "seed": seed, "test_year": w["test_year"],
                                        "date": panel.dates[te_lo:te_hi][:len(res.net)],
                                        "net": res.net, "bench": res.benchmark,
                                        "active": res.net - res.benchmark, "turnover": res.turnover}))
    pd.DataFrame(rows).to_csv(out / f"window_metrics_{tag}.csv", index=False)
    pd.concat(series, ignore_index=True).to_csv(out / f"monthly_returns_{tag}.csv", index=False)
    print(pd.DataFrame(rows).groupby("test_year")[["sharpe", "mean_active"]].mean().round(3), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(BASE / "data_full_ak"))
    ap.add_argument("--run-gate", action="store_true")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    idx = pd.read_parquet(data_dir / "index_daily.parquet")
    idx["date"] = pd.to_datetime(idx["ym"].astype(str) + "-01")
    y = idx["mkt_ret"].astype(float).to_numpy()
    probs = expanding_filtered_probs(pd.DatetimeIndex(idx["date"]), y, 2014, 2025)
    (BASE / "results_full").mkdir(exist_ok=True)
    probs.to_csv(BASE / "results_full" / "hmm_filtered_probs.csv", index=False)
    summ = probs.groupby("test_year")[["P00", "P11", "mu0", "mu1", "var0", "var1"]].first()
    print(summ.round(4).to_string())
    if args.run_gate:
        pdmod.DATA = data_dir
        panel = pdmod.build_panel_data(panel_path=data_dir / "panel_monthly.parquet")
        run_hmm_gate(panel, probs)


if __name__ == "__main__":
    main()
