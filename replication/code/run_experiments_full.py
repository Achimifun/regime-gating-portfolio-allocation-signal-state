"""Run the rolling gated-portfolio experiment on the rebuilt full panel.

Saves window metrics and, unlike the original pipeline, the monthly net,
benchmark, active and turnover series for every model/seed/year so that
higher-powered monthly inference can be performed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis")
REPL = Path("/Users/yilewang/workspace/10-projects/29-resubmit/replication")
sys.path.insert(0, str(REPL / "code"))
sys.path.insert(0, str(BASE))

import backtest as bt  # noqa: E402
import experiments as ex  # noqa: E402
import panel_data as pdmod  # noqa: E402
from model_stable import (  # noqa: E402
    EXPERT_NAMES,
    GateConfig,
    expert_confidence,
    expert_risk,
    expert_scores,
    expert_weights,
    predict_gate,
    recent_performance,
    train_gate,
)

OUT = BASE / "results_full"
OUT.mkdir(parents=True, exist_ok=True)
DATA = BASE / "data_full_tencent"  # overridden by --data-dir


def evaluate_window(panel, scores, conf, risk, perf, window, *, seeds, cost_bps=10.0,
                    epochs=200, objective="active", grid=((0.1, 0.05), (0.3, 0.2), (0.6, 0.4))):
    tr_lo, tr_hi = window["train"]
    va_lo, va_hi = window["valid"]
    te_lo, te_hi = window["test"]
    uni, ret = panel.in_universe, panel.ret_next
    expert_w = expert_weights(scores, uni)
    static_w = expert_w.mean(axis=0)
    rows, series = [], []

    def run(name: str, w: np.ndarray, seed: int = -1) -> None:
        res = bt.run_backtest(w[te_lo:te_hi], ret[te_lo:te_hi], panel.tradable[te_lo:te_hi],
                              uni[te_lo:te_hi], cost_bps=cost_bps)
        metrics = bt.performance(res.net, res.benchmark, res.turnover)
        metrics.update(res.diagnostics)
        rows.append({"model": name, "seed": seed, "test_year": window["test_year"],
                     "n_periods": int(te_hi - te_lo), "cost_bps": cost_bps,
                     "train_years": window["train_years"], **metrics})
        n = len(res.net)
        series.append(pd.DataFrame({
            "model": name, "seed": seed, "test_year": window["test_year"],
            "date": panel.dates[te_lo:te_hi][:n],
            "net": res.net, "bench": res.benchmark, "active": res.net - res.benchmark,
            "turnover": res.turnover,
        }))

    run("equal_weight", ex.weight_equal(uni))
    run("risk_parity", ex.weight_risk_parity(uni, panel.features))
    run("static_experts", static_w)
    for k, nm in enumerate(EXPERT_NAMES):
        run(f"expert_{nm}", expert_w[k])
    run("ridge", ex.weight_ml(panel, tr_lo, tr_hi, method="ridge"))
    run("gbrt", ex.weight_ml(panel, tr_lo, tr_hi, method="gbrt"))

    for seed in seeds:
        best = None
        for risk_pen, turn_pen in grid:
            cfg = GateConfig(seed=seed, risk_penalty=risk_pen, turnover_penalty=turn_pen,
                             entropy_penalty=0.01, objective=objective, epochs=epochs)
            model, diag = train_gate(
                panel.regime[tr_lo:tr_hi], conf[tr_lo:tr_hi], risk[tr_lo:tr_hi],
                perf[:, tr_lo:tr_hi].T, expert_w[:, tr_lo:tr_hi], ret[tr_lo:tr_hi], cfg)
            g_va = predict_gate(model, panel.regime[va_lo:va_hi], conf[va_lo:va_hi],
                                risk[va_lo:va_hi], perf[:, va_lo:va_hi].T)
            w_va = np.einsum("tk,ktn->tn", g_va, expert_w[:, va_lo:va_hi])
            res_va = bt.run_backtest(w_va, ret[va_lo:va_hi], panel.tradable[va_lo:va_hi],
                                     uni[va_lo:va_hi], cost_bps=cost_bps)
            score = bt.sharpe_from_series(res_va.net)
            if best is None or (np.isfinite(score) and score > best[0]):
                best = (score, risk_pen, turn_pen, model, diag)
        _, risk_pen, turn_pen, model, diag = best
        g_all = predict_gate(model, panel.regime, conf, risk, perf.T)
        w_all = np.einsum("tk,ktn->tn", g_all, expert_w)
        run(f"gate_{objective}", w_all, seed=seed)
        rows[-1].update({"risk_penalty": risk_pen, "turnover_penalty": turn_pen,
                         "valid_sharpe": best[0], "gate_dispersion": diag["gate_dispersion"]})
    return rows, pd.concat(series, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-test", type=int, default=2014)
    ap.add_argument("--last-test", type=int, default=2025)
    ap.add_argument("--train-years", type=int, default=5)
    ap.add_argument("--seeds", default="7,19,42")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--objective", default="active")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-codes", type=int, default=None)
    ap.add_argument("--sample-seed", type=int, default=42)
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(","))

    data_dir = Path(args.data_dir) if args.data_dir else DATA
    pdmod.DATA = data_dir
    panel = pdmod.build_panel_data(panel_path=data_dir / "panel_monthly.parquet")
    if args.n_codes:
        rng = np.random.default_rng(args.sample_seed)
        keep = np.sort(rng.choice(panel.n_assets, size=min(args.n_codes, panel.n_assets), replace=False))
        panel = type(panel)(
            dates=panel.dates, codes=[panel.codes[i] for i in keep],
            features={k: v[:, keep] for k, v in panel.features.items()},
            ret_next=panel.ret_next[:, keep], tradable=panel.tradable[:, keep],
            in_universe=panel.in_universe[:, keep], regime=panel.regime,
            regime_names=panel.regime_names,
            industry=None if panel.industry is None else panel.industry[:, keep],
            meta={**panel.meta, "sampled": args.n_codes, "sample_seed": args.sample_seed},
        )
    print(f"panel T={panel.n_periods} N={panel.n_assets} mean universe={panel.meta['mean_universe']:.1f}", flush=True)

    x_all, feat_names = ex.feature_tensor(panel)
    scores = expert_scores({n: panel.features[n] for n in feat_names})
    ew_all = expert_weights(scores, panel.in_universe)
    conf = expert_confidence(scores, panel.in_universe).T
    vol_feat = panel.features.get("vol60", np.zeros_like(panel.in_universe))
    risk = expert_risk(ew_all, vol_feat).T
    expert_port_ret = np.einsum("ktn,tn->tk", ew_all, np.nan_to_num(panel.ret_next))
    perf = recent_performance(expert_port_ret.T)

    windows = ex.make_windows(panel, args.first_test, args.last_test, train_years=args.train_years)
    print(f"windows={len(windows)}", flush=True)
    all_rows, all_series = [], []
    for w in windows:
        rows, series = evaluate_window(panel, scores, conf, risk, perf, w, seeds=seeds,
                                       epochs=args.epochs, cost_bps=args.cost_bps, objective=args.objective)
        all_rows.extend(rows)
        all_series.append(series)
        gate = [r for r in rows if r["model"].startswith("gate_") and r["seed"] == seeds[0]][0]
        ew = [r for r in rows if r["model"] == "equal_weight"][0]
        print(f"{w['test_year']}: gate={gate['sharpe']:.3f} ew={ew['sharpe']:.3f} "
              f"diff={gate['sharpe']-ew['sharpe']:+.3f}", flush=True)

    frame = pd.DataFrame(all_rows)
    monthly = pd.concat(all_series, ignore_index=True)
    frame.to_csv(OUT / f"window_metrics_{args.tag}.csv", index=False)
    monthly.to_csv(OUT / f"monthly_returns_{args.tag}.csv", index=False)
    metric_cols = ["cagr", "vol", "sharpe", "sortino", "max_drawdown", "cvar_5", "avg_turnover",
                   "mean_active", "sharpe_active", "mean_active_exposure"]
    model_year = frame.groupby(["model", "test_year"])[metric_cols].mean().reset_index()
    summary = model_year.groupby("model")[metric_cols].mean().sort_values("sharpe", ascending=False)
    summary.to_csv(OUT / f"summary_{args.tag}.csv")
    (OUT / f"manifest_{args.tag}.json").write_text(json.dumps({
        "first_test": args.first_test, "last_test": args.last_test, "train_years": args.train_years,
        "seeds": list(seeds), "epochs": args.epochs, "cost_bps": args.cost_bps,
        "panel": panel.meta, "n_windows": len(windows)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
