"""Marginal effects and regime-definition robustness on the full panel."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis")
REPL = Path("/Users/yilewang/workspace/10-projects/29-resubmit/replication")
sys.path.insert(0, str(REPL / "code")); sys.path.insert(0, str(BASE))
import backtest as bt  # noqa: E402
import complementarity as cp  # noqa: E402
import experiments as ex  # noqa: E402
import panel_data as pdmod  # noqa: E402
from model_stable import (GateConfig, expert_confidence, expert_risk, expert_scores,  # noqa: E402
                          expert_weights, predict_gate, recent_performance, train_gate)

DATA = BASE / "data_full_ak"
OUT = BASE / "results_full"
GRID = ((0.1, 0.05), (0.3, 0.2), (0.6, 0.4))


def evaluate(panel, prep, window, reg_tr, reg_all, *, seed=7, epochs=200, grid=GRID):
    tr_lo, tr_hi = window["train"]; va_lo, va_hi = window["valid"]; te_lo, te_hi = window["test"]
    best = None
    for rp, tp in grid:
        cfg = GateConfig(seed=seed, risk_penalty=rp, turnover_penalty=tp, entropy_penalty=0.01,
                         objective="active", epochs=epochs)
        model, _ = train_gate(reg_tr[tr_lo:tr_hi], prep["conf"][tr_lo:tr_hi], prep["risk"][tr_lo:tr_hi],
                              prep["perf"][:, tr_lo:tr_hi].T, prep["ew"][:, tr_lo:tr_hi],
                              panel.ret_next[tr_lo:tr_hi], cfg)
        gva = predict_gate(model, reg_tr[va_lo:va_hi], prep["conf"][va_lo:va_hi],
                           prep["risk"][va_lo:va_hi], prep["perf"][:, va_lo:va_hi].T)
        wva = np.einsum("tk,ktn->tn", gva, prep["ew"][:, va_lo:va_hi])
        rva = bt.run_backtest(wva, panel.ret_next[va_lo:va_hi], panel.tradable[va_lo:va_hi],
                              panel.in_universe[va_lo:va_hi], cost_bps=10.0)
        sc = bt.sharpe_from_series(rva.net)
        if best is None or (np.isfinite(sc) and sc > best[0]):
            best = (sc, model)
    model = best[1]
    g = predict_gate(model, reg_all, prep["conf"], prep["risk"], prep["perf"].T)
    w = np.einsum("tk,ktn->tn", g, prep["ew"])
    res = bt.run_backtest(w[te_lo:te_hi], panel.ret_next[te_lo:te_hi], panel.tradable[te_lo:te_hi],
                          panel.in_universe[te_lo:te_hi], cost_bps=10.0)
    m = bt.performance(res.net, res.benchmark, res.turnover)
    return m, res


def prep_panel(panel):
    names = [n for n in ex.EXPERT_FEATURES if n in panel.features]
    scores = expert_scores({n: panel.features[n] for n in names})
    ew = expert_weights(scores, panel.in_universe)
    conf = expert_confidence(scores, panel.in_universe).T
    vol = panel.features.get("vol60", np.zeros_like(panel.in_universe))
    risk = expert_risk(ew, vol).T
    er = np.einsum("ktn,tn->tk", ew, np.nan_to_num(panel.ret_next))
    perf = recent_performance(er.T)
    return {"ew": ew, "conf": conf, "risk": risk, "perf": perf}


def main() -> None:
    pdmod.DATA = DATA
    panel = pdmod.build_panel_data(panel_path=DATA / "panel_monthly.parquet")
    prep = prep_panel(panel)
    idx = panel.regime_names.index("mkt_ret_12m")

    # 1) number of regimes
    rows = []
    for S in (2, 3, 4):
        states = cp.assign_states(panel.regime[:, idx], S)
        onehot = np.eye(S)[np.clip(states, 0, S - 1)]
        reg_all = np.concatenate([panel.regime, onehot], axis=1)
        for w in ex.make_windows(panel, 2014, 2025, train_years=5):
            m, _ = evaluate(panel, prep, w, reg_all, reg_all, seed=7, epochs=200)
            rows.append({"model": f"gate_S{S}", "S": S, "test_year": w["test_year"], **m})
    sdf = pd.DataFrame(rows)
    sdf.to_csv(OUT / "marginal_states_full.csv", index=False)
    print("states done", flush=True)
    print(sdf.groupby("S")[["sharpe", "mean_active", "avg_turnover"]].mean().round(3))

    # 2) training window
    rows = []
    for ty in (3, 5, 8):
        for w in ex.make_windows(panel, 2014, 2025, train_years=ty):
            m, _ = evaluate(panel, prep, w, panel.regime, panel.regime, seed=7, epochs=200)
            rows.append({"model": f"gate_train{ty}", "train_years": ty, "test_year": w["test_year"], **m})
    tdf = pd.DataFrame(rows)
    tdf.to_csv(OUT / "marginal_train_full.csv", index=False)
    print("train done", flush=True)
    print(tdf.groupby("train_years")[["sharpe", "mean_active", "avg_turnover"]].mean().round(3))

    # 3) regime definitions
    rows = []
    for var, S in [(v, s) for v in ("mkt_ret_12m", "mkt_vol_6m", "mkt_drawdown_1y", "cs_disp") for s in (2, 3)]:
        j = panel.regime_names.index(var)
        states = cp.assign_states(panel.regime[:, j], S)
        onehot = np.eye(S)[np.clip(states, 0, S - 1)]
        reg_all = np.concatenate([panel.regime, onehot], axis=1)
        for w in ex.make_windows(panel, 2014, 2025, train_years=5):
            m, _ = evaluate(panel, prep, w, reg_all, reg_all, seed=7, epochs=150, grid=((0.3, 0.2),))
            rows.append({"model": f"gate_{var}_S{S}", "variable": var, "S": S,
                         "test_year": w["test_year"], **m})
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT / "regimedef_full.csv", index=False)
    print("regime defs done", flush=True)
    print(rdf.groupby(["variable", "S"])[["sharpe", "mean_active"]].mean().round(3))


if __name__ == "__main__":
    main()
