# -*- coding: utf-8 -*-
"""analysis：logit analysis probit。

analysis：analysis，analysis Noanalysis。
analysis：
- analysis（analysis）analysis，analysis「analysis」analysis
  （analysis），analysis Lowanalysis；
- 「analysis」analysis，analysis，analysis。

Dependent variable（analysis，analysis）：
- analysis：analysis 6 analysis，analysis Highanalysis 1；
- analysis：analysis 12 analysis，analysis Lowanalysis（analysis）analysis 1；
- analysis：analysis（analysis 12 analysis）analysis 1。
analysis Variableanalysis。analysis Newey-West（HAC，6 analysis）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "syseng" / "results"
OUT.mkdir(parents=True, exist_ok=True)

VARS_CN = {
    "mkt_ret_l1": "analysis（analysis）",
    "mkt_ret_3m_l1": "analysis（analysis 3 analysis）",
    "mkt_vol_6m_l1": "analysis（analysis 6 analysis）",
    "mkt_drawdown_1y_l1": "analysis（analysis 1 analysis）",
    "cs_disp_l1": "Cross-sectional dispersion",
    "up_share_l1": "analysis",
}


def build() -> pd.DataFrame:
    idx = pd.read_parquet(ROOT / "data" / "index_daily.parquet")
    idx["date"] = pd.to_datetime(idx["ym_period_str"] + "-01")
    d = idx[["date", "mkt_ret", "mkt_ret_3m", "mkt_vol_6m", "mkt_drawdown_1y",
             "cs_disp", "up_share", "mkt_ret_12m"]].copy()
    d = d.sort_values("date").reset_index(drop=True)

    # analysis：analysis（12 analysis）analysis（6 analysis）
    d["state_ret"] = pd.qcut(d["mkt_ret_12m"].rank(method="first"), 3, labels=False)
    d["state_vol"] = pd.qcut(d["mkt_vol_6m"].rank(method="first"), 3, labels=False)

    # Dependent variable：analysis
    d["y_bear"] = (d["state_ret"].shift(-1) == 0).astype(float)     # analysis Lowanalysis
    d["y_highvol"] = (d["state_vol"].shift(-1) == 2).astype(float)  # analysis Highanalysis
    d["y_switch"] = (d["state_ret"].shift(-1) != d["state_ret"]).astype(float)

    # analysis Variable：analysis
    for c in ["mkt_ret", "mkt_ret_3m", "mkt_vol_6m", "mkt_drawdown_1y", "cs_disp", "up_share"]:
        d[f"{c}_l1"] = d[c].shift(1)

    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    # analysis Variable，analysis Coefficientanalysis
    xs = list(VARS_CN)
    d[[f"z_{x}" for x in xs]] = (d[xs] - d[xs].mean()) / d[xs].std(ddof=1)
    return d


def fit(d: pd.DataFrame, y: str, zs: list[str], model: str) -> dict:
    X = sm.add_constant(d[zs])
    yy = d[y]
    cls = sm.Logit if model == "logit" else sm.Probit
    res = cls(yy, X).fit(disp=False, cov_type="HAC", cov_kwds={"maxlags": 6})
    # analysis：AME_j = mean( beta_j * f(X'beta) )，logit analysis Λ(1-Λ)，probit analysis φ
    eta = np.asarray(X @ res.params, dtype=float)
    if model == "logit":
        f = (1.0 / (1.0 + np.exp(-eta)))
        dens = f * (1 - f)
    else:
        dens = np.exp(-0.5 * eta ** 2) / np.sqrt(2 * np.pi)
    ame, ame_p = {}, {}
    for z in zs:
        ame[z] = float(np.mean(res.params[z] * dens))
        ame_p[z] = float(res.pvalues[z])
    pred = (res.predict(X) > yy.mean()).astype(float)
    return {
        "model": model, "y": y, "n": int(res.nobs),
        "pseudo_r2": float(res.prsquared),
        "hit_rate": float((pred == yy).mean()),
        "base_rate": float(yy.mean()),
        "llf": float(res.llf),
        "params": {z: float(b) for z, b in res.params.items()},
        "pvalues": {z: float(p) for z, p in res.pvalues.items()},
        "ame": ame, "ame_p": ame_p,
    }


def rolling_hit(d: pd.DataFrame, y: str, zs: list[str], model: str,
                min_train: int = 60) -> float:
    """analysis Out-of-sample accuracy：analysis，analysis、analysis。"""
    hit, tot = 0, 0
    for t in range(min_train, len(d)):
        tr = d.iloc[:t]
        te = d.iloc[[t]]
        try:
            X = sm.add_constant(tr[zs])
            cls = sm.Logit if model == "logit" else sm.Probit
            res = cls(tr[y], X).fit(disp=False)
            p = float(res.predict(sm.add_constant(te[zs], has_constant="add")).iloc[0])
        except Exception:  # noqa: BLE001
            continue
        pred = 1.0 if p > 0.5 else 0.0
        hit += int(pred == float(te[y].iloc[0]))
        tot += 1
    return hit / tot if tot else np.nan


def main() -> None:
    d = build()
    zs = [f"z_{x}" for x in VARS_CN]
    specs = [("y_highvol", "analysis（Highanalysis）"), ("y_bear", "analysis（analysis）"),
             ("y_switch", "analysis（analysis）")]
    rows, detail = [], {}
    for y, label in specs:
        for model in ("logit", "probit"):
            r = fit(d, y, zs, model)
            r["label"] = label
            r["oos_hit"] = rolling_hit(d, y, zs, model)
            detail[f"{y}_{model}"] = r
            rows.append({
                "Dependent variable": label, "Model": model, "Observations": r["n"],
                "Base rate": round(r["base_rate"], 3),
                "analysis R²": round(r["pseudo_r2"], 3),
                "In-sample accuracy": round(r["hit_rate"], 3),
                "Out-of-sample accuracy": round(r["oos_hit"], 3),
            })

    pd.DataFrame(rows).to_csv(OUT / "logit_probit_summary.csv", index=False,
                              encoding="utf-8-sig")
    (OUT / "logit_probit_detail.json").write_text(
        json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 78)
    print("analysis（Dependent variable：analysis，analysis Variableanalysis，HAC(6) analysis）")
    for r in rows:
        print(f"  {r['Dependent variable']:<22s} {r['Model']:<7s} n={r['Observations']:<4d} "
              f"Base rate={r['Base rate']:.2f} analysisR²={r['analysis R²']:.3f} "
              f"analysis Mediumanalysis={r['In-sample accuracy']:.3f}（analysis {r['Out-of-sample accuracy']:.3f}）")
    print()
    for key in ("y_highvol_logit", "y_bear_logit"):
        r = detail[key]
        print(f"[{r['label']}] logit analysis（analysis 1 analysis）：")
        for z, cn in VARS_CN.items():
            a = r["ame"].get(f"z_{z}", np.nan)
            p = r["ame_p"].get(f"z_{z}", np.nan)
            star = "**" if p < 0.05 else ("*" if p < 0.1 else "  ")
            print(f"    {cn:<18s} {a:+.3f}  (p={p:.3f}) {star}")
        print()
    print("=" * 78)


if __name__ == "__main__":
    main()
