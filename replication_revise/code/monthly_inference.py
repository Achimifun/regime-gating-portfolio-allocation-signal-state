"""Higher-powered inference on monthly portfolio return series.

The annual Sharpe-difference test in the manuscript uses only 12 paired
observations.  This module uses the 144 monthly observations, with HAC
standard errors, circular block bootstrap and the Jobson-Korke/Memmel
Sharpe test.  Seeds are averaged within a date before inference.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis")
RESULTS = BASE / "results_full"


def block_bootstrap_mean(x: np.ndarray, block: int, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    means = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, T, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block) % T) for s in starts])[:T]
        means[b] = x[idx].mean()
    lo, hi = np.quantile(means, [0.025, 0.975])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(lo), float(hi), float(min(p, 1.0))


def hac_t(x: np.ndarray, maxlags: int = 6) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    X = np.ones((len(x), 1))
    fit = sm.OLS(x, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return float(fit.tvalues[0]), float(fit.pvalues[0])


def sharpe(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * np.sqrt(12)) if len(x) > 3 and x.std(ddof=1) > 0 else np.nan


def jk_memmel(r1: np.ndarray, r2: np.ndarray) -> tuple[float, float]:
    """Jobson-Korkie test with Memmel correction, monthly Sharpe inputs."""
    r1, r2 = np.asarray(r1, float), np.asarray(r2, float)
    m = np.isfinite(r1) & np.isfinite(r2)
    r1, r2 = r1[m], r2[m]
    T = len(r1)
    s1, s2 = r1.std(ddof=1), r2.std(ddof=1)
    sr1, sr2 = r1.mean() / s1, r2.mean() / s2
    rho = np.corrcoef(r1, r2)[0, 1]
    var = (2 - 2 * rho + 0.5 * (sr1**2 + sr2**2 - 2 * sr1 * sr2 * rho**2)) / T
    z = (sr1 - sr2) / np.sqrt(var)
    from scipy.stats import norm
    p = 2 * (1 - norm.cdf(abs(z)))
    # annualize the Sharpe difference for reporting
    return float((sr1 - sr2) * np.sqrt(12)), float(p)


def analyse(monthly: pd.DataFrame, model: str, block: int = 6) -> dict:
    d = monthly[monthly["model"] == model].copy()
    if d.empty:
        return {}
    # average seeds within date
    d = d.groupby("date", as_index=False)[["net", "bench", "active", "turnover"]].mean()
    d = d.sort_values("date")
    x = d["active"].to_numpy(float)
    n = len(d)
    mean_ann = x.mean() * 12
    te = x.std(ddof=1) * np.sqrt(12)
    ir = mean_ann / te if te > 0 else np.nan
    t_hac, p_hac = hac_t(x, maxlags=6)
    lo, hi, p_boot = block_bootstrap_mean(x, block=block)
    sr_model, sr_ew = sharpe(d["net"].to_numpy()), sharpe(d["bench"].to_numpy())
    diff, p_jk = jk_memmel(d["net"].to_numpy(), d["bench"].to_numpy())
    # bootstrap the Sharpe difference
    rng = np.random.default_rng(7)
    T = n
    n_blocks = int(np.ceil(T / block))
    sds = []
    for _ in range(5000):
        starts = rng.integers(0, T, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block) % T) for s in starts])[:T]
        sds.append(sharpe(d["net"].to_numpy()[idx]) - sharpe(d["bench"].to_numpy()[idx]))
    sds = np.array(sds)
    s_lo, s_hi = np.quantile(sds, [0.025, 0.975])
    s_p = 2 * min((sds <= 0).mean(), (sds >= 0).mean())
    return {
        "model": model, "n_months": n,
        "mean_active_ann": mean_ann, "tracking_error": te, "information_ratio": ir,
        "hac_t": t_hac, "hac_p": p_hac,
        "boot_ci_lo": lo * 12, "boot_ci_hi": hi * 12, "boot_p": p_boot,
        "sharpe_model": sr_model, "sharpe_ew": sr_ew, "sharpe_diff": diff,
        "jk_p": p_jk, "sharpe_ci_lo": s_lo, "sharpe_ci_hi": s_hi, "sharpe_boot_p": s_p,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="shenzhen710")
    ap.add_argument("--block", type=int, default=6)
    args = ap.parse_args()
    monthly = pd.read_csv(RESULTS / f"monthly_returns_{args.tag}.csv", parse_dates=["date"])
    models = [m for m in monthly["model"].unique() if m != "equal_weight"]
    rows = [analyse(monthly, m, block=args.block) for m in models]
    out = pd.DataFrame(rows).sort_values("sharpe_diff", ascending=False)
    out.to_csv(RESULTS / f"monthly_inference_{args.tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(out[["model", "n_months", "mean_active_ann", "tracking_error", "information_ratio",
               "hac_t", "hac_p", "sharpe_diff", "sharpe_ci_lo", "sharpe_ci_hi", "sharpe_boot_p", "jk_p"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
