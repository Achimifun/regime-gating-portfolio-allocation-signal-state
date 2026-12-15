"""Second-order complementarity estimated from daily returns.

The monthly estimator in the manuscript uses one observation per month per
expert.  Conditional variances and correlations of expert portfolios can be
estimated from the ~21 daily observations inside each holding month, which
raises the effective sample size by roughly a factor of 21.  The regime
partition is unchanged; only the measurement frequency of second moments is.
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

import complementarity as cp  # noqa: E402
import panel_data as pdmod  # noqa: E402
from model import expert_scores, expert_weights, EXPERT_FEATURES  # noqa: E402


def daily_return_matrix(daily_dir: Path, codes: list[str]) -> pd.DataFrame:
    frames = []
    for i, code in enumerate(codes):
        p = daily_dir / f"{code}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=["date", "close"])
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values("date")
        d["ret"] = d["close"].pct_change()
        d["ret"] = d["ret"].where(d["ret"].abs() <= 0.45)
        frames.append(d.set_index("date")["ret"].rename(code))
        if (i + 1) % 500 == 0:
            print(f"  loaded {i+1} files", flush=True)
    mat = pd.concat(frames, axis=1).sort_index()
    return mat


def second_moment_stats(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R: (D, K) daily expert returns -> vols (K,), corr (K, K)."""
    R = R[np.isfinite(R).all(axis=1)]
    if len(R) < 5:
        return np.full(R.shape[1], np.nan), np.full((R.shape[1], R.shape[1]), np.nan)
    sd = R.std(axis=0, ddof=1)
    corr = np.corrcoef(R, rowvar=False)
    return sd, corr


def gamma2_from_stats(vol: np.ndarray, corr: np.ndarray, states: np.ndarray) -> tuple[float, float]:
    """vol/corr: (T, K) and (T, K, K); states: (T,) in {0,1,2}."""
    T, K = vol.shape
    valid = np.isfinite(vol).all(axis=1) & (states >= 0)
    uniq = np.unique(states[valid])
    if len(uniq) < 2:
        return np.nan, np.nan
    pi = np.array([(states[valid] == s).mean() for s in uniq])
    v_s = np.stack([vol[valid][states[valid] == s].mean(axis=0) for s in uniq])
    v_bar = pi @ v_s
    gamma_vol = float((pi[:, None] * (v_s - v_bar[None, :]) ** 2).sum() / K)
    # correlation component: average over k of squared deviation of its
    # correlation vector with the other experts
    gamma_corr = 0.0
    for k in range(K):
        others = [j for j in range(K) if j != k]
        c_s = np.stack([corr[valid][states[valid] == s][:, k, others].mean(axis=0) for s in uniq])
        c_bar = pi @ c_s
        gamma_corr += float((pi[:, None] * (c_s - c_bar[None, :]) ** 2).sum())
    gamma_corr /= K
    return gamma_vol, gamma_corr


def block_permute_states(states: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block permutation of the state sequence (keeps persistence)."""
    T = len(states)
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=n_blocks)
    idx = np.concatenate([(np.arange(s, s + block) % T) for s in starts])[:T]
    return states[idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(BASE / "data_full_tencent"))
    ap.add_argument("--tag", default="test")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--block", type=int, default=12)
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    daily_dir = data_dir / "daily"

    pdmod.DATA = data_dir
    panel = pdmod.build_panel_data(panel_path=data_dir / "panel_monthly.parquet")
    names = [n for n in EXPERT_FEATURES if n in panel.features]
    scores = expert_scores({n: panel.features[n] for n in names})
    ew = expert_weights(scores, panel.in_universe)      # (K,T,N)
    idx = panel.regime_names.index("mkt_ret_12m") if "mkt_ret_12m" in panel.regime_names else 0
    states = cp.assign_states(panel.regime[:, idx], 3)
    T, K = panel.n_periods, ew.shape[0]
    print(f"panel T={T} N={panel.n_assets} K={K} states={np.bincount(states[states>=0])}", flush=True)

    print("building daily return matrix", flush=True)
    ret_mat = daily_return_matrix(daily_dir, panel.codes)
    print(f"daily matrix {ret_mat.shape}", flush=True)
    ret_mat.index = pd.DatetimeIndex(ret_mat.index)
    ym_of_date = ret_mat.index.to_period("M")

    vol_d = np.full((T, K), np.nan)
    corr_d = np.full((T, K, K), np.nan)
    vol_m = np.full((T, K), np.nan)
    corr_m = np.full((T, K, K), np.nan)
    for t in range(T - 1):
        next_ym = panel.dates[t].to_period("M") + 1
        rows = np.where(ym_of_date == next_ym)[0]
        if len(rows) < 5:
            continue
        X = ret_mat.iloc[rows].to_numpy(dtype=float)          # (D, N)
        W = ew[:, t, :]                                      # (K, N)
        D = X.shape[0]
        R = np.zeros((D, K))
        for d in range(D):
            ok = np.isfinite(X[d])
            if ok.sum() < 10:
                continue
            w = W[:, ok]
            denom = w.sum(axis=1)
            good = denom > 1e-8
            if good.any():
                R[d, good] = (w[good] @ np.nan_to_num(X[d, ok])) / denom[good]
        if np.isfinite(R).sum() < 5:
            continue
        vol_d[t], corr_d[t] = second_moment_stats(R)
        # monthly expert portfolio return: use the same month's return from panel
        r_m = np.nan_to_num(panel.ret_next[t])
        port = W @ r_m
        vol_m[t] = port  # temp; computed properly below
    # monthly volatility/correlation from monthly expert portfolio returns
    expert_ret = np.einsum("ktn,tn->tk", ew, np.nan_to_num(panel.ret_next))
    for s in np.unique(states[states >= 0]):
        mask = states == s
        sub = expert_ret[mask]
        sd = sub.std(axis=0, ddof=1)
        vol_m[mask] = sd
        corr_m[mask] = np.corrcoef(sub, rowvar=False)

    g2_vol_d, g2_corr_d = gamma2_from_stats(vol_d, corr_d, states)
    g2_vol_m, g2_corr_m = gamma2_from_stats(vol_m, corr_m, states)
    print(f"daily: gamma_vol={g2_vol_d:.4e} gamma_corr={g2_corr_d:.4e}", flush=True)
    print(f"monthly: gamma_vol={g2_vol_m:.4e} gamma_corr={g2_corr_m:.4e}", flush=True)

    rng = np.random.default_rng(42)
    boot_d, boot_m = [], []
    for b in range(args.n_boot):
        st = block_permute_states(states, args.block, rng)
        bv, bc = gamma2_from_stats(vol_d, corr_d, st)
        boot_d.append(bv + bc)
        bv, bc = gamma2_from_stats(vol_m, corr_m, st)
        boot_m.append(bv + bc)
    boot_d, boot_m = np.array(boot_d), np.array(boot_m)
    obs_d = g2_vol_d + g2_corr_d
    obs_m = g2_vol_m + g2_corr_m
    out = {
        "tag": args.tag, "block": args.block, "n_boot": args.n_boot,
        "daily": {"gamma_vol": g2_vol_d, "gamma_corr": g2_corr_d, "gamma_total": obs_d,
                  "theta95_total": float(np.quantile(boot_d, 0.95)),
                  "theta_mean_total": float(boot_d.mean()),
                  "p_total": float((boot_d >= obs_d).mean())},
        "monthly": {"gamma_vol": g2_vol_m, "gamma_corr": g2_corr_m, "gamma_total": obs_m,
                    "theta95_total": float(np.quantile(boot_m, 0.95)),
                    "theta_mean_total": float(boot_m.mean()),
                    "p_total": float((boot_m >= obs_m).mean())},
    }
    (BASE / "results_full" / f"daily_second_moment_{args.tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
