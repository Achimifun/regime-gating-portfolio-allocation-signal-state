"""Build a point-in-time monthly panel from the downloaded Tencent hfq data.

Replicates the paper's panel rules: month-end formation, execution at the
first trading day of t+1, exit at the first trading day of t+2, six-month
listing filter, ST filter, liquidity filter, and delisting buffer.

The only intentional deviation is turnover: because the public kline feed
has no free-float turnover field, the low-turnover signal uses abnormal
volume (20-day mean / 250-day mean), as the manuscript states.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis")
OUT = BASE / "data_full_tencent"
DAILY = OUT / "daily"
ST_PATTERN = r"(?:ST|\*|退$|退市|摘牌)"


def limit_pct(code: str) -> float:
    return 0.20 if code.startswith(("688", "689", "300", "301")) else 0.10


def build(limit_files: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    files = sorted(DAILY.glob("*.parquet"))
    if limit_files:
        files = files[:limit_files]
    print(f"daily files={len(files)}", flush=True)
    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    print(f"daily rows={len(df):,} codes={df['code'].nunique():,}", flush=True)

    g = df.groupby("code", sort=False)
    df["ret"] = g["close"].pct_change()
    df.loc[df["ret"].abs() > 0.45, "ret"] = np.nan
    for w in (20, 60, 120, 250):
        df[f"mom{w}"] = g["close"].transform(lambda s: s.pct_change(w))
    df["vol60"] = g["ret"].transform(lambda s: s.rolling(60, min_periods=40).std() * np.sqrt(252))
    df["vol20"] = g["ret"].transform(lambda s: s.rolling(20, min_periods=15).std() * np.sqrt(252))
    vma20 = g["volume"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    vma250 = g["volume"].transform(lambda s: s.rolling(250, min_periods=120).mean())
    df["turnover20"] = vma20 / vma250.replace(0, np.nan)
    df["amount"] = df["close"] * df["volume"]
    df["amount20"] = g["amount"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    df["n_hist"] = g.cumcount() + 1

    mkt = df.groupby("date")["ret"].transform("mean")
    df["mkt_ret"] = mkt
    df["ret_x_mkt"] = df["ret"] * mkt
    df["mkt_sq"] = mkt ** 2
    r = df.groupby("code", sort=False)
    cov = r["ret_x_mkt"].transform(lambda s: s.rolling(120, min_periods=80).mean()) - r["ret"].transform(
        lambda s: s.rolling(120, min_periods=80).mean()) * r["mkt_ret"].transform(
        lambda s: s.rolling(120, min_periods=80).mean())
    var = r["mkt_sq"].transform(lambda s: s.rolling(120, min_periods=80).mean()) - r["mkt_ret"].transform(
        lambda s: s.rolling(120, min_periods=80).mean()) ** 2
    df["beta120"] = cov / var.replace(0, np.nan)

    lp = df["code"].map(limit_pct)
    df["high_limit"] = (df["ret"] >= lp - 0.002).astype(float)
    df["low_limit"] = (df["ret"] <= -lp + 0.002).astype(float)
    df["ym"] = df["date"].dt.to_period("M")
    print("daily features built", flush=True)

    # first/last day rows per code-month
    idx_first = df.groupby(["code", "ym"], sort=True)["date"].idxmin()
    idx_last = df.groupby(["code", "ym"], sort=True)["date"].idxmax()
    first = df.loc[idx_first, ["code", "ym", "date", "close", "high_limit", "low_limit", "amount", "n_hist"]].rename(
        columns={"date": "m_first", "close": "close_first", "high_limit": "limit_up_first",
                 "low_limit": "limit_dn_first", "amount": "amount_first", "n_hist": "n_hist_first"})
    last = df.loc[idx_last, ["code", "ym", "date", "close", "mom20", "mom60", "mom120", "mom250",
                             "vol60", "vol20", "turnover20", "amount20", "beta120"]].rename(
        columns={"date": "m_last", "close": "close_last"})
    agg = df.groupby(["code", "ym"], sort=True).agg(
        n_days=("date", "size"),
        amount_mean=("amount", "mean"),
        volume_mean=("volume", "mean"),
        limit_up_days=("high_limit", "sum"),
        limit_dn_days=("low_limit", "sum"),
    ).reset_index()
    panel = agg.merge(first, on=["code", "ym"], how="left").merge(last, on=["code", "ym"], how="left")
    panel["ym_period"] = panel["ym"]
    panel["ym"] = panel["ym"].astype(str)
    panel["month_end"] = panel["m_last"]
    panel = panel.sort_values(["code", "ym_period"]).reset_index(drop=True)

    # first three trading days of the execution month
    df["day_rank"] = df.groupby(["code", "ym"], sort=False).cumcount()
    early = df[df["day_rank"] < 3].groupby(["code", "ym"], sort=True)["high_limit"].max().rename("blocked").reset_index()
    early["ym"] = early["ym"].astype(str)
    panel = panel.merge(early, on=["code", "ym"], how="left")
    panel["blocked"] = panel["blocked"].fillna(0.0)

    gg = panel.groupby("code", sort=False)
    panel["exec_date"] = gg["m_first"].shift(-1)
    panel["exit_date"] = gg["m_first"].shift(-2)
    panel["ym_next"] = gg["ym_period"].shift(-1)
    panel["close_exec"] = gg["close_first"].shift(-1)
    panel["close_exit"] = gg["close_first"].shift(-2)
    contiguous = panel["ym_next"] == (panel["ym_period"] + 1)
    valid = contiguous & panel["close_exec"].notna() & panel["close_exit"].notna()
    panel["ret_next"] = np.where(valid, panel["close_exit"] / panel["close_exec"] - 1.0, np.nan)

    sec = pd.read_parquet(OUT / "securities.parquet")
    sec = sec[["code", "name", "exchange", "list_date", "industry", "is_delisted"]]
    panel = panel.merge(sec, on="code", how="left")
    # only a genuine delisting gets the -100% buffer; a suspension is dropped
    panel["is_delist_buffer"] = (
        panel["close_exec"].notna() & panel["close_exit"].isna() & panel["is_delisted"].fillna(False)
    )
    panel.loc[panel["is_delist_buffer"], "ret_next"] = -1.0
    panel["tradable"] = np.where(panel["blocked"] > 0, 0.0, 1.0)
    panel.loc[panel["close_exec"].isna() & ~panel["is_delist_buffer"], "tradable"] = 0.0
    panel["is_st"] = panel["name"].str.contains(ST_PATTERN, na=False, regex=True)
    panel["month_end"] = pd.to_datetime(panel["month_end"])
    panel["listed_months"] = ((panel["month_end"] - pd.to_datetime(panel["list_date"])).dt.days / 30.44).fillna(0)
    panel["liquid_rank"] = panel.groupby("ym")["volume_mean"].rank(pct=True)
    panel["in_universe"] = (
        (panel["n_days"] >= 5)
        & (~panel["is_st"])
        & (panel["listed_months"] >= 6)
        & (panel["liquid_rank"] >= 0.30)
        & panel["close_last"].notna()
    )
    # drop the last two global months: their exit price is unobserved
    last_two = sorted(panel["ym"].unique())[-2:]
    panel = panel[~panel["ym"].isin(last_two)].copy()
    print(f"panel rows={len(panel):,} codes={panel['code'].nunique():,} months={panel['ym'].nunique()}", flush=True)

    uni = panel[panel["in_universe"] & panel["ret_next"].notna()].copy()
    mkt_idx = uni.groupby("ym").agg(
        mkt_ret=("ret_next", "mean"),
        mkt_ret_med=("ret_next", "median"),
        cs_disp=("ret_next", "std"),
        n_stocks=("code", "size"),
        up_share=("ret_next", lambda s: float((s > 0).mean())),
    ).reset_index().sort_values("ym").reset_index(drop=True)
    mkt_idx["mkt_cum"] = (1.0 + mkt_idx["mkt_ret"]).cumprod()
    mkt_idx["mkt_ret_3m"] = mkt_idx["mkt_cum"].pct_change(3)
    mkt_idx["mkt_ret_12m"] = mkt_idx["mkt_cum"].pct_change(12)
    mkt_idx["mkt_vol_6m"] = mkt_idx["mkt_ret"].rolling(6, min_periods=4).std() * np.sqrt(12)
    mkt_idx["mkt_vol_12m"] = mkt_idx["mkt_ret"].rolling(12, min_periods=8).std() * np.sqrt(12)
    roll_max = mkt_idx["mkt_cum"].rolling(12, min_periods=6).max()
    mkt_idx["mkt_drawdown_1y"] = mkt_idx["mkt_cum"] / roll_max - 1.0
    mkt_idx["mkt_ma6"] = mkt_idx["mkt_cum"].rolling(6, min_periods=4).mean()
    mkt_idx["mkt_trend_6m"] = mkt_idx["mkt_cum"] / mkt_idx["mkt_ma6"] - 1.0
    return panel, mkt_idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-files", type=int, default=None)
    args = ap.parse_args()
    panel, mkt = build(args.limit_files)
    panel.to_parquet(OUT / "panel_monthly.parquet", index=False, compression="zstd")
    mkt.to_parquet(OUT / "index_daily.parquet", index=False, compression="zstd")
    manifest = {
        "panel_rows": int(len(panel)),
        "panel_codes": int(panel["code"].nunique()),
        "months": int(panel["ym"].nunique()),
        "month_min": str(panel["month_end"].min().date()),
        "month_max": str(panel["month_end"].max().date()),
        "mean_universe": float(panel["in_universe"].groupby(panel["ym"]).sum().mean()),
        "n_delist_buffer": int(panel["is_delist_buffer"].sum()),
        "rules": {"min_month_days": 5, "liquidity_quantile": 0.30, "min_listed_months": 6,
                  "st_pattern": ST_PATTERN, "turnover_definition": "mean(volume,20)/mean(volume,250)"},
    }
    (OUT / "panel_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
