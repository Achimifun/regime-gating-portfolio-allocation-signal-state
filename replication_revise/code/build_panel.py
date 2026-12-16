"""Rebuild panel_monthly.parquet from the archived daily data.

Run with the project venv; this only uses the replication package's functions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/Users/yilewang/workspace/10-projects/29-resubmit/replication")
sys.path.insert(0, str(ROOT / "code"))

import panel_ashare as pa  # noqa: E402

daily, sec, _ = pa.load_inputs.__wrapped__() if hasattr(pa.load_inputs, "__wrapped__") else (None, None, None)

import pandas as pd  # noqa: E402

DATA = ROOT / "data"
daily = pd.read_parquet(DATA / "a_share_daily.parquet")
sec = pd.read_parquet(DATA / "a_share_securities.parquet")
daily["date"] = pd.to_datetime(daily["date"])
for col in ("close", "volume", "amount", "turnover"):
    daily[col] = pd.to_numeric(daily[col], errors="coerce")

print(f"daily rows={len(daily):,} codes={daily['code'].nunique():,}", flush=True)
feat = pa.build_daily_features(daily)
print("daily features built", flush=True)
panel = pa.build_monthly_panel(feat, sec)
print(f"panel rows={len(panel):,} codes={panel['code'].nunique():,} months={panel['ym'].nunique():,}", flush=True)
panel.to_parquet(DATA / "panel_monthly.parquet", index=False, compression="zstd")

manifest = {
    "source_daily_rows": int(len(daily)),
    "source_codes": int(daily["code"].nunique()),
    "panel_rows": int(len(panel)),
    "panel_codes": int(panel["code"].nunique()),
    "months": int(panel["ym"].nunique()),
    "month_min": str(panel["month_end"].min().date()),
    "month_max": str(panel["month_end"].max().date()),
    "n_delist_buffer": int(panel["is_delist_buffer"].sum()),
    "output": "panel_monthly.parquet",
    "execution_rule": "weights at month-end t close; executed at first trading day of t+1 close; return to first trading day of t+2 close",
    "rules": {
        "st_pattern": pa.ST_PATTERN,
        "liquidity_quantile": pa.LIQUIDITY_QUANTILE,
        "min_month_days": pa.MIN_MONTH_DAYS,
    },
}
(DATA / "panel_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(manifest, ensure_ascii=False, indent=2))
