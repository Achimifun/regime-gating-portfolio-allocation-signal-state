"""Download full SH/SZ A-share history via AkShare's Sina endpoint."""
from __future__ import annotations

import concurrent.futures as cf
import json
import threading
import time
from pathlib import Path

import pandas as pd

OUT = Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis/data_full_ak")
DAILY = OUT / "daily"
DAILY.mkdir(parents=True, exist_ok=True)
lock = threading.Lock()
done = 0
failed: list[str] = []


def symbol(code: str) -> str:
    return ("sh" if code.startswith(("6", "9")) else "sz") + code


def fetch(code: str) -> str:
    global done
    path = DAILY / f"{code}.parquet"
    if path.exists():
        with lock:
            done += 1
        return "cached"
    try:
        import akshare as ak
        df = ak.stock_zh_a_daily(symbol=symbol(code), start_date="20050101",
                                 end_date="20261214", adjust="hfq")
        if df is None or df.empty:
            raise RuntimeError("empty")
        df = df[["date", "open", "high", "low", "close", "volume", "amount", "turnover"]].copy()
        df["date"] = pd.to_datetime(df["date"])
        df.insert(0, "code", code)
        df.to_parquet(path, index=False, compression="zstd")
        status = "ok"
    except Exception as exc:  # noqa: BLE001
        with lock:
            failed.append(f"{code}:{type(exc).__name__}")
        status = "fail"
    with lock:
        done += 1
        n = done
    if n % 200 == 0:
        print(f"progress {n} failed={len(failed)}", flush=True)
    return status


def main() -> None:
    sec = pd.read_parquet("/Users/yilewang/workspace/10-projects/29-resubmit/analysis/data_full_tencent/securities.parquet")
    codes = sec["code"].astype(str).str.zfill(6).tolist()
    print(f"universe={len(codes)}", flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(fetch, codes))
    manifest = {"requested": len(codes), "downloaded": len(list(DAILY.glob("*.parquet"))),
                "failed": failed, "seconds": round(time.time() - t0, 1)}
    (OUT / "download_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "failed"}, ensure_ascii=False))
    print("failed", len(failed))


if __name__ == "__main__":
    main()
