"""Download the full SH/SZ A-share daily universe into analysis/data_full.

Uses the archived Eastmoney helper. Output is kept outside the replication
package so the original archived files are never modified.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import threading
import time
from pathlib import Path

import pandas as pd

CODE = Path("/Users/yilewang/workspace/10-projects/29-resubmit/replication/code")
sys.path.insert(0, str(CODE))
import em_api  # noqa: E402

OUT = Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis/data_full")
DAILY = OUT / "daily"
DAILY.mkdir(parents=True, exist_ok=True)

SH_PREFIX = ("600", "601", "603", "605", "688", "689")
SZ_PREFIX = ("000", "001", "002", "003", "300", "301")
B_PREFIX = ("900", "200")

lock = threading.Lock()
done = 0
failed: list[str] = []


def fetch(row: tuple[str, str]) -> tuple[str, str]:
    global done
    code, secid = row
    path = DAILY / f"{code}.parquet"
    if path.exists():
        with lock:
            done += 1
        return code, "cached"
    try:
        frame = em_api.fetch_kline(secid, beg="20050101", end="20261231", fqt=2, cache=False)
        if frame.empty:
            raise RuntimeError("empty")
        frame = frame[["date", "close", "volume", "amount", "turnover"]].copy()
        frame.insert(0, "code", code)
        frame.to_parquet(path, index=False, compression="zstd")
        status = "ok"
    except Exception as exc:  # noqa: BLE001
        with lock:
            failed.append(f"{code}:{type(exc).__name__}")
        status = "fail"
    with lock:
        done += 1
        n = done
    if n % 250 == 0:
        print(f"progress {n}", flush=True)
    return code, status


def main() -> None:
    sec = em_api.fetch_security_list()
    sec["code"] = sec["code"].astype(str).str.zfill(6)
    keep = sec["code"].str.startswith(SH_PREFIX + SZ_PREFIX) & ~sec["code"].str.startswith(B_PREFIX)
    sec = sec[keep & sec["list_date"].notna()].copy()
    sec["is_delisted"] = sec["name"].str.contains(r"(?:摘牌|退$|退市)", na=False, regex=True)
    sec = sec.sort_values("code").reset_index(drop=True)
    sec.to_parquet(OUT / "securities.parquet", index=False)

    tasks = list(zip(sec["code"], sec["secid"]))
    print(f"universe={len(tasks)}", flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(fetch, tasks):
            pass
    manifest = {
        "requested": len(tasks),
        "downloaded": len(list(DAILY.glob("*.parquet"))),
        "failed": failed,
        "seconds": round(time.time() - t0, 1),
        "beg": "20050101",
        "end": "20261231",
        "fqt": 2,
    }
    (OUT / "download_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "failed"}, ensure_ascii=False, indent=2))
    print(f"failed={len(failed)}")


if __name__ == "__main__":
    main()
