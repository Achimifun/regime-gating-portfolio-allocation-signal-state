"""Download full SH/SZ A-share history from Tencent (hfq, paginated).

Output: analysis/data_full_tencent/daily/<code>.parquet with
code, date, close, volume.  Amount is approximated later as close*volume.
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
import ashare_api as aa  # noqa: E402
import em_api  # noqa: E402

OUT = Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis/data_full_tencent")
DAILY = OUT / "daily"
DAILY.mkdir(parents=True, exist_ok=True)

SH_PREFIX = ("600", "601", "603", "605", "688", "689")
SZ_PREFIX = ("000", "001", "002", "003", "300", "301")
B_PREFIX = ("900", "200")

lock = threading.Lock()
done = 0
failed: list[str] = []


def fetch(code: str) -> tuple[str, str]:
    global done
    path = DAILY / f"{code}.parquet"
    if path.exists():
        with lock:
            done += 1
        return code, "cached"
    try:
        frame = aa.TencentAdapter._fetch(code, "2005-01-01", "2026-12-14", adjusted=True)
        if frame.empty:
            raise RuntimeError("empty")
        frame = frame[["date", "close", "volume"]].copy()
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
    if n % 200 == 0:
        print(f"progress {n} failed={len(failed)}", flush=True)
    return code, status


def main() -> None:
    sec = em_api.fetch_security_list()
    sec["code"] = sec["code"].astype(str).str.zfill(6)
    keep = sec["code"].str.startswith(SH_PREFIX + SZ_PREFIX) & ~sec["code"].str.startswith(B_PREFIX)
    sec = sec[keep & sec["list_date"].notna()].copy()
    sec["is_delisted"] = sec["name"].str.contains(r"(?:摘牌|退$|退市)", na=False, regex=True)
    sec = sec.sort_values("code").reset_index(drop=True)
    sec.to_parquet(OUT / "securities.parquet", index=False)

    tasks = sec["code"].tolist()
    print(f"universe={len(tasks)}", flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=16) as pool:
        for _ in pool.map(fetch, tasks):
            pass
    manifest = {
        "requested": len(tasks),
        "downloaded": len(list(DAILY.glob("*.parquet"))),
        "failed": failed,
        "seconds": round(time.time() - t0, 1),
        "source": "Tencent fqkline hfq, paginated 640 bars",
        "beg": "2005-01-01",
        "end": "2026-12-14",
    }
    (OUT / "download_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "failed"}, ensure_ascii=False, indent=2))
    print(f"failed={len(failed)}")


if __name__ == "__main__":
    main()
