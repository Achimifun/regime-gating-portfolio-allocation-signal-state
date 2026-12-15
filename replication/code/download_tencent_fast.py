"""Fast, dependency-light Tencent hfq downloader with checkpointing."""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import threading
import time
from pathlib import Path

import pandas as pd
import requests

OUT = Path("/Users/yilewang/workspace/10-projects/29-resubmit/analysis/data_full_tencent")
DAILY = OUT / "daily"
DAILY.mkdir(parents=True, exist_ok=True)
URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/fqkline/get"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"}
_local = threading.local()
lock = threading.Lock()
done = 0
failed: list[str] = []


def session() -> requests.Session:
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update(HEADERS)
        s.trust_env = False
        _local.s = s
    return s


def symbol(code: str) -> str:
    return ("sh" if code.startswith(("6", "9")) else "sz") + code


def one_page(sym: str, beg: str, end: str) -> pd.DataFrame:
    for attempt in range(3):
        try:
            r = session().get(URL, params={"param": f"{sym},day,{beg},{end},640,hfq"}, timeout=12)
            if r.status_code != 200:
                raise RuntimeError(f"http {r.status_code}")
            payload = r.json()
            data = payload.get("data")
            if not isinstance(data, dict) or not data:
                return pd.DataFrame()
            inner = data.get(sym) or next(iter(data.values()))
            key = next((k for k in inner if "day" in k), None)
            if key is None or not inner[key]:
                return pd.DataFrame()
            rows = [row[:6] for row in inner[key] if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(row[0]))]
            if not rows:
                return pd.DataFrame()
            df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
            df["date"] = pd.to_datetime(df["date"])
            for c in ["open", "close", "high", "low", "volume"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            return df
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    return pd.DataFrame()


def fetch(code: str) -> tuple[str, str]:
    global done
    path = DAILY / f"{code}.parquet"
    if path.exists():
        with lock:
            done += 1
        return code, "cached"
    sym = symbol(code)
    start = pd.Timestamp("2005-01-01")
    end = pd.Timestamp("2026-12-14")
    cursor = end
    chunks, seen = [], set()
    try:
        for _ in range(40):
            df = one_page(sym, start.strftime("%Y-%m-%d"), cursor.strftime("%Y-%m-%d"))
            if df.empty:
                break
            df = df[(df.date >= start) & (df.date <= end)]
            if df.empty:
                break
            chunks.append(df)
            first = df.date.min()
            if first <= start or first in seen:
                break
            seen.add(first)
            cursor = first - pd.Timedelta(days=1)
        if not chunks:
            raise RuntimeError("empty")
        out = pd.concat(chunks).drop_duplicates("date").sort_values("date")
        out = out[["date", "close", "volume"]].copy()
        out.insert(0, "code", code)
        out.to_parquet(path, index=False, compression="zstd")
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
    sec = pd.read_parquet(OUT / "securities.parquet")
    codes = sec["code"].astype(str).str.zfill(6).tolist()
    print(f"universe={len(codes)}", flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, codes))
    manifest = {"requested": len(codes), "downloaded": len(list(DAILY.glob("*.parquet"))),
                "failed": failed, "seconds": round(time.time() - t0, 1)}
    (OUT / "download_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "failed"}, ensure_ascii=False))
    print("failed", len(failed))


if __name__ == "__main__":
    main()
