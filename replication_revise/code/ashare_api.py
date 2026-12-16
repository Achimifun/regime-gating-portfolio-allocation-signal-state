"""A analysis。

analysis，analysis「analysis」analysis：

- ``EastmoneyAdapter``：analysis ``push2his`` analysis，analysis，analysis High；
  analysis（analysis）。
- ``TencentAdapter``：analysis ``web.ifzq.gtimg.cn`` analysis K analysis，analysis；
  analysis 640 analysis K analysis，analysis。

analysis ``date, open, close, high, low, volume, amount``，analysis
**analysis/analysis**analysis（analysis ``ADJUST`` analysis）。
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import net  # noqa: E402

EM_KLINE = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
TX_KLINE = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"

OUT_COLUMNS = ["date", "open", "close", "high", "low", "volume", "amount"]
ADJ_COLUMNS = ["date", "adj_open", "adj_close", "adj_high", "adj_low", "adj_volume"]


class NoDataError(RuntimeError):
    pass


def to_tencent_symbol(code: str) -> str:
    if code.startswith(("600", "601", "603", "605", "688", "689", "900")):
        return f"sh{code}"
    return f"sz{code}"


def to_eastmoney_secid(code: str) -> str:
    market = "1" if code.startswith(("600", "601", "603", "605", "688", "689", "900")) else "0"
    return f"{market}.{code}"


def _parse_tencent_rows(rows: list, out_cols: list[str]) -> pd.DataFrame:
    """analysis K analysis；analysis（analysis ``2024-06``）。"""
    records = [row[:6] for row in rows if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(row[0]))]
    if not records:
        raise NoDataError("no valid tencent rows")
    frame = pd.DataFrame(records, columns=out_cols)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for col in out_cols[1:]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.dropna(subset=["date"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
class EastmoneyAdapter:
    name = "eastmoney"
    supports_full_history = True

    @staticmethod
    def available() -> bool:
        try:
            net.get_json(
                EM_KLINE,
                {
                    "secid": "1.600519",
                    "fields1": "f1,f2",
                    "fields2": "f51,f53",
                    "klt": 101,
                    "fqt": 2,
                    "beg": "20240101",
                    "end": "20240201",
                },
                timeout=15,
                retries=1,
            )
            return True
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def fetch(code: str, start: str = "1990-12-19", end: str = "2099-12-31") -> pd.DataFrame:
        payload = net.get_json(
            EM_KLINE,
            {
                "secid": to_eastmoney_secid(code),
                "fields1": "f1,f2,f3,f4,f5,f6",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
                "klt": 101,
                "fqt": 2,
                "beg": start.replace("-", ""),
                "end": end.replace("-", ""),
            },
            timeout=30,
        )
        data = payload.get("data")
        if not data or not data.get("klines"):
            raise NoDataError(f"{code}: empty eastmoney payload")
        cols = ["date", "open", "close", "high", "low", "volume", "amount",
                "amplitude", "pct_chg", "change", "turnover"]
        frame = pd.DataFrame([line.split(",") for line in data["klines"]], columns=cols)
        frame["date"] = pd.to_datetime(frame["date"])
        for col in OUT_COLUMNS[1:] + ["turnover"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        return frame[["date", *OUT_COLUMNS[1:], "turnover"]]


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
_TX_MONTH = re.compile(r"^\d{4}-\d{2}$")


class TencentAdapter:
    """analysis。

    analysis 640 analysis K analysis，analysis。analysis：

    - ``fetch_raw``：analysis，analysis、analysis
      analysis（analysis，analysis）；
    - ``fetch_adj``：analysis（``hfq``），analysis。
      analysis，analysis。
    """

    name = "tencent"
    supports_full_history = False
    CHUNK = 640
    MAX_CHUNKS = 40
    RAW_URL = "https://web.ifzq.gtimg.cn/appstock/app/kline/kline"
    ADJ_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"

    @staticmethod
    def available() -> bool:
        try:
            net.get_json(
                TencentAdapter.RAW_URL,
                {"param": "sh600519,day,2024-01-01,2024-02-01,320"},
                timeout=15,
                retries=1,
            )
            return True
        except Exception:  # noqa: BLE001
            return False

    @classmethod
    def _one(cls, symbol: str, beg: str, end: str, *, adjusted: bool) -> pd.DataFrame:
        """analysis。analysis，analysis。"""
        if adjusted:
            payload = net.get_json(
                cls.ADJ_URL, {"param": f"{symbol},day,{beg},{end},{cls.CHUNK},hfq"}, timeout=30
            )
        else:
            payload = net.get_json(
                cls.RAW_URL, {"param": f"{symbol},day,{beg},{end},{cls.CHUNK}"}, timeout=30
            )
        data = payload.get("data")
        if not isinstance(data, dict) or not data:
            return pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume"])
        inner = data.get(symbol) or next(iter(data.values()))
        if not isinstance(inner, dict):
            return pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume"])
        key = next((k for k in inner if "day" in k), None)
        if key is None or not inner[key]:
            return pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume"])
        cols = ["date", "open", "close", "high", "low", "volume"]
        try:
            return _parse_tencent_rows(inner[key], cols)
        except NoDataError:
            return pd.DataFrame(columns=cols)

    @classmethod
    def _fetch(cls, code: str, start: str, end: str, *, adjusted: bool) -> pd.DataFrame:
        symbol = to_tencent_symbol(code)
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end) if end < "2090-01-01" else pd.Timestamp.today().normalize()
        empty = pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume"])
        chunks: list[pd.DataFrame] = []
        cursor_end = end_ts
        seen: set[pd.Timestamp] = set()
        for _ in range(cls.MAX_CHUNKS):
            frame = cls._one(
                symbol, start_ts.strftime("%Y-%m-%d"), cursor_end.strftime("%Y-%m-%d"), adjusted=adjusted
            )
            frame = frame[(frame["date"] >= start_ts) & (frame["date"] <= end_ts)]
            if frame.empty:
                break
            chunks.append(frame)
            first_date = frame["date"].min()
            if first_date <= start_ts or first_date in seen:
                break
            seen.add(first_date)
            cursor_end = first_date - pd.Timedelta(days=1)
            if len(frame) < cls.CHUNK // 4:
                break
        if not chunks:
            raise NoDataError(f"{code}: no tencent data")
        out = pd.concat(chunks, ignore_index=True)
        return out.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    @classmethod
    def fetch_raw(cls, code: str, start: str = "2005-01-01", end: str = "2099-12-31") -> pd.DataFrame:
        frame = cls._fetch(code, start, end, adjusted=False)
        frame["amount"] = frame["close"] * frame["volume"]
        return frame[OUT_COLUMNS]

    @classmethod
    def fetch_adj(cls, code: str, start: str = "2005-01-01", end: str = "2099-12-31") -> pd.DataFrame:
        frame = cls._fetch(code, start, end, adjusted=True)
        frame = frame.rename(
            columns={
                "open": "adj_open",
                "close": "adj_close",
                "high": "adj_high",
                "low": "adj_low",
                "volume": "adj_volume",
            }
        )
        return frame[ADJ_COLUMNS]


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
_ADAPTERS = [EastmoneyAdapter, TencentAdapter]
_CACHE: dict[str, object] = {}


def pick_adapter(prefer: str | None = None) -> object:
    """analysis，analysis。"""
    key = prefer or "auto"
    if key in _CACHE:
        return _CACHE[key]
    order = _ADAPTERS
    if prefer:
        order = [a for a in _ADAPTERS if a.name == prefer] + [a for a in _ADAPTERS if a.name != prefer]
    for adapter in order:
        if adapter.available():
            _CACHE[key] = adapter
            return adapter
    raise RuntimeError("no A-share data adapter is reachable")


def fetch_prices(code: str, *, start: str = "2005-01-01", end: str = "2099-12-31", prefer: str | None = None) -> pd.DataFrame:
    """analysis：analysis ``date, open, close, high, low, volume, amount, adj_close``。

    analysis（analysis）analysis（analysis）。
    analysis；analysis。
    """
    adapter = pick_adapter(prefer)
    if adapter.name == "eastmoney":
        frame = adapter.fetch(code, start=start, end=end)
        frame = frame.rename(columns={"close": "raw_close"})
        return frame
    raw = adapter.fetch_raw(code, start=start, end=end)
    adj = adapter.fetch_adj(code, start=start, end=end)[["date", "adj_close"]]
    merged = raw.merge(adj, on="date", how="left")
    merged["adj_close"] = merged["adj_close"].ffill()
    return merged


if __name__ == "__main__":
    import time

    for adapter in _ADAPTERS:
        t0 = time.time()
        print(f"{adapter.name:11s} available={adapter.available()} ({time.time()-t0:.1f}s)")
    chosen = pick_adapter()
    print("chosen:", chosen.name)
    t0 = time.time()
    frame = fetch_prices("600519", start="2005-01-01")
    print(f"600519 rows={len(frame)} {frame['date'].min().date()}..{frame['date'].max().date()} ({time.time()-t0:.1f}s)")
    print(frame.head(3).to_string())
    print(frame.tail(3).to_string())
    r = frame["adj_close"].pct_change()
    print(f"adj daily ret: max={r.max():.4f} min={r.min():.4f}  |r|>0.105: {int((r.abs()>0.105).sum())}")
