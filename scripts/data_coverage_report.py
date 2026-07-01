"""Report free-data cache and canonical coverage for chronological training readiness."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import pandas as pd


def _collect_cache_rows(cache_dir: Path, source: str) -> List[Dict]:
    pattern = re.compile(r"(?P<symbol>[A-Z0-9_\-]+)_(?P<date>\d{8})\.parquet$")
    rows: List[Dict] = []
    if not cache_dir.exists():
        return rows

    for fp in sorted(cache_dir.glob("*.parquet")):
        m = pattern.search(fp.name)
        if not m:
            continue
        rows.append(
            {
                "source": source,
                "symbol": m.group("symbol"),
                "trade_date": pd.to_datetime(m.group("date"), format="%Y%m%d", errors="coerce"),
                "file": str(fp),
            }
        )
    return rows


def main() -> None:
    rows = []
    rows.extend(_collect_cache_rows(Path("data/raw/yfinance"), "yfinance"))
    rows.extend(_collect_cache_rows(Path("data/raw/onclickmedia"), "onclickmedia"))

    if not rows:
        print({"status": "no_valid_snapshot_files", "paths": ["data/raw/yfinance", "data/raw/onclickmedia"]})
        return

    df = pd.DataFrame(rows)
    source_breakdown = {}
    for source_name, g in df.groupby("source"):
        source_breakdown[source_name] = {
            "files": int(len(g)),
            "unique_trade_dates": int(g["trade_date"].nunique()),
            "date_min": str(g["trade_date"].min().date()),
            "date_max": str(g["trade_date"].max().date()),
        }

    canonical_path = Path("data/processed/canonical_options.parquet")
    canonical_summary = None
    if canonical_path.exists():
        try:
            cdf = pd.read_parquet(canonical_path, columns=["trade_date", "underlying"])
            cdf["trade_date"] = pd.to_datetime(cdf["trade_date"], errors="coerce")
            canonical_summary = {
                "rows": int(len(cdf)),
                "unique_trade_dates": int(cdf["trade_date"].dt.normalize().nunique()),
                "date_min": str(cdf["trade_date"].min().date()),
                "date_max": str(cdf["trade_date"].max().date()),
                "symbols": sorted(cdf["underlying"].dropna().astype(str).str.upper().unique().tolist()),
            }
        except Exception as exc:
            canonical_summary = {"error": str(exc)}

    summary = {
        "total_cached_files": int(len(df)),
        "unique_trade_dates_cached": int(df["trade_date"].nunique()),
        "date_min": str(df["trade_date"].min().date()),
        "date_max": str(df["trade_date"].max().date()),
        "by_symbol": df.groupby("symbol")["trade_date"].nunique().astype(int).to_dict(),
        "by_source": source_breakdown,
        "canonical": canonical_summary,
    }
    print(summary)


if __name__ == "__main__":
    main()
