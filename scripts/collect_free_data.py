"""Collect free real options snapshot(s) into canonical schema."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.free_data_ingestion import FreeDataIngestor
from src.utils.config import load_all_configs
from src.utils.seeds import set_global_seed


def main() -> None:
    cfg = load_all_configs("configs")
    set_global_seed(int(cfg["project"]["seed"]))

    ingestor = FreeDataIngestor(cfg)
    result = ingestor.ingest(persist=True)
    cdf = result.canonical
    unique_dates = int(cdf["trade_date"].dt.normalize().nunique())

    print(
        {
            "source": result.source_name,
            "source_rows": result.source_rows,
            "cleaned_rows": result.cleaned_rows,
            "unique_trade_dates": unique_dates,
            "date_min": str(cdf["trade_date"].min().date()),
            "date_max": str(cdf["trade_date"].max().date()),
            "canonical_file": cfg["paths"]["canonical_options_file"],
        }
    )


if __name__ == "__main__":
    main()
