"""Free real-data ingestion layer (no synthetic fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import logging

import numpy as np
import pandas as pd

from src.data.schema import validate_and_clean_canonical
from src.utils.io import ensure_dir, load_dataframe, save_dataframe


logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    canonical: pd.DataFrame
    source_rows: int
    cleaned_rows: int
    source_name: str


class FreeDataIngestor:
    """Collect free market data and normalize to canonical schema."""

    def __init__(self, config: Dict):
        self.config = config
        self.data_cfg = config["data"]
        self.paths_cfg = config["paths"]
        self.rf_cfg = config.get("risk_free_rate", {})
        self.backfill_cfg = self.data_cfg.get("historical_backfill", {})

        self.raw_dir = ensure_dir(self.paths_cfg["raw_dir"])
        self.processed_dir = ensure_dir(self.paths_cfg["processed_dir"])
        self.yf_cache_dir = ensure_dir(self.raw_dir / "yfinance_cache")
        self.onclick_raw_dir = ensure_dir(self.raw_dir / "onclickmedia")

    def ingest(self, as_of_date: Optional[str] = None, persist: bool = True) -> IngestionResult:
        """Ingest data from configured free provider and return canonical dataframe."""
        provider = str(self.data_cfg.get("provider", "yfinance_snapshot")).lower().strip()

        if provider == "yfinance_snapshot":
            raw_df = self._collect_yfinance_snapshot(as_of_date=as_of_date)
            source_name = "yfinance_snapshot"
        elif provider == "onclickmedia_historical":
            raw_df = self._collect_onclickmedia_backfill(symbols=self._configured_symbols(), required_unique_dates=0)
            source_name = "onclickmedia_historical"
        elif provider == "local_file":
            raw_df = self._collect_local_file()
            source_name = "local_file"
        else:
            raise ValueError(f"Unsupported free provider: {provider}")

        source_rows = len(raw_df)
        canonical_df = self._to_canonical(raw_df)
        canonical_df = self._attach_risk_free_rate(canonical_df)

        cleaned_df, report = validate_and_clean_canonical(canonical_df)
        cleaned_rows = len(cleaned_df)

        for warning in report.warnings:
            logger.warning("Schema clean warning: %s", warning)

        if persist:
            out_path = self.paths_cfg["canonical_options_file"]
            save_dataframe(cleaned_df, out_path)
            logger.info("Saved canonical options to %s", out_path)

        if cleaned_rows == 0:
            raise RuntimeError(
                "No valid real-data rows available after cleaning. "
                "Collect more snapshots or check provider availability."
            )

        return IngestionResult(
            canonical=cleaned_df,
            source_rows=source_rows,
            cleaned_rows=cleaned_rows,
            source_name=source_name,
        )

    def _collect_local_file(self) -> pd.DataFrame:
        """Load a user-provided local file that already contains options records."""
        local_path = self.data_cfg.get("local_file_path")
        if not local_path:
            raise ValueError("data.local_file_path must be set for provider=local_file")

        local_path = Path(local_path)
        if not local_path.exists():
            raise FileNotFoundError(f"Local options file does not exist: {local_path}")

        suffix = local_path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(local_path)
        if suffix in {".parquet", ".pq"}:
            return pd.read_parquet(local_path)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(local_path)

        raise ValueError(f"Unsupported local_file suffix: {suffix}")

    def _configured_symbols(self) -> List[str]:
        symbols = [str(s).upper().strip() for s in self.data_cfg.get("symbols", []) if str(s).strip()]
        if not symbols:
            raise ValueError("data.symbols cannot be empty for real-data ingestion")
        return symbols

    def _collect_yfinance_snapshot(self, as_of_date: Optional[str] = None) -> pd.DataFrame:
        """Collect current options-chain snapshot from Yahoo Finance."""
        os.environ["YFINANCE_CACHE_DIR"] = str(self.yf_cache_dir.resolve())
        try:
            import yfinance as yf
        except Exception as exc:
            raise RuntimeError(
                "yfinance is required for free snapshot ingestion. Install requirements first."
            ) from exc
        try:
            import yfinance.cache as yf_cache

            yf_cache.set_cache_location(str(self.yf_cache_dir.resolve()))
        except Exception:
            pass

        symbols = self._configured_symbols()

        max_expirations = int(self.data_cfg.get("max_expirations_per_symbol", 12))
        trade_dt = pd.to_datetime(as_of_date).normalize() if as_of_date else pd.Timestamp.utcnow().normalize()

        all_frames: List[pd.DataFrame] = []

        for symbol in symbols:
            symbol_frame = None
            try:
                symbol_frame = self._fetch_symbol_snapshot(
                    yf=yf,
                    symbol=symbol,
                    trade_date=trade_dt,
                    max_expirations=max_expirations,
                )
                if symbol_frame is not None and not symbol_frame.empty:
                    all_frames.append(symbol_frame)
                    self._persist_raw_symbol(symbol, trade_dt, symbol_frame)
                    logger.info("Fetched %d rows for %s", len(symbol_frame), symbol)
            except Exception as exc:
                logger.warning("Live fetch failed for %s: %s", symbol, exc)

            if (symbol_frame is None or symbol_frame.empty) and self.data_cfg.get("allow_cached_raw", True):
                cached = self._load_latest_cached_symbol(symbol)
                if cached is not None and not cached.empty:
                    all_frames.append(cached)
                    logger.info("Loaded %d cached rows for %s", len(cached), symbol)

        if not all_frames:
            raise RuntimeError(
                "No real options data could be fetched or loaded from cache. "
                "Run on a machine with internet and re-collect snapshots."
            )

        snapshot_df = pd.concat(all_frames, ignore_index=True)
        combined = snapshot_df

        if self.data_cfg.get("use_full_cached_history", True):
            history_df = self._load_all_cached_history(include_yfinance=True, include_onclick=True)
            if history_df is not None and not history_df.empty:
                combined = pd.concat([history_df, combined], ignore_index=True)

        combined = combined.drop_duplicates().reset_index(drop=True)

        if self._should_backfill_history():
            min_dates = int(self.data_cfg.get("min_unique_trade_dates_for_training", 30))
            target_dates = int(self.backfill_cfg.get("target_unique_trade_dates", min_dates))
            target_dates = max(min_dates, target_dates)

            available_dates = pd.to_datetime(combined.get("trade_date"), errors="coerce").dt.normalize().nunique()
            if available_dates < target_dates:
                logger.info(
                    "History backfill enabled: only %d unique dates found (target=%d). Pulling free historical snapshots.",
                    int(available_dates),
                    target_dates,
                )
                backfill = self._collect_onclickmedia_backfill(
                    symbols=symbols,
                    required_unique_dates=target_dates,
                    existing_unique_dates=int(available_dates),
                )
                if backfill is not None and not backfill.empty:
                    combined = pd.concat([combined, backfill], ignore_index=True).drop_duplicates().reset_index(drop=True)

        return combined

    def _fetch_symbol_snapshot(
        self,
        yf,
        symbol: str,
        trade_date: pd.Timestamp,
        max_expirations: int,
    ) -> pd.DataFrame:
        ticker = yf.Ticker(symbol)

        hist = ticker.history(period="5d")
        if hist.empty:
            raise RuntimeError(f"No underlying history for {symbol}")
        spot = float(hist["Close"].dropna().iloc[-1])

        expirations = list(ticker.options or [])
        if not expirations:
            raise RuntimeError(f"No option expirations available for {symbol}")

        expirations = expirations[:max_expirations]

        frames: List[pd.DataFrame] = []
        for expiry in expirations:
            chain = ticker.option_chain(expiry)
            calls = chain.calls.copy()
            puts = chain.puts.copy()

            if calls.empty and puts.empty:
                continue

            for side_df, side in ((calls, "CALL"), (puts, "PUT")):
                if side_df.empty:
                    continue
                side_df["trade_date"] = trade_date
                side_df["underlying"] = symbol
                side_df["expiry"] = pd.to_datetime(expiry)
                side_df["option_type"] = side
                side_df["underlying_spot"] = spot
                frames.append(side_df)

        if not frames:
            raise RuntimeError(f"No options rows retrieved for {symbol}")

        return pd.concat(frames, ignore_index=True)

    def _persist_raw_symbol(self, symbol: str, trade_dt: pd.Timestamp, df: pd.DataFrame) -> None:
        symbol_dir = ensure_dir(self.raw_dir / "yfinance")
        filename = f"{symbol}_{trade_dt.strftime('%Y%m%d')}.parquet"
        save_dataframe(df, symbol_dir / filename)

    def _load_latest_cached_symbol(self, symbol: str) -> Optional[pd.DataFrame]:
        cache_dir = self.raw_dir / "yfinance"
        if not cache_dir.exists():
            return None

        candidates = sorted(cache_dir.glob(f"{symbol}_*.parquet"))
        if not candidates:
            return None

        latest = candidates[-1]
        return load_dataframe(latest)

    def _load_all_cached_history(
        self,
        include_yfinance: bool = True,
        include_onclick: bool = True,
    ) -> Optional[pd.DataFrame]:
        dirs: List[Path] = []
        if include_yfinance:
            dirs.append(self.raw_dir / "yfinance")
        if include_onclick:
            dirs.append(self.onclick_raw_dir)

        frames: List[pd.DataFrame] = []
        for cache_dir in dirs:
            if not cache_dir.exists():
                continue
            for file in sorted(cache_dir.glob("*.parquet")):
                try:
                    frames.append(load_dataframe(file))
                except Exception as exc:
                    logger.warning("Failed to load cached file %s: %s", file, exc)

        if not frames:
            return None
        return pd.concat(frames, ignore_index=True)

    def _should_backfill_history(self) -> bool:
        cfg = self.backfill_cfg
        if cfg is None:
            return False
        return bool(cfg.get("enabled", True))

    def _collect_onclickmedia_backfill(
        self,
        symbols: List[str],
        required_unique_dates: int,
        existing_unique_dates: int = 0,
    ) -> pd.DataFrame:
        """Collect historical option-chain snapshots from free OnclickMedia endpoints."""
        if not symbols:
            return pd.DataFrame()

        min_dates = int(self.data_cfg.get("min_unique_trade_dates_for_training", 30))
        target_dates = int(self.backfill_cfg.get("target_unique_trade_dates", min_dates))
        target_dates = max(required_unique_dates, min_dates, target_dates)

        date_buffer = int(self.backfill_cfg.get("date_buffer", 5))
        max_dates_per_symbol = int(self.backfill_cfg.get("max_dates_per_symbol", 90))

        if target_dates <= existing_unique_dates:
            return pd.DataFrame()

        dates_to_fetch = min(max_dates_per_symbol, max(1, target_dates - existing_unique_dates + date_buffer))
        target_dates_list = self._onclick_target_dates(
            primary_symbol=symbols[0],
            dates_to_fetch=dates_to_fetch,
        )
        if not target_dates_list:
            logger.warning("Historical backfill enabled but no target dates were resolved from OnclickMedia.")
            return pd.DataFrame()

        logger.info(
            "OnclickMedia backfill target resolved: %d dates (from %s to %s).",
            len(target_dates_list),
            target_dates_list[0].strftime("%Y-%m-%d"),
            target_dates_list[-1].strftime("%Y-%m-%d"),
        )

        start_date = target_dates_list[0]
        end_date = target_dates_list[-1]
        sleep_sec = float(self.backfill_cfg.get("request_pause_sec", 0.05))

        frames: List[pd.DataFrame] = []
        for symbol in symbols:
            try:
                available = set(self._onclick_fetch_date_list(symbol))
            except Exception as exc:
                logger.warning("Skipping OnclickMedia backfill date list for %s: %s", symbol, exc)
                continue

            symbol_dates = [d for d in target_dates_list if d in available]
            if not symbol_dates:
                continue

            spot_map = self._onclick_fetch_stock_close_map(symbol, start_date=start_date, end_date=end_date)
            if not spot_map:
                logger.warning("No stock close map for %s in OnclickMedia backfill window.", symbol)

            for trade_date in symbol_dates:
                cached = self._onclick_load_symbol_date(symbol, trade_date)
                if cached is None or cached.empty:
                    try:
                        snapshot = self._onclick_fetch_chain_snapshot(symbol, trade_date, spot_map=spot_map)
                        if snapshot.empty:
                            continue
                        self._onclick_persist_symbol_date(symbol, trade_date, snapshot)
                        cached = snapshot
                        if sleep_sec > 0:
                            time.sleep(sleep_sec)
                    except Exception as exc:
                        logger.warning("OnclickMedia fetch failed for %s %s: %s", symbol, trade_date.date(), exc)
                        continue

                if cached is not None and not cached.empty:
                    frames.append(cached)

        if not frames:
            return pd.DataFrame()

        return pd.concat(frames, ignore_index=True).drop_duplicates().reset_index(drop=True)

    def _onclick_target_dates(self, primary_symbol: str, dates_to_fetch: int) -> List[pd.Timestamp]:
        available_dates = self._onclick_fetch_date_list(primary_symbol)
        if not available_dates:
            return []

        start_date_cfg = self.data_cfg.get("start_date")
        end_date_cfg = self.data_cfg.get("end_date")
        start_date = pd.to_datetime(start_date_cfg, errors="coerce").normalize() if start_date_cfg else None
        end_date = pd.to_datetime(end_date_cfg, errors="coerce").normalize() if end_date_cfg else None

        filtered = []
        for d in available_dates:
            if start_date is not None and d < start_date:
                continue
            if end_date is not None and d > end_date:
                continue
            filtered.append(d)

        if not filtered:
            return []

        if len(filtered) <= dates_to_fetch:
            return filtered
        return filtered[-dates_to_fetch:]

    def _onclick_fetch_date_list(self, symbol: str) -> List[pd.Timestamp]:
        payload = self._http_get_json(
            "https://web.onclickmedia.com/",
            {"ticker": symbol, "list": "date"},
        )
        if isinstance(payload, dict):
            values = payload.get(symbol) or next(iter(payload.values()), [])
        else:
            values = payload

        if not isinstance(values, list):
            return []

        dates = pd.to_datetime(pd.Series(values), errors="coerce").dropna().dt.normalize()
        if dates.empty:
            return []
        return sorted(pd.Timestamp(v) for v in dates.unique())

    def _onclick_fetch_stock_close_map(
        self,
        symbol: str,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
    ) -> Dict[pd.Timestamp, float]:
        payload = self._http_get_json(
            "https://web.onclickmedia.com/stock-data/",
            {
                "ticker": symbol,
                "from": start_date.strftime("%Y-%m-%d"),
                "to": end_date.strftime("%Y-%m-%d"),
            },
        )

        frame = pd.DataFrame(payload if isinstance(payload, list) else [])
        if frame.empty:
            return {}
        if "date" not in frame.columns or "close" not in frame.columns:
            return {}

        frame["trade_date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        frame = frame.dropna(subset=["trade_date", "close"])
        if frame.empty:
            return {}
        return {pd.Timestamp(r.trade_date): float(r.close) for r in frame.itertuples(index=False)}

    def _onclick_fetch_chain_snapshot(
        self,
        symbol: str,
        trade_date: pd.Timestamp,
        spot_map: Optional[Dict[pd.Timestamp, float]] = None,
    ) -> pd.DataFrame:
        csv_text = self._http_get_text(
            "https://web.onclickmedia.com/",
            {"ticker": symbol, "date": trade_date.strftime("%Y-%m-%d")},
        )
        frame = pd.read_csv(StringIO(csv_text))
        if frame.empty:
            return frame

        colmap = {
            "date": "trade_date",
            "symbol": "underlying",
            "expiration": "expiry",
            "type": "option_type",
            "openInterest": "open_interest",
        }
        frame = frame.rename(columns=colmap)

        if "open_interest" not in frame.columns and "openinterest" in frame.columns:
            frame = frame.rename(columns={"openinterest": "open_interest"})

        if "trade_date" not in frame.columns:
            frame["trade_date"] = trade_date
        if "expiry" not in frame.columns:
            frame["expiry"] = pd.NaT
        if "underlying" not in frame.columns:
            frame["underlying"] = symbol
        if "option_type" not in frame.columns:
            frame["option_type"] = ""

        frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce").dt.normalize()
        frame["expiry"] = pd.to_datetime(frame["expiry"], errors="coerce").dt.normalize()
        frame["underlying"] = frame["underlying"].astype(str).str.upper()
        frame["option_type"] = frame["option_type"].astype(str).str.upper()

        for col in [
            "strike",
            "bid",
            "ask",
            "volume",
            "open_interest",
            "implied_volatility",
            "delta",
            "gamma",
            "theta",
            "vega",
            "rho",
        ]:
            if col not in frame.columns:
                frame[col] = np.nan
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

        for greek_col in ["implied_volatility", "delta", "gamma", "theta", "vega", "rho"]:
            frame.loc[frame[greek_col] <= -1e6, greek_col] = np.nan

        if spot_map:
            frame["underlying_spot"] = frame["trade_date"].map(spot_map)
            frame["underlying_spot"] = (
                pd.to_numeric(frame["underlying_spot"], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
            )
            frame["underlying_spot"] = frame["underlying_spot"].ffill().bfill()
        else:
            frame["underlying_spot"] = np.nan

        keep_cols = [
            "trade_date",
            "underlying",
            "expiry",
            "strike",
            "option_type",
            "bid",
            "ask",
            "volume",
            "open_interest",
            "underlying_spot",
            "implied_volatility",
            "delta",
            "gamma",
            "vega",
            "theta",
            "rho",
        ]
        for col in keep_cols:
            if col not in frame.columns:
                frame[col] = np.nan
        return frame[keep_cols]

    def _onclick_persist_symbol_date(self, symbol: str, trade_date: pd.Timestamp, df: pd.DataFrame) -> None:
        ensure_dir(self.onclick_raw_dir)
        filename = f"{symbol}_{trade_date.strftime('%Y%m%d')}.parquet"
        save_dataframe(df, self.onclick_raw_dir / filename)

    def _onclick_load_symbol_date(self, symbol: str, trade_date: pd.Timestamp) -> Optional[pd.DataFrame]:
        filename = f"{symbol}_{trade_date.strftime('%Y%m%d')}.parquet"
        path = self.onclick_raw_dir / filename
        if not path.exists():
            return None
        try:
            return load_dataframe(path)
        except Exception as exc:
            logger.warning("Failed to read OnclickMedia cache %s: %s", path, exc)
            return None

    def _http_get_text(self, base_url: str, params: Optional[Dict[str, str]] = None) -> str:
        query = urlencode(params or {})
        url = f"{base_url}?{query}" if query else base_url
        timeout_sec = float(self.backfill_cfg.get("request_timeout_sec", 45))
        retries = int(self.backfill_cfg.get("request_retries", 2))
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json,text/csv,text/plain,*/*",
        }

        last_err: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                req = Request(url, headers=headers)
                with urlopen(req, timeout=timeout_sec) as response:
                    return response.read().decode("utf-8")
            except (HTTPError, URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt >= retries:
                    break
                time.sleep(min(2.0, 0.4 * (attempt + 1)))

        raise RuntimeError(f"HTTP request failed for {url}: {last_err}")

    def _http_get_json(self, base_url: str, params: Optional[Dict[str, str]] = None):
        text = self._http_get_text(base_url, params=params)
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Non-JSON response from {base_url} with params={params}") from exc

    def _to_canonical(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Map provider-specific fields to canonical schema columns."""
        frame = raw_df.copy()

        colmap = {
            "date": "trade_date",
            "symbol": "underlying",
            "expiration": "expiry",
            "type": "option_type",
            "openInterest": "open_interest",
            "impliedVolatility": "implied_volatility",
        }
        frame = frame.rename(columns=colmap)

        if frame.columns.duplicated().any():
            deduped: Dict[str, pd.Series] = {}
            for col in pd.Index(frame.columns).unique():
                same = frame.loc[:, frame.columns == col]
                deduped[col] = same.bfill(axis=1).iloc[:, 0] if same.shape[1] > 1 else same.iloc[:, 0]
            frame = pd.DataFrame(deduped)

        required_defaults = {
            "bid": np.nan,
            "ask": np.nan,
            "volume": 0,
            "open_interest": 0,
            "implied_volatility": np.nan,
            "underlying_spot": np.nan,
        }
        for col, default in required_defaults.items():
            if col not in frame.columns:
                frame[col] = default

        if "option_type" in frame.columns:
            frame["option_type"] = frame["option_type"].astype(str).str.upper()

        out = pd.DataFrame(
            {
                "trade_date": frame["trade_date"],
                "underlying": frame["underlying"],
                "expiry": frame["expiry"],
                "strike": frame["strike"],
                "option_type": frame["option_type"],
                "bid": frame["bid"],
                "ask": frame["ask"],
                "mid": (pd.to_numeric(frame["bid"], errors="coerce") + pd.to_numeric(frame["ask"], errors="coerce"))
                / 2.0,
                "volume": frame["volume"],
                "open_interest": frame["open_interest"],
                "underlying_spot": frame["underlying_spot"],
                "r": np.nan,
                "implied_volatility": frame["implied_volatility"],
                "delta": frame["delta"] if "delta" in frame.columns else np.nan,
                "gamma": frame["gamma"] if "gamma" in frame.columns else np.nan,
                "vega": frame["vega"] if "vega" in frame.columns else np.nan,
                "theta": frame["theta"] if "theta" in frame.columns else np.nan,
                "rho": frame["rho"] if "rho" in frame.columns else np.nan,
                "dividend_yield": frame["dividendYield"] if "dividendYield" in frame.columns else np.nan,
            }
        )

        return out

    def _attach_risk_free_rate(self, canonical_df: pd.DataFrame) -> pd.DataFrame:
        """Attach date-matched risk-free rate using free public data."""
        source = str(self.rf_cfg.get("source", "fred_dgs1_csv")).lower()
        fallback_rate = float(self.rf_cfg.get("fallback_rate", 0.03))

        if source == "fred_dgs1_csv":
            rf_series = self._fetch_fred_series(
                series_id=self.rf_cfg.get("series_id", "DGS1"),
                fallback_rate=fallback_rate,
            )
        else:
            rf_series = pd.DataFrame({"trade_date": canonical_df["trade_date"].drop_duplicates(), "r": fallback_rate})

        enriched = canonical_df.copy()
        enriched["trade_date"] = (
            pd.to_datetime(enriched["trade_date"], utc=True)
            .dt.tz_convert(None)
            .dt.normalize()
        )
        rf_series = rf_series.copy()
        rf_series["trade_date"] = (
            pd.to_datetime(rf_series["trade_date"], utc=True)
            .dt.tz_convert(None)
            .dt.normalize()
        )
        enriched["trade_date"] = enriched["trade_date"].astype("datetime64[ns]")
        rf_series["trade_date"] = rf_series["trade_date"].astype("datetime64[ns]")

        if rf_series.empty:
            enriched["r"] = enriched["r"].fillna(fallback_rate)
            return enriched

        enriched = enriched.sort_values("trade_date").reset_index(drop=True)
        rf_series = rf_series.sort_values("trade_date").dropna(subset=["trade_date"]).reset_index(drop=True)

        merged = pd.merge_asof(
            enriched,
            rf_series,
            on="trade_date",
            direction="backward",
            suffixes=("", "_rf"),
        )
        merged["r"] = merged["r_rf"].fillna(merged["r"]).fillna(fallback_rate)
        merged = merged.drop(columns=["r_rf"]) if "r_rf" in merged.columns else merged

        return merged

    def _fetch_fred_series(self, series_id: str, fallback_rate: float) -> pd.DataFrame:
        """Fetch free FRED CSV series (no paid API key needed for this endpoint)."""
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        try:
            series = pd.read_csv(url)
            date_col = None
            if "DATE" in series.columns:
                date_col = "DATE"
            elif "observation_date" in series.columns:
                date_col = "observation_date"

            if date_col is None or series_id not in series.columns:
                raise RuntimeError("Unexpected FRED CSV format.")

            series = series.rename(columns={date_col: "trade_date", series_id: "r"})
            series["trade_date"] = pd.to_datetime(series["trade_date"], errors="coerce").dt.normalize()
            series["r"] = pd.to_numeric(series["r"], errors="coerce") / 100.0
            series["r"] = series["r"].replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(fallback_rate)
            return series[["trade_date", "r"]].dropna(subset=["trade_date"]).reset_index(drop=True)
        except Exception as exc:
            logger.warning("FRED fetch failed (%s). Using fallback constant rate %.4f", exc, fallback_rate)
            return pd.DataFrame(columns=["trade_date", "r"])
