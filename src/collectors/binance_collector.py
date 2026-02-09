"""
Binance collector for hourly crypto prices (fallback when CoinGecko hourly is unavailable).

Uses public endpoint:
  GET https://api.binance.com/api/v3/klines

Stores close price as 'price' and kline volume as 'volume'.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)


class BinanceCollector:
    base_url = "https://api.binance.com"

    def __init__(self, rate_limit_delay: float = 0.25, max_retries: int = 3):
        self.rate_limit_delay = rate_limit_delay
        self.max_retries = max_retries

    def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: int = 1000,
    ) -> List[List[Any]]:
        """
        Fetch klines from Binance.

        Returns raw array items:
        [
          openTime, open, high, low, close, volume,
          closeTime, quoteAssetVolume, trades,
          takerBuyBaseVol, takerBuyQuoteVol, ignore
        ]
        """
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end is None:
            end = datetime.now(tz=timezone.utc)
        elif end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)

        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)

        url = f"{self.base_url}/api/v3/klines"
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": limit,
        }

        for attempt in range(self.max_retries):
            try:
                r = requests.get(url, params=params, timeout=30)
                if r.status_code == 429:
                    wait = (attempt + 1) * 2.0
                    logger.warning(f"Binance rate limited (429). Waiting {wait:.1f}s...")
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                return r.json()
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise
                logger.warning(f"Binance request failed ({e}), retrying...")
                time.sleep((attempt + 1) * 1.0)

        return []

    def collect_hourly_price_series(
        self,
        coin_id: str,
        coin_name: str,
        symbol: str,
        start: datetime,
        end: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """
        Collect hourly close prices for a symbol in chunks (Binance max 1000).
        """
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end is None:
            end = datetime.now(tz=timezone.utc)
        elif end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)

        out: List[Dict[str, Any]] = []
        cursor = start

        # Binance limit is 1000 klines per call.
        # For 1h interval, 1000 hours ~ 41.6 days.
        while cursor < end:
            raw = self.fetch_klines(symbol=symbol, interval="1h", start=cursor, end=end, limit=1000)
            if not raw:
                break

            for k in raw:
                open_time_ms = int(k[0])
                close_price = float(k[4])
                vol = float(k[5]) if k[5] is not None else None
                ts = datetime.fromtimestamp(open_time_ms / 1000, tz=timezone.utc)
                out.append(
                    {
                        "coin_id": coin_id,
                        "coin_name": coin_name,
                        "timestamp": ts.isoformat(),
                        "price": close_price,
                        "volume": vol,
                        "market_cap": None,
                        "price_change_1h": None,
                        "price_change_24h": None,
                    }
                )

            # Advance cursor to 1 ms past last open time to avoid duplicates
            last_open_ms = int(raw[-1][0])
            cursor = datetime.fromtimestamp((last_open_ms + 1) / 1000, tz=timezone.utc)

            time.sleep(self.rate_limit_delay)

        # De-duplicate by timestamp (Binance can return overlapping chunks)
        if out:
            seen = set()
            dedup = []
            for row in sorted(out, key=lambda r: r["timestamp"]):
                key = (row["coin_id"], row["timestamp"])
                if key in seen:
                    continue
                seen.add(key)
                dedup.append(row)
            out = dedup

        logger.info(f"Binance hourly {coin_id}: {len(out)} points")
        return out


