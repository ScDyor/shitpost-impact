"""
Module for collecting cryptocurrency data via CoinGecko API.
Optimized for free tier (10,000 requests/month).
"""

import requests
import os
import time
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any, Optional
import logging
from tqdm import tqdm
import json

logger = logging.getLogger(__name__)


class CryptoCollector:
    """Class for collecting cryptocurrency data (optimized for 10k requests/month)"""
    
    def __init__(self, top_count: int = 50):
        """
        Collector initialization
        
        Args:
            top_count: Number of top cryptocurrencies to track
        """
        self.api_key = os.getenv('COINGECKO_API_KEY', '')
        self.base_url = "https://api.coingecko.com/api/v3"
        self.headers = {}
        
        if self.api_key:
            self.headers = {'x-cg-demo-api-key': self.api_key}
            logger.info("CoinGecko API key found")
        else:
            logger.warning(
                "COINGECKO_API_KEY not specified. "
                "Get free key: https://www.coingecko.com/en/api/pricing"
            )
        
        self.top_count = top_count
        # Delay between requests: stricter without key
        self.rate_limit_delay = 7.0 if not self.api_key else 2.0
        self.max_retries = 2
        self.cache_dir = "data/cache"
        self._auth_failed = False  # Flag: if 401, don't try again
        
        os.makedirs(self.cache_dir, exist_ok=True)
        logger.info(f"CryptoCollector initialized for top-{top_count} coins")
    
    def get_top_coins(self) -> List[Dict[str, Any]]:
        """
        Get list of top cryptocurrencies by market capitalization.
        This endpoint usually works without a key.
        """
        logger.info(f"Getting top-{self.top_count} cryptocurrencies...")
        
        # First check cache (update once per day)
        cache_file = os.path.join(self.cache_dir, "top_coins.json")
        if os.path.exists(cache_file):
            cache_age = time.time() - os.path.getmtime(cache_file)
            if cache_age < 86400:
                logger.info("Using cache for coin list")
                with open(cache_file, 'r') as f:
                    return json.load(f)
        
        try:
            response = self._request(
                f"{self.base_url}/coins/markets",
                params={
                    'vs_currency': 'usd',
                    'order': 'market_cap_desc',
                    'per_page': self.top_count,
                    'page': 1,
                    'sparkline': 'false',
                    'price_change_percentage': '1h,24h,7d'
                }
            )
            if response is None or response.status_code != 200:
                logger.error("Failed to get coin list")
                return []
            
            coins = response.json()
            logger.info(f"Retrieved {len(coins)} coins")
            
            # Cache
            with open(cache_file, 'w') as f:
                json.dump(coins, f)
            
            return coins
            
        except Exception as e:
            logger.error(f"Error getting coin list: {e}")
            return []
    
    def collect_data(self, start_date: datetime, hourly: bool = False) -> List[Dict[str, Any]]:
        """
        Collect cryptocurrency data from specified date.
        
        Args:
            start_date: Start date
            hourly: If True, collects hourly data (only for periods ≤90 days)
        
        Request saving strategy (10k/month):
        - 1 request for top-50 coins list
        - 1 market_chart request per coin
        - Total: ~51 requests per full collection
        - Caching for 24 hours (daily) or 1 hour (hourly)
        - On 401 error — immediate stop of entire collection
        """
        logger.info(f"Starting cryptocurrency data collection from {start_date.strftime('%Y-%m-%d')} "
                    f"({'hourly' if hourly else 'daily'})")
        
        # Get top coins list (1 request)
        coins = self.get_top_coins()
        if not coins:
            logger.error("Failed to get coin list")
            return []
        
        all_data = []
        success_count = 0
        fail_count = 0
        
        for coin in tqdm(coins, desc="Collecting cryptocurrency data"):
            # Immediate stop if API returned 401
            if self._auth_failed:
                logger.error(
                    f"Stopping: CoinGecko requires API key. "
                    f"Successfully collected data for {success_count} coins before error."
                )
                break
            
            coin_id = coin['id']
            coin_name = coin['name']
            
            # Get historical data (1 request per coin)
            historical_data = self._get_historical_data(coin_id, coin_name, start_date, hourly)
            
            if historical_data:
                all_data.extend(historical_data)
                success_count += 1
            else:
                fail_count += 1
            
            # Rate limiting (only if data not from cache)
            if not self._was_cached:
                time.sleep(self.rate_limit_delay)
        
        logger.info(f"Cryptocurrency collection completed: {success_count} successful, {fail_count} failed, "
                     f"total {len(all_data)} records")
        
        return all_data
    
    def _get_historical_data(self, coin_id: str, coin_name: str,
                              start_date: datetime, hourly: bool = False) -> List[Dict[str, Any]]:
        """
        Get historical data for a coin.
        
        Args:
            coin_id: Coin ID
            coin_name: Coin name
            start_date: Start date
            hourly: If True, collects hourly data (max 90 days)
        """
        self._was_cached = False
        
        # Check cache (1 hour for hourly, 24 hours for daily)
        cache_ttl = 3600 if hourly else 86400
        cache_suffix = 'hourly' if hourly else 'daily'
        cache_file = os.path.join(self.cache_dir, f"{coin_id}_{cache_suffix}.json")
        
        if os.path.exists(cache_file):
            cache_age = time.time() - os.path.getmtime(cache_file)
            if cache_age < cache_ttl:
                self._was_cached = True
                logger.debug(f"Cache for {coin_id} ({cache_suffix})")
                with open(cache_file, 'r') as f:
                    return json.load(f)
        
        try:
            # Normalize start_date to UTC-aware for consistent comparisons
            if start_date.tzinfo is None:
                start_date = start_date.replace(tzinfo=timezone.utc)

            days_ago = (datetime.now(tz=timezone.utc) - start_date).days + 1
            
            # Hourly data: max 90 days
            if hourly:
                if days_ago > 90:
                    logger.warning(f"{coin_id}: hourly available only for 90 days, limiting.")
                    days_ago = 90
                interval = 'hourly'
            else:
                # Daily: max 365 for Demo API
                if days_ago > 365:
                    logger.warning(f"{coin_id}: period {days_ago} days > 365 (Demo API limit).")
                    days_ago = 365
                interval = 'daily'
            
            response = self._request(
                f"{self.base_url}/coins/{coin_id}/market_chart",
                params={
                    'vs_currency': 'usd',
                    'days': days_ago,
                    'interval': interval
                },
                timeout=60
            )
            
            if response is None:
                return []
            
            if response.status_code == 401:
                error_body = response.text[:300]
                if 'exceeds the allowed time range' in error_body:
                    logger.error(f"401: Day limit exceeded for {coin_id}. {error_body}")
                else:
                    self._auth_failed = True
                    logger.error(f"401 Unauthorized: {error_body}")
                return []
            
            if response.status_code == 429:
                logger.warning(f"Rate limited for {coin_id}, skipping")
                return []
            
            if response.status_code != 200:
                logger.warning(f"HTTP {response.status_code} for {coin_id}")
                return []
            
            data = response.json()
            
            # Format data
            formatted_data = []
            prices = data.get('prices', [])
            volumes = data.get('total_volumes', [])
            market_caps = data.get('market_caps', [])
            
            for i, price_point in enumerate(prices):
                timestamp_ms, price = price_point
                # CoinGecko returns unix ms (UTC). Use UTC-aware timestamps.
                timestamp = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
                
                if timestamp < start_date:
                    continue
                
                volume = volumes[i][1] if i < len(volumes) else None
                market_cap = market_caps[i][1] if i < len(market_caps) else None
                
                formatted_data.append({
                    'coin_id': coin_id,
                    'coin_name': coin_name,
                    'timestamp': timestamp.isoformat(),
                    'price': price,
                    'volume': volume,
                    'market_cap': market_cap,
                    'price_change_1h': None,
                    'price_change_24h': None
                })
            
            # Save to cache
            if formatted_data:
                with open(cache_file, 'w') as f:
                    json.dump(formatted_data, f)
                logger.info(f"  {coin_name}: {len(formatted_data)} points ({interval})")
            
            return formatted_data
            
        except Exception as e:
            logger.error(f"Error for {coin_id}: {e}")
            return []
    
    def _request(self, url: str, params: dict = None, timeout: int = 30):
        """
        HTTP request with retry for 429 (rate limit).
        On 401 — returns response as is (for quick stop).
        """
        for attempt in range(self.max_retries):
            try:
                response = requests.get(
                    url, params=params, headers=self.headers, timeout=timeout
                )
                
                if response.status_code == 429:
                    wait_time = (attempt + 1) * 20
                    logger.warning(f"Rate limited (429). Waiting {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                
                # For all other codes (including 401) — return as is
                return response
                
            except requests.exceptions.Timeout:
                logger.warning(f"Timeout (attempt {attempt + 1}/{self.max_retries})")
                time.sleep(5)
            except requests.RequestException as e:
                logger.warning(f"Request error: {e}")
                time.sleep(5)
        
        return None
    
    def calculate_price_changes(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Calculate price changes"""
        by_coin = {}
        for entry in data:
            coin_id = entry['coin_id']
            if coin_id not in by_coin:
                by_coin[coin_id] = []
            by_coin[coin_id].append(entry)
        
        for coin_id, entries in by_coin.items():
            entries.sort(key=lambda x: x['timestamp'])
            for i, entry in enumerate(entries):
                if i >= 1:
                    prev_price = entries[i-1]['price']
                    if prev_price:
                        entry['price_change_1h'] = ((entry['price'] - prev_price) / prev_price) * 100
                if i >= 24:
                    price_24h_ago = entries[i-24]['price']
                    if price_24h_ago:
                        entry['price_change_24h'] = ((entry['price'] - price_24h_ago) / price_24h_ago) * 100
        
        return data
