"""
Module for collecting stock indices data via yfinance
"""

import yfinance as yf
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import logging
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)


class StockCollector:
    """Class for collecting stock indices data"""
    
    def __init__(self, indices: Optional[List[str]] = None):
        """
        Collector initialization
        
        Args:
            indices: List of index symbols to track
        """
        self.indices = indices or ['^GSPC', '^IXIC', '^DJI']
        
        # Index names
        self.index_names = {
            '^GSPC': 'S&P 500',
            '^IXIC': 'NASDAQ Composite',
            '^DJI': 'Dow Jones Industrial Average'
        }
        
        logger.info(f"StockCollector initialized for indices: {', '.join(self.indices)}")
    
    def collect_data(self, start_date: datetime, 
                     end_date: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """
        Collect stock indices data
        
        Args:
            start_date: Start date for collection
            end_date: End date (default - now)
            
        Returns:
            List of index data
        """
        if end_date is None:
            end_date = datetime.now()
        
        logger.info(
            f"Starting stock indices data collection "
            f"from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}"
        )
        
        all_data = []
        
        for index_symbol in tqdm(self.indices, desc="Collecting index data"):
            index_name = self.index_names.get(index_symbol, index_symbol)
            logger.info(f"Getting data for {index_name} ({index_symbol})...")
            
            try:
                # Get data via yfinance
                ticker = yf.Ticker(index_symbol)
                
                # Hourly data (yfinance limits to 730 days for 1h interval)
                days_diff = (end_date - start_date).days
                
                if days_diff <= 730:
                    # Hourly data
                    hist = ticker.history(
                        start=start_date,
                        end=end_date,
                        interval='1h'
                    )
                    interval = '1h'
                else:
                    # Daily data if period is too large
                    logger.warning(
                        f"Period greater than 730 days, using daily data for {index_symbol}"
                    )
                    hist = ticker.history(
                        start=start_date,
                        end=end_date,
                        interval='1d'
                    )
                    interval = '1d'
                
                if hist.empty:
                    logger.warning(f"No data for {index_symbol}")
                    continue
                
                # Format data
                for timestamp, row in hist.iterrows():
                    all_data.append({
                        'symbol': index_symbol,
                        'name': index_name,
                        'timestamp': timestamp.isoformat(),
                        'open': float(row['Open']) if pd.notna(row['Open']) else None,
                        'high': float(row['High']) if pd.notna(row['High']) else None,
                        'low': float(row['Low']) if pd.notna(row['Low']) else None,
                        'close': float(row['Close']) if pd.notna(row['Close']) else None,
                        'volume': float(row['Volume']) if pd.notna(row['Volume']) else None,
                        'interval': interval
                    })
                
                logger.info(f"Retrieved {len(hist)} records for {index_symbol}")
                
            except Exception as e:
                logger.error(f"Error getting data for {index_symbol}: {e}")
                continue
        
        logger.info(f"Total collected {len(all_data)} stock indices data records")
        
        return all_data
    
    def get_current_prices(self) -> List[Dict[str, Any]]:
        """
        Get current index prices
        
        Returns:
            List with current prices
        """
        logger.info("Getting current index prices...")
        
        current_data = []
        
        for index_symbol in self.indices:
            try:
                ticker = yf.Ticker(index_symbol)
                info = ticker.info
                
                # Last price
                current_price = info.get('regularMarketPrice') or info.get('currentPrice')
                previous_close = info.get('previousClose')
                
                if current_price:
                    change_pct = None
                    if previous_close:
                        change_pct = ((current_price - previous_close) / previous_close) * 100
                    
                    current_data.append({
                        'symbol': index_symbol,
                        'name': self.index_names.get(index_symbol, index_symbol),
                        'timestamp': datetime.now().isoformat(),
                        'price': current_price,
                        'previous_close': previous_close,
                        'change_percent': change_pct,
                        'volume': info.get('volume')
                    })
                    
                    logger.info(f"{index_symbol}: ${current_price:.2f}")
                
            except Exception as e:
                logger.error(f"Error getting current price for {index_symbol}: {e}")
                continue
        
        return current_data
    
    def calculate_returns(self, data: List[Dict[str, Any]], 
                         window_hours: int = 24) -> List[Dict[str, Any]]:
        """
        Calculate returns for given window
        
        Args:
            data: Index data
            window_hours: Window size in hours
            
        Returns:
            Data with calculated returns
        """
        # Group by indices
        by_index = {}
        for entry in data:
            symbol = entry['symbol']
            if symbol not in by_index:
                by_index[symbol] = []
            by_index[symbol].append(entry)
        
        # Sort and calculate returns
        for symbol, entries in by_index.items():
            entries.sort(key=lambda x: x['timestamp'])
            
            for i, entry in enumerate(entries):
                if i >= window_hours:
                    current_close = entry['close']
                    past_close = entries[i - window_hours]['close']
                    
                    if current_close and past_close:
                        entry[f'return_{window_hours}h'] = ((current_close - past_close) / past_close) * 100
        
        return data
    
    def get_market_status(self) -> Dict[str, Any]:
        """
        Get market status (open/closed)
        
        Returns:
            Market status information
        """
        try:
            # Use S&P 500 as indicator
            ticker = yf.Ticker('^GSPC')
            info = ticker.info
            
            return {
                'is_open': info.get('marketState') == 'REGULAR',
                'market_state': info.get('marketState'),
                'exchange': info.get('exchange'),
                'timezone': info.get('timeZoneFullName')
            }
        except Exception as e:
            logger.error(f"Error getting market status: {e}")
            return {
                'is_open': None,
                'market_state': 'UNKNOWN',
                'error': str(e)
            }

