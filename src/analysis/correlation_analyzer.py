"""
Correlation analysis module: Trump's posts vs financial markets.
Optimized with vectorized pandas operations (merge_asof) instead of row-by-row iteration.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from scipy.stats import pearsonr
import logging

logger = logging.getLogger(__name__)


class CorrelationAnalyzer:
    """Correlation analyzer between Trump's posts and financial markets"""
    
    def __init__(self, database, time_windows: Optional[List[float]] = None):
        self.db = database
        self.time_windows = time_windows or [0.5, 1, 3, 6, 12, 24]
        logger.info(f"CorrelationAnalyzer initialized with windows: {self.time_windows}h")
    
    def analyze_all(self) -> List[Dict[str, Any]]:
        """Run all correlation analyses"""
        logger.info("Starting full correlation analysis...")
        
        all_correlations = []
        
        # 1. Time-based correlations (sentiment vs price changes)
        logger.info("Analyzing time correlations...")
        time_corr = self.analyze_time_correlations()
        all_correlations.extend(time_corr)
        logger.info(f"  Found {len(time_corr)} time correlations")
        
        # 2. Event study (abnormal returns around important posts)
        logger.info("Event study analysis...")
        event_corr = self.analyze_event_study()
        all_correlations.extend(event_corr)
        logger.info(f"  Found {len(event_corr)} event study results")
        
        # 3. Topic-based correlations
        logger.info("Topic correlation analysis...")
        topic_corr = self.analyze_topic_correlations()
        all_correlations.extend(topic_corr)
        logger.info(f"  Found {len(topic_corr)} topic correlations")
        
        logger.info(f"Total correlations found: {len(all_correlations)}")
        return all_correlations
    
    # ================================================================
    # Posts DataFrame loader
    # ================================================================
    
    def _get_posts_dataframe(self) -> pd.DataFrame:
        """Load posts with NLP results as a DataFrame"""
        try:
            posts = self.db.get_posts_with_nlp()
            if not posts:
                return pd.DataFrame()
            
            df = pd.DataFrame(posts)
            df['created_at'] = pd.to_datetime(df['created_at'], format='mixed', utc=True)
            df = df.sort_values('created_at').reset_index(drop=True)
            df = df[df['sentiment_score'].notna()]
            
            logger.info(f"Loaded {len(df)} posts with sentiment data")
            return df
            
        except Exception as e:
            logger.error(f"Error loading posts: {e}")
            return pd.DataFrame()
    
    # ================================================================
    # Post-based time correlation (supports sub-day windows)
    # ================================================================
    
    def analyze_time_correlations(self) -> List[Dict[str, Any]]:
        """Analyze correlations between post sentiment and subsequent price changes"""
        correlations = []
        
        posts_df = self._get_posts_dataframe()
        if posts_df.empty:
            logger.warning("No post data for analysis")
            return []
        
        # Crypto correlations
        crypto_data = self.db.get_crypto_data()
        if crypto_data:
            crypto_df = pd.DataFrame(crypto_data)
            crypto_df['timestamp'] = pd.to_datetime(crypto_df['timestamp'], format='mixed', utc=True)
            correlations.extend(self._correlate_posts_with_prices(posts_df, crypto_df, 'coin_id', 'price', 'crypto'))
        else:
            logger.warning("No crypto data available")
        
        # Stock correlations
        stock_data = self.db.get_stock_data()
        if stock_data:
            stock_df = pd.DataFrame(stock_data)
            stock_df['timestamp'] = pd.to_datetime(stock_df['timestamp'], format='mixed', utc=True)
            correlations.extend(self._correlate_posts_with_prices(posts_df, stock_df, 'index_symbol', 'close', 'stock'))
        else:
            logger.warning("No stock data available")
        
        return correlations
    
    def _is_intraday_prices(self, prices_df: pd.DataFrame) -> bool:
        if prices_df is None or prices_df.empty:
            return False
        ts = prices_df['timestamp'].sort_values()
        if len(ts) < 10:
            return False
        median_gap = ts.diff().median()
        if pd.isna(median_gap):
            return False
        return median_gap <= pd.Timedelta(hours=6)

    def _post_price_changes(self, posts_df: pd.DataFrame, prices_df: pd.DataFrame,
                            price_col: str, window_hours: float) -> pd.DataFrame:
        if posts_df.empty or prices_df.empty:
            return pd.DataFrame()
        if window_hours < 24 and not self._is_intraday_prices(prices_df):
            return pd.DataFrame()

        posts = posts_df[['id', 'created_at', 'sentiment_score']].copy()
        posts = posts.sort_values('created_at').reset_index(drop=True)
        prices = prices_df[['timestamp', price_col]].copy().sort_values('timestamp')

        before = pd.merge_asof(
            posts, prices, left_on='created_at', right_on='timestamp', direction='backward'
        )

        future = posts[['id', 'created_at', 'sentiment_score']].copy()
        future['target_time'] = future['created_at'] + pd.to_timedelta(window_hours, unit='h')
        after = pd.merge_asof(
            future.sort_values('target_time'),
            prices, left_on='target_time', right_on='timestamp', direction='forward'
        )

        merged = before.merge(after[['id', price_col]], on='id', suffixes=('_before', '_after'))
        merged = merged.dropna(subset=[f'{price_col}_before', f'{price_col}_after', 'sentiment_score'])
        if merged.empty:
            return merged
        merged['pct_change'] = (
            (merged[f'{price_col}_after'] - merged[f'{price_col}_before']) / merged[f'{price_col}_before']
        ) * 100.0
        return merged[['sentiment_score', 'pct_change']]

    def _correlate_posts_with_prices(self, posts_df: pd.DataFrame, prices_df: pd.DataFrame,
                                     group_col: str, price_col: str,
                                     asset_type: str) -> List[Dict[str, Any]]:
        correlations = []
        for asset_id in prices_df[group_col].unique():
            asset_prices = prices_df[prices_df[group_col] == asset_id].copy()
            for window in self.time_windows:
                data = self._post_price_changes(posts_df, asset_prices, price_col, float(window))
                if data.empty or len(data) < 10:
                    continue
                try:
                    if data['sentiment_score'].std() == 0 or data['pct_change'].std() == 0:
                        continue
                    corr, p_value = pearsonr(data['sentiment_score'], data['pct_change'])
                    if np.isnan(corr):
                        continue
                    correlations.append({
                        'analysis_type': 'time_correlation',
                        'asset': asset_id,
                        'correlation': float(corr),
                        'p_value': float(p_value),
                        'time_window': float(window),
                        'sample_size': len(data),
                        'asset_type': asset_type,
                    })
                except Exception:
                    continue
        return correlations
    
    # ================================================================
    # Event Study (abnormal returns around important posts)
    # ================================================================
    
    def analyze_event_study(self) -> List[Dict[str, Any]]:
        """Event study: analyze abnormal returns around high-impact posts"""
        correlations = []
        
        try:
            posts_df = self._get_posts_dataframe()
            if posts_df.empty:
                return []
            
            # Select "important" posts: strong sentiment or high engagement
            likes_q75 = posts_df['likes'].quantile(0.75)
            important_posts = posts_df[
                (posts_df['sentiment_score'].abs() > 0.5) | 
                (posts_df['likes'] > likes_q75)
            ].copy()
            
            logger.info(f"Analyzing {len(important_posts)} important posts")
            
            # Get market data
            crypto_data = self.db.get_crypto_data()
            stock_data = self.db.get_stock_data()
            
            # BTC event study
            if crypto_data:
                crypto_df = pd.DataFrame(crypto_data)
                crypto_df['timestamp'] = pd.to_datetime(crypto_df['timestamp'], format='mixed', utc=True)
                btc_df = crypto_df[crypto_df['coin_id'] == 'bitcoin'].copy()
                if not btc_df.empty:
                    btc_corr = self._event_study_for_asset(important_posts, btc_df, 'price', 'bitcoin')
                    correlations.extend(btc_corr)
                
                # ETH event study  
                eth_df = crypto_df[crypto_df['coin_id'] == 'ethereum'].copy()
                if not eth_df.empty:
                    eth_corr = self._event_study_for_asset(important_posts, eth_df, 'price', 'ethereum')
                    correlations.extend(eth_corr)
            
            # S&P 500 event study
            if stock_data:
                stock_df = pd.DataFrame(stock_data)
                stock_df['timestamp'] = pd.to_datetime(stock_df['timestamp'], format='mixed', utc=True)
                sp500 = stock_df[stock_df['index_symbol'] == '^GSPC'].copy()
                if not sp500.empty:
                    sp_corr = self._event_study_for_asset(important_posts, sp500, 'close', '^GSPC')
                    correlations.extend(sp_corr)
            
        except Exception as e:
            logger.error(f"Error in event study: {e}")
        
        return correlations
    
    def _event_study_for_asset(self, posts_df: pd.DataFrame, 
                                price_df: pd.DataFrame,
                                price_col: str, asset_name: str) -> List[Dict[str, Any]]:
        """Vectorized event study for a single asset using merge_asof"""
        results = []
        
        try:
            price_df = price_df.sort_values('timestamp').reset_index(drop=True)
            posts_sorted = posts_df.sort_values('created_at').reset_index(drop=True)
            
            # merge_asof: for each post, find the nearest price BEFORE the post
            merged = pd.merge_asof(
                posts_sorted[['created_at', 'sentiment_score', 'id', 'likes']].rename(columns={'created_at': 'timestamp'}),
                price_df[['timestamp', price_col]].rename(columns={price_col: 'price_before'}),
                on='timestamp',
                direction='backward'
            )
            
            # For price AFTER: shift by 1 day
            price_df['date'] = price_df['timestamp'].dt.date
            posts_sorted['date'] = posts_sorted['created_at'].dt.date
            
            # Get next-day price
            price_daily = price_df.groupby('date').agg(
                price_end=(price_col, 'last')
            ).reset_index()
            price_daily['date'] = pd.to_datetime(price_daily['date'])
            price_daily['next_date'] = price_daily['date'] - timedelta(days=1)
            
            # Map: for each post date, get the price 1 day later
            posts_with_date = posts_sorted.copy()
            posts_with_date['post_date'] = pd.to_datetime(posts_with_date['created_at'].dt.date)
            
            next_day_prices = price_daily[['date', 'price_end']].rename(columns={'date': 'post_date'})
            # Shift: post_date + 1 day
            posts_with_date['next_date'] = posts_with_date['post_date'] + timedelta(days=1)
            
            merged2 = pd.merge(
                posts_with_date,
                price_daily[['date', 'price_end']].rename(columns={'date': 'next_date', 'price_end': 'price_after'}),
                on='next_date',
                how='left'
            )
            
            # Also get price on the day of the post
            merged3 = pd.merge(
                merged2,
                price_daily[['date', 'price_end']].rename(columns={'date': 'post_date', 'price_end': 'price_day'}),
                on='post_date',
                how='left'
            )
            
            # Calculate 1-day return
            valid = merged3.dropna(subset=['price_day', 'price_after'])
            valid = valid[valid['price_day'] > 0].copy()
            
            if len(valid) < 10:
                return results
            
            valid['return_1d'] = ((valid['price_after'] - valid['price_day']) / valid['price_day']) * 100
            
            # Correlation: sentiment vs 1-day return
            try:
                corr, p_value = pearsonr(valid['sentiment_score'], valid['return_1d'])
                results.append({
                    'analysis_type': 'event_study',
                    'asset': asset_name,
                    'correlation': float(corr),
                    'p_value': float(p_value),
                    'time_window': 24,
                    'sample_size': len(valid)
                })
            except Exception:
                pass
            
            # Average abnormal return for positive vs negative sentiment posts
            pos_posts = valid[valid['sentiment_score'] > 0.3]
            neg_posts = valid[valid['sentiment_score'] < -0.3]
            
            if len(pos_posts) >= 5:
                results.append({
                    'analysis_type': 'event_study_positive',
                    'asset': asset_name,
                    'correlation': float(pos_posts['return_1d'].mean()),
                    'p_value': None,
                    'time_window': 24,
                    'sample_size': len(pos_posts)
                })
            
            if len(neg_posts) >= 5:
                results.append({
                    'analysis_type': 'event_study_negative',
                    'asset': asset_name,
                    'correlation': float(neg_posts['return_1d'].mean()),
                    'p_value': None,
                    'time_window': 24,
                    'sample_size': len(neg_posts)
                })
            
        except Exception as e:
            logger.error(f"Event study error for {asset_name}: {e}")
        
        return results
    
    # ================================================================
    # Topic-based correlations
    # ================================================================
    
    def analyze_topic_correlations(self) -> List[Dict[str, Any]]:
        """Correlate specific topics (crypto, tariffs, stocks) with relevant assets"""
        correlations = []
        
        try:
            posts_df = self._get_posts_dataframe()
            if posts_df.empty:
                return []
            
            # Topic detection via keywords
            topics = {
                'crypto': ['bitcoin', 'btc', 'crypto', 'ethereum', 'eth', 'blockchain', 'digital currency', 'defi'],
                'tariffs': ['tariff', 'trade', 'china', 'import', 'duty', 'trade war', 'trade deal'],
                'stocks': ['market', 'stock', 'dow', 'nasdaq', 's&p', 'wall street', 'economy', 'gdp', 'jobs'],
            }
            
            for topic, keywords in topics.items():
                pattern = '|'.join(keywords)
                topic_posts = posts_df[posts_df['text'].str.lower().str.contains(pattern, na=False)]
                
                if len(topic_posts) < 5:
                    continue
                
                logger.info(f"Found {len(topic_posts)} posts about '{topic}'")
                
                daily_topic = self._aggregate_daily_sentiment(topic_posts)
                
                if topic == 'crypto':
                    # Correlate crypto-related posts with BTC
                    crypto_data = self.db.get_crypto_data()
                    if crypto_data:
                        crypto_df = pd.DataFrame(crypto_data)
                        crypto_df['timestamp'] = pd.to_datetime(crypto_df['timestamp'], format='mixed', utc=True)
                        btc = crypto_df[crypto_df['coin_id'] == 'bitcoin']
                        if not btc.empty:
                            corrs = self._correlate_with_prices(daily_topic, btc, 'coin_id', 'price', 'crypto')
                            for c in corrs:
                                c['analysis_type'] = 'topic_correlation'
                                c['asset'] = f'bitcoin_topic_{topic}'
                            correlations.extend(corrs)
                
                elif topic in ('tariffs', 'stocks'):
                    # Correlate tariff/stock posts with S&P 500
                    stock_data = self.db.get_stock_data()
                    if stock_data:
                        stock_df = pd.DataFrame(stock_data)
                        stock_df['timestamp'] = pd.to_datetime(stock_df['timestamp'], format='mixed', utc=True)
                        sp500 = stock_df[stock_df['index_symbol'] == '^GSPC']
                        if not sp500.empty:
                            corrs = self._correlate_with_prices(daily_topic, sp500, 'index_symbol', 'close', 'stock')
                            for c in corrs:
                                c['analysis_type'] = 'topic_correlation'
                                c['asset'] = f'^GSPC_topic_{topic}'
                            correlations.extend(corrs)
            
        except Exception as e:
            logger.error(f"Error in topic analysis: {e}")
        
        return correlations
    
    # ================================================================
    # Summary statistics
    # ================================================================
    
    def generate_summary_statistics(self) -> Dict[str, Any]:
        """Generate summary statistics of all correlations"""
        try:
            correlations = self.db.get_all_correlations()
            if not correlations:
                return {}
            
            corr_df = pd.DataFrame(correlations)
            
            stats = {
                'total_correlations': len(corr_df),
                'significant_correlations': int((corr_df['p_value'] < 0.05).sum()) if 'p_value' in corr_df.columns else 0,
                'avg_correlation': float(corr_df['correlation'].mean()),
                'max_correlation': float(corr_df['correlation'].max()),
                'min_correlation': float(corr_df['correlation'].min()),
                'by_type': corr_df.groupby('analysis_type').size().to_dict() if 'analysis_type' in corr_df.columns else {}
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error generating statistics: {e}")
            return {}
