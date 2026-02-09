"""
Module for working with SQLite database
"""

import sqlite3
import json
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class Database:
    """Class for working with SQLite database"""
    
    def __init__(self, db_path: str = 'data/trump_posts.db'):
        """
        Database initialization
        
        Args:
            db_path: Path to database file
        """
        self.db_path = db_path
        self.conn = None
        self._connect()
        self._create_tables()
        self._migrate_tables()
        self._create_indexes()
    
    def _connect(self):
        """Connect to database"""
        try:
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
            logger.info(f"Connected to database: {self.db_path}")
        except sqlite3.Error as e:
            logger.error(f"Database connection error: {e}")
            raise
    
    def _create_tables(self):
        """Create tables in database"""
        cursor = self.conn.cursor()
        
        # Posts table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS posts (
                id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL,
                likes INTEGER DEFAULT 0,
                reposts INTEGER DEFAULT 0,
                views INTEGER DEFAULT 0,
                collected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # NLP results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS nlp_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                post_id TEXT NOT NULL,
                sentiment_score REAL,
                sentiment_label TEXT,
                entities TEXT,
                keywords TEXT,
                topics TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(post_id) REFERENCES posts(id)
            )
        """)
        
        # Cryptocurrency prices table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS crypto_prices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                coin_id TEXT NOT NULL,
                coin_name TEXT,
                timestamp TIMESTAMP NOT NULL,
                price REAL NOT NULL,
                volume REAL,
                market_cap REAL,
                price_change_1h REAL,
                price_change_24h REAL,
                UNIQUE(coin_id, timestamp)
            )
        """)
        
        # Stock indices table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS stock_indices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                index_symbol TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                UNIQUE(index_symbol, timestamp)
            )
        """)
        
        # Correlations table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS correlations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_type TEXT NOT NULL,
                asset TEXT NOT NULL,
                correlation REAL NOT NULL,
                p_value REAL,
                time_window INTEGER,
                sample_size INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # User topic overrides table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS topic_overrides (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                post_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                action TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(post_id, topic)
            )
        """)
        
        self.conn.commit()
        logger.info("Tables created/checked")
    
    def _migrate_tables(self):
        """Run schema migrations (add columns that may not exist)."""
        cursor = self.conn.cursor()
        try:
            cursor.execute("SELECT views FROM posts LIMIT 1")
        except sqlite3.OperationalError:
            logger.info("Migrating posts table: adding 'views' column")
            cursor.execute("ALTER TABLE posts ADD COLUMN views INTEGER DEFAULT 0")
            self.conn.commit()

        # Ensure topic_overrides table exists (for older DBs)
        try:
            cursor.execute("SELECT 1 FROM topic_overrides LIMIT 1")
        except sqlite3.OperationalError:
            logger.info("Migrating DB: creating 'topic_overrides' table")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS topic_overrides (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    post_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    action TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(post_id, topic)
                )
            """)
            self.conn.commit()

        # Normalize legacy crypto_prices timestamps that were stored as naive local time
        # (no timezone offset in string). Convert them to UTC ISO strings with +00:00.
        try:
            cursor.execute(
                """
                SELECT COUNT(*) as cnt
                FROM crypto_prices
                WHERE timestamp NOT LIKE '%+%'
                  AND timestamp NOT LIKE '%Z'
                  AND timestamp LIKE '%T%'
                """
            )
            to_fix = int(cursor.fetchone()["cnt"] or 0)
        except Exception:
            to_fix = 0

        if to_fix > 0:
            from datetime import datetime as _dt
            local_tz = _dt.now().astimezone().tzinfo
            logger.info(f"Migrating crypto_prices: normalizing {to_fix} naive timestamps to UTC")
            cursor.execute(
                """
                SELECT id, coin_id, timestamp
                FROM crypto_prices
                WHERE timestamp NOT LIKE '%+%'
                  AND timestamp NOT LIKE '%Z'
                  AND timestamp LIKE '%T%'
                """
            )
            rows = cursor.fetchall()
            for row in rows:
                rid = row["id"]
                ts_str = row["timestamp"]
                try:
                    # Parse naive local time and convert to UTC
                    naive = _dt.fromisoformat(ts_str)
                    if naive.tzinfo is None:
                        aware_local = naive.replace(tzinfo=local_tz)
                    else:
                        aware_local = naive
                    utc_ts = aware_local.astimezone(timezone.utc).isoformat()
                    try:
                        cursor.execute(
                            "UPDATE crypto_prices SET timestamp=? WHERE id=?",
                            (utc_ts, rid),
                        )
                    except sqlite3.IntegrityError:
                        # If the target timestamp already exists (UNIQUE conflict), drop this row.
                        cursor.execute("DELETE FROM crypto_prices WHERE id=?", (rid,))
                except Exception:
                    continue
            self.conn.commit()

    def _create_indexes(self):
        """Create indexes to speed up queries"""
        cursor = self.conn.cursor()
        
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_posts_created_at ON posts(created_at)",
            "CREATE INDEX IF NOT EXISTS idx_nlp_post_id ON nlp_results(post_id)",
            "CREATE INDEX IF NOT EXISTS idx_crypto_timestamp ON crypto_prices(timestamp)",
            "CREATE INDEX IF NOT EXISTS idx_crypto_coin ON crypto_prices(coin_id)",
            "CREATE INDEX IF NOT EXISTS idx_stock_timestamp ON stock_indices(timestamp)",
            "CREATE INDEX IF NOT EXISTS idx_stock_symbol ON stock_indices(index_symbol)",
            "CREATE INDEX IF NOT EXISTS idx_corr_asset ON correlations(asset)",
            "CREATE INDEX IF NOT EXISTS idx_topic_override_post ON topic_overrides(post_id)",
            "CREATE INDEX IF NOT EXISTS idx_topic_override_topic ON topic_overrides(topic)",
        ]
        
        for index_sql in indexes:
            cursor.execute(index_sql)
        
        self.conn.commit()
        logger.info("Indexes created")
    
    def save_posts(self, posts: List[Dict[str, Any]]):
        """
        Save posts to database
        
        Args:
            posts: List of posts to save
        """
        cursor = self.conn.cursor()
        
        for post in posts:
            try:
                cursor.execute("""
                    INSERT OR REPLACE INTO posts (id, text, created_at, likes, reposts, views)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    post['id'],
                    post['text'],
                    post['created_at'],
                    post.get('likes', 0),
                    post.get('reposts', 0),
                    post.get('views', 0)
                ))
            except sqlite3.Error as e:
                logger.error(f"Error saving post {post.get('id')}: {e}")
        
        self.conn.commit()
        logger.info(f"Saved {len(posts)} posts")
    
    def save_nlp_results(self, post_id: str, analysis: Dict[str, Any]):
        """
        Save NLP analysis results
        
        Args:
            post_id: Post ID
            analysis: Analysis results
        """
        cursor = self.conn.cursor()
        
        try:
            cursor.execute("""
                INSERT INTO nlp_results 
                (post_id, sentiment_score, sentiment_label, entities, keywords, topics)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                post_id,
                analysis.get('sentiment_score'),
                analysis.get('sentiment_label'),
                json.dumps(analysis.get('entities', [])),
                json.dumps(analysis.get('keywords', [])),
                json.dumps(analysis.get('topics', []))
            ))
            self.conn.commit()
        except sqlite3.Error as e:
            logger.error(f"Error saving NLP results for post {post_id}: {e}")
    
    def save_crypto_data(self, crypto_data: List[Dict[str, Any]]):
        """
        Save cryptocurrency data
        
        Args:
            crypto_data: List of cryptocurrency data
        """
        cursor = self.conn.cursor()
        
        for data in crypto_data:
            try:
                cursor.execute("""
                    INSERT OR REPLACE INTO crypto_prices
                    (coin_id, coin_name, timestamp, price, volume, market_cap, 
                     price_change_1h, price_change_24h)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    data['coin_id'],
                    data.get('coin_name'),
                    data['timestamp'],
                    data['price'],
                    data.get('volume'),
                    data.get('market_cap'),
                    data.get('price_change_1h'),
                    data.get('price_change_24h')
                ))
            except sqlite3.Error as e:
                logger.error(f"Error saving crypto data {data.get('coin_id')}: {e}")
        
        self.conn.commit()
        logger.info(f"Saved {len(crypto_data)} cryptocurrency records")
    
    def save_stock_data(self, stock_data: List[Dict[str, Any]]):
        """
        Save stock indices data
        
        Args:
            stock_data: List of index data
        """
        cursor = self.conn.cursor()
        
        for data in stock_data:
            try:
                cursor.execute("""
                    INSERT OR REPLACE INTO stock_indices
                    (index_symbol, timestamp, open, high, low, close, volume)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    data['symbol'],
                    data['timestamp'],
                    data.get('open'),
                    data.get('high'),
                    data.get('low'),
                    data.get('close'),
                    data.get('volume')
                ))
            except sqlite3.Error as e:
                logger.error(f"Error saving index data {data.get('symbol')}: {e}")
        
        self.conn.commit()
        logger.info(f"Saved {len(stock_data)} stock indices records")
    
    def save_correlations(self, correlations: List[Dict[str, Any]]):
        """
        Save correlation analysis results
        
        Args:
            correlations: List of correlations
        """
        cursor = self.conn.cursor()
        
        for corr in correlations:
            try:
                cursor.execute("""
                    INSERT INTO correlations
                    (analysis_type, asset, correlation, p_value, time_window, sample_size)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    corr['analysis_type'],
                    corr['asset'],
                    corr['correlation'],
                    corr.get('p_value'),
                    corr.get('time_window'),
                    corr.get('sample_size')
                ))
            except sqlite3.Error as e:
                logger.error(f"Error saving correlation: {e}")
        
        self.conn.commit()
        logger.info(f"Saved {len(correlations)} correlations")
    
    def get_all_posts(self) -> List[Dict[str, Any]]:
        """Get all posts"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM posts ORDER BY created_at DESC")
        return [dict(row) for row in cursor.fetchall()]
    
    def get_posts_with_nlp(self) -> List[Dict[str, Any]]:
        """Get posts with NLP results (without duplicates)"""
        cursor = self.conn.cursor()
        # Use subquery to get latest NLP result for each post
        cursor.execute("""
            SELECT p.*, 
                   n.sentiment_score, n.sentiment_label, 
                   n.entities, n.keywords, n.topics
            FROM posts p
            LEFT JOIN (
                SELECT post_id, sentiment_score, sentiment_label, entities, keywords, topics,
                       ROW_NUMBER() OVER (PARTITION BY post_id ORDER BY created_at DESC) as rn
                FROM nlp_results
            ) n ON p.id = n.post_id AND n.rn = 1
            ORDER BY p.created_at DESC
        """)
        
        results = []
        seen_ids = set()  # For additional duplicate protection
        for row in cursor.fetchall():
            data = dict(row)
            post_id = data.get('id')
            
            # Skip duplicates
            if post_id in seen_ids:
                continue
            seen_ids.add(post_id)
            
            # Parse JSON fields
            if data.get('entities'):
                try:
                    data['entities'] = json.loads(data['entities'])
                except (json.JSONDecodeError, TypeError):
                    data['entities'] = []
            if data.get('keywords'):
                try:
                    data['keywords'] = json.loads(data['keywords'])
                except (json.JSONDecodeError, TypeError):
                    data['keywords'] = []
            if data.get('topics'):
                try:
                    data['topics'] = json.loads(data['topics'])
                except (json.JSONDecodeError, TypeError):
                    data['topics'] = []
            results.append(data)
        
        return results

    def set_topic_override(self, post_id: str, topic: str, action: str):
        """
        Add or update user topic override for a post.
        action: 'include' | 'exclude'
        """
        if action not in ('include', 'exclude'):
            raise ValueError("action must be 'include' or 'exclude'")
        cursor = self.conn.cursor()
        cursor.execute(
            """
            INSERT INTO topic_overrides (post_id, topic, action)
            VALUES (?, ?, ?)
            ON CONFLICT(post_id, topic) DO UPDATE SET action=excluded.action
            """,
            (post_id, topic, action),
        )
        self.conn.commit()

    def get_topic_overrides(self, topic: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all topic overrides (optionally filter by topic)"""
        cursor = self.conn.cursor()
        if topic:
            cursor.execute(
                "SELECT post_id, topic, action FROM topic_overrides WHERE topic = ?",
                (topic,),
            )
        else:
            cursor.execute("SELECT post_id, topic, action FROM topic_overrides")
        return [dict(row) for row in cursor.fetchall()]

    def get_topic_overrides_map(self, topic: Optional[str] = None) -> Dict[str, Dict[str, str]]:
        """Return map: {topic: {post_id: action}}"""
        overrides = self.get_topic_overrides(topic=topic)
        out: Dict[str, Dict[str, str]] = {}
        for row in overrides:
            t = row.get("topic")
            pid = row.get("post_id")
            action = row.get("action")
            if not t or not pid or not action:
                continue
            out.setdefault(t, {})[pid] = action
        return out
    
    def get_crypto_data(self, coin_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get cryptocurrency data
        
        Args:
            coin_id: Optional - ID of specific coin
        """
        cursor = self.conn.cursor()
        
        if coin_id:
            cursor.execute("""
                SELECT * FROM crypto_prices 
                WHERE coin_id = ?
                ORDER BY timestamp
            """, (coin_id,))
        else:
            cursor.execute("SELECT * FROM crypto_prices ORDER BY timestamp, coin_id")
        
        return [dict(row) for row in cursor.fetchall()]
    
    def get_stock_data(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get stock indices data
        
        Args:
            symbol: Optional - symbol of specific index
        """
        cursor = self.conn.cursor()
        
        if symbol:
            cursor.execute("""
                SELECT * FROM stock_indices 
                WHERE index_symbol = ?
                ORDER BY timestamp
            """, (symbol,))
        else:
            cursor.execute("SELECT * FROM stock_indices ORDER BY timestamp, index_symbol")
        
        return [dict(row) for row in cursor.fetchall()]
    
    def get_all_correlations(self) -> List[Dict[str, Any]]:
        """Get all correlations"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM correlations ORDER BY ABS(correlation) DESC")
        return [dict(row) for row in cursor.fetchall()]
    
    def get_post_count(self) -> int:
        """Number of posts in database"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM posts")
        return cursor.fetchone()['count']
    
    def has_crypto_data(self) -> bool:
        """Check if cryptocurrency data exists in database"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM crypto_prices")
        return cursor.fetchone()['count'] > 0
    
    def has_intraday_crypto_data_since(
        self,
        coin_id: str,
        since_date: str,
        min_points_per_day: float = 6.0,
    ) -> bool:
        """
        Return True if crypto_prices has intraday (hourly-ish) density since a given date.

        Args:
            coin_id: e.g. 'bitcoin'
            since_date: 'YYYY-MM-DD'
            min_points_per_day: threshold for points/day to treat as intraday
        """
        cursor = self.conn.cursor()
        cursor.execute(
            """
            SELECT
                COUNT(*) as cnt,
                COUNT(DISTINCT DATE(timestamp)) as days,
                MIN(DATE(timestamp)) as min_day,
                MAX(DATE(timestamp)) as max_day
            FROM crypto_prices
            WHERE coin_id = ?
              AND DATE(timestamp) >= DATE(?)
            """,
            (coin_id, since_date),
        )
        row = cursor.fetchone()
        cnt = int(row["cnt"] or 0)
        days = int(row["days"] or 0)
        if cnt == 0 or days == 0:
            return False
        return (cnt / days) >= float(min_points_per_day)

    def has_stock_data(self) -> bool:
        """Check if stock market data exists in database"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM stock_indices")
        return cursor.fetchone()['count'] > 0
    
    def get_unanalyzed_post_ids(self) -> List[str]:
        """Get IDs of posts that haven't been analyzed by NLP yet"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT p.id FROM posts p
            LEFT JOIN nlp_results n ON p.id = n.post_id
            WHERE n.id IS NULL
            ORDER BY p.created_at DESC
        """)
        return [row['id'] for row in cursor.fetchall()]
    
    def get_posts_by_ids(self, post_ids: List[str]) -> List[Dict[str, Any]]:
        """Get posts by list of IDs"""
        if not post_ids:
            return []
        cursor = self.conn.cursor()
        placeholders = ','.join(['?' for _ in post_ids])
        cursor.execute(f"SELECT * FROM posts WHERE id IN ({placeholders}) ORDER BY created_at DESC", post_ids)
        return [dict(row) for row in cursor.fetchall()]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get overall database statistics"""
        cursor = self.conn.cursor()
        
        stats = {}
        
        cursor.execute("SELECT COUNT(*) as count FROM posts")
        stats['total_posts'] = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(*) as count FROM nlp_results")
        stats['analyzed_posts'] = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(DISTINCT coin_id) as count FROM crypto_prices")
        stats['crypto_coins'] = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(DISTINCT index_symbol) as count FROM stock_indices")
        stats['stock_indices'] = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(*) as count FROM correlations")
        stats['correlations'] = cursor.fetchone()['count']

        cursor.execute("SELECT COUNT(*) as count FROM topic_overrides")
        stats['topic_overrides'] = cursor.fetchone()['count']
        
        return stats

    def clean_posts_text(self):
        """
        Remove HTML and media file links from post texts.
        """
        import re
        cursor = self.conn.cursor()
        cursor.execute("SELECT id, text FROM posts")
        rows = cursor.fetchall()
        if not rows:
            return
        media_pattern = re.compile(
            r'https?://\S+\.(?:jpg|jpeg|png|gif|webp|mp4|webm|mov)(?:\?\S*)?',
            flags=re.IGNORECASE
        )
        updates = []
        for row in rows:
            pid = row["id"]
            text = row["text"] or ""
            if "<" in text and ">" in text:
                text = re.sub(r"<[^>]+>", "", text)
            text = media_pattern.sub("", text)
            text = " ".join(text.split()).strip()
            updates.append((text, pid))
        cursor.executemany("UPDATE posts SET text=? WHERE id=?", updates)
        self.conn.commit()

    def vacuum(self):
        """Compact database after bulk edits."""
        cursor = self.conn.cursor()
        cursor.execute("VACUUM")
        self.conn.commit()
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            logger.info("Database connection closed")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()

