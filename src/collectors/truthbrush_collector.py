"""
Module for collecting posts from Truth Social via truthbrush API
"""

import os
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
import logging
import time
from tqdm import tqdm

logger = logging.getLogger(__name__)


class TruthSocialCollector:
    """Class for collecting posts from Truth Social"""
    
    def __init__(self, username: Optional[str] = None, password: Optional[str] = None, 
                 token: Optional[str] = None):
        """
        Collector initialization
        
        Args:
            username: Truth Social login
            password: Truth Social password
            token: Optional - authentication token
        """
        self.username = username or os.getenv('TRUTHSOCIAL_USERNAME')
        self.password = password or os.getenv('TRUTHSOCIAL_PASSWORD')
        self.token = token or os.getenv('TRUTHSOCIAL_TOKEN')
        
        if not self.token and (not self.username or not self.password):
            raise ValueError(
                "Either token or username and password must be specified. "
                "Set environment variables TRUTHSOCIAL_USERNAME/PASSWORD or TRUTHSOCIAL_TOKEN"
            )
        
        self.target_date = datetime(2025, 1, 1, tzinfo=timezone.utc)
        self.rate_limit_delay = float(os.getenv('RATE_LIMIT_DELAY', '1.0'))
        self.max_retries = int(os.getenv('MAX_RETRIES', '3'))
        
        # Initialize truthbrush client
        self._init_client()
    
    def _init_client(self):
        """Initialize truthbrush client"""
        # Set env vars — truthbrush reads credentials from there
        if self.username:
            os.environ['TRUTHSOCIAL_USERNAME'] = self.username
        if self.password:
            os.environ['TRUTHSOCIAL_PASSWORD'] = self.password
        if self.token:
            os.environ['TRUTHSOCIAL_TOKEN'] = self.token
        
        self._use_python_api = False
        self.client = None

        # Optional: force CLI usage (helps when Python API is geo-blocked)
        if os.getenv('FORCE_TRUTHBRUSH_CLI', '0') == '1':
            logger.info("FORCE_TRUTHBRUSH_CLI=1 → skipping Truthbrush Python API, using CLI")
            self._use_python_api = False
            self.client = None
            return
        
        # Try Python API (correct class is Api, not TruthBrush)
        try:
            from truthbrush.api import Api
            self.client = Api()
            self._use_python_api = True
            logger.info("Truthbrush Python API initialized")
        except (ImportError, Exception) as e:
            logger.warning(f"Truthbrush Python API unavailable ({e}), using CLI")
            # Check for CLI utility
            import shutil
            if not shutil.which('truthbrush'):
                raise RuntimeError(
                    "truthbrush not found as Python API or CLI. "
                    "Install: pip install truthbrush"
                )
            logger.info("Truthbrush CLI available")
    
    def collect_trump_posts(self, account: str = 'realDonaldTrump') -> List[Dict[str, Any]]:
        """
        Collect posts from specified account with date filtering
        
        Args:
            account: Account handle (default: realDonaldTrump)
            
        Returns:
            List of posts
        """
        logger.info(f"Starting collection of posts from account @{account}")
        logger.info(f"Target start date: {self.target_date.strftime('%Y-%m-%d')}")
        
        posts = []
        collected_count = 0
        stopped_early = False
        dumped_keys = False
        
        try:
            # Get statuses via truthbrush
            # Note: truthbrush returns post iterator
            raw_posts = self._fetch_statuses_with_retry(account)
            
            try:
                for post_data in tqdm(raw_posts, desc="Collecting posts"):
                    try:
                        # Parse post date
                        created_at_str = post_data.get('created_at', '')
                        
                        # Truth Social uses ISO format
                        if 'T' in created_at_str:
                            post_date = datetime.fromisoformat(created_at_str.replace('Z', '+00:00'))
                        else:
                            post_date = datetime.strptime(created_at_str, '%Y-%m-%d %H:%M:%S')
                        
                        # Remove tzinfo if naive, for correct comparison
                        if post_date.tzinfo is None:
                            post_date = post_date.replace(tzinfo=timezone.utc)
                        
                        # Date check - stop if post is older than target date
                        if post_date < self.target_date:
                            logger.info(f"Reached post from {post_date.strftime('%Y-%m-%d')} - stopping collection")
                            stopped_early = True
                            break
                        
                        # Extract post data
                        # Optional diagnostics: dump available keys once
                        if not dumped_keys and os.getenv('DUMP_POST_FIELDS', '0') == '1':
                            dumped_keys = True
                            try:
                                logger.info(f"Truthbrush post fields sample keys: {sorted(list(post_data.keys()))[:80]}")
                            except Exception:
                                pass
                        
                        post = {
                            'id': str(post_data.get('id')),
                            'text': self._extract_text(post_data),
                            'created_at': post_date.isoformat(),
                            'likes': post_data.get('favourites_count', 0),
                            'reposts': post_data.get('reblogs_count', 0),
                            'replies': post_data.get('replies_count', 0),
                            'url': post_data.get('url', ''),
                        }
                        
                        posts.append(post)
                        collected_count += 1
                        
                        # Rate limiting
                        if collected_count % 50 == 0:
                            logger.info(f"Collected {collected_count} posts...")
                            time.sleep(self.rate_limit_delay)
                    
                    except Exception as e:
                        logger.warning(f"Error processing post: {e}")
                        continue
            except TypeError as e:
                # truthbrush sometimes returns None from API (rate limit / Cloudflare)
                logger.warning(f"Iteration interrupted (likely rate limit): {e}")
                logger.info(f"Managed to collect {len(posts)} posts before interruption")
            
            logger.info(f"Collection completed: {len(posts)} posts")
            if stopped_early:
                logger.info("Collection stopped upon reaching target date")
            
        except Exception as e:
            logger.error(f"Error during post collection: {e}", exc_info=True)
            if posts:
                logger.info(f"Returning {len(posts)} posts collected before error")
                return posts
            raise
        
        return posts
    
    def _fetch_statuses_with_retry(self, account: str) -> Any:
        """
        Get statuses with retries
        
        Args:
            account: Account handle
            
        Returns:
            Post iterator
        """
        for attempt in range(self.max_retries):
            try:
                # Use truthbrush CLI command via Python API
                # In reality truthbrush provides a method for getting statuses
                statuses = self._call_truthbrush_statuses(account)
                return statuses
            except Exception as e:
                if attempt < self.max_retries - 1:
                    wait_time = (attempt + 1) * 2
                    logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed to get statuses after {self.max_retries} attempts")
                    raise
    
    def _call_truthbrush_statuses(self, account: str):
        """
        Call truthbrush to get statuses
        
        Args:
            account: Account handle
            
        Returns:
            List/iterator of posts
        """
        # If Python API is available — use it directly (faster)
        if self._use_python_api and self.client is not None:
            logger.info(f"Getting statuses via Python API for @{account}")
            # pull_statuses supports created_after for date filtering
            try:
                return self.client.pull_statuses(account, created_after=self.target_date)
            except Exception as e:
                # Often happens due to geographic restriction. Fallback to CLI.
                logger.warning(f"Truthbrush Python API failed ({e}); falling back to CLI")
                self._use_python_api = False
        
        # Fallback: call via CLI
        logger.info(f"Getting statuses via CLI for @{account}")
        import subprocess
        import json
        
        try:
            result = subprocess.run(
                ['truthbrush', 'statuses', account],
                capture_output=True,
                text=True,
                check=True
            )
            
            # Parse output (NDJSON — one JSON object per line)
            posts = []
            for line in result.stdout.strip().split('\n'):
                if line.strip():
                    try:
                        posts.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            
            return posts
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Error calling truthbrush CLI: {e}")
            logger.warning("Returning empty result. Make sure truthbrush is installed and configured.")
            return []
        except Exception as e:
            logger.error(f"Unexpected error calling truthbrush: {e}")
            return []
    
    def _extract_text(self, post_data: Dict[str, Any]) -> str:
        """
        Extract text from post
        
        Args:
            post_data: Post data
            
        Returns:
            Post text
        """
        # Truthbrush may return HTML in content field
        content = post_data.get('content', '')
        
        # Simple HTML tag cleaning
        if '<' in content and '>' in content:
            import re
            content = re.sub(r'<[^>]+>', '', content)
            content = content.replace('&lt;', '<').replace('&gt;', '>')
            content = content.replace('&amp;', '&').replace('&quot;', '"')

        # Remove media file links (images/videos) if they appear in text
        try:
            import re
            media_pattern = re.compile(
                r'https?://\S+\.(?:jpg|jpeg|png|gif|webp|mp4|webm|mov)(?:\?\S*)?',
                flags=re.IGNORECASE
            )
            content = media_pattern.sub('', content)
        except Exception:
            pass
        
        return ' '.join(content.split()).strip()
    
    def get_user_info(self, account: str = 'realDonaldTrump') -> Dict[str, Any]:
        """
        Get user information
        
        Args:
            account: Account handle
            
        Returns:
            User information
        """
        try:
            import subprocess
            import json
            
            result = subprocess.run(
                ['truthbrush', 'user', account],
                capture_output=True,
                text=True,
                check=True
            )
            
            user_info = json.loads(result.stdout)
            logger.info(f"User information for @{account} retrieved")
            return user_info
            
        except Exception as e:
            logger.error(f"Error getting user information: {e}")
            return {}

