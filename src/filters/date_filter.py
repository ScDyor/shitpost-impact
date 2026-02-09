"""
Module for filtering posts by dates and other criteria
"""

from datetime import datetime
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def filter_posts_by_date(posts: List[Dict[str, Any]], 
                         start_date: datetime,
                         end_date: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """
    Filter posts by date range
    
    Args:
        posts: List of posts to filter
        start_date: Start date (inclusive)
        end_date: End date (inclusive). If None - until current moment
        
    Returns:
        Filtered list of posts
    """
    if not posts:
        logger.warning("Empty post list passed for filtering")
        return []
    
    if end_date is None:
        end_date = datetime.now()
    
    filtered = []
    seen_ids = set()
    
    for post in posts:
        # Deduplication
        post_id = post.get('id')
        if post_id in seen_ids:
            continue
        
        # Date parsing
        try:
            created_at = post.get('created_at')
            if isinstance(created_at, str):
                # Try different formats
                if 'T' in created_at:
                    post_date = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
                else:
                    post_date = datetime.strptime(created_at, '%Y-%m-%d %H:%M:%S')
            elif isinstance(created_at, datetime):
                post_date = created_at
            else:
                logger.warning(f"Unsupported date format for post {post_id}")
                continue
            
            # Remove timezone info for comparison
            if post_date.tzinfo:
                post_date = post_date.replace(tzinfo=None)
            
            # Filter by range
            if start_date <= post_date <= end_date:
                filtered.append(post)
                seen_ids.add(post_id)
                
        except Exception as e:
            logger.warning(f"Error parsing date for post {post_id}: {e}")
            continue
    
    logger.info(
        f"Filtering completed: {len(filtered)} out of {len(posts)} posts "
        f"in range {start_date.strftime('%Y-%m-%d')} - {end_date.strftime('%Y-%m-%d')}"
    )
    
    return filtered


def filter_posts_by_keywords(posts: List[Dict[str, Any]], 
                             keywords: List[str],
                             case_sensitive: bool = False) -> List[Dict[str, Any]]:
    """
    Filter posts by keywords
    
    Args:
        posts: List of posts
        keywords: List of keywords to search for
        case_sensitive: Consider case
        
    Returns:
        Posts containing at least one keyword
    """
    if not keywords:
        return posts
    
    filtered = []
    
    for post in posts:
        text = post.get('text', '')
        
        if not case_sensitive:
            text = text.lower()
            keywords_lower = [k.lower() for k in keywords]
        else:
            keywords_lower = keywords
        
        # Check for at least one keyword
        if any(keyword in text for keyword in keywords_lower):
            filtered.append(post)
    
    logger.info(f"Filtering by keywords: {len(filtered)} out of {len(posts)} posts")
    
    return filtered


def deduplicate_posts(posts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove duplicate posts
    
    Args:
        posts: List of posts
        
    Returns:
        List of unique posts
    """
    seen_ids = set()
    unique_posts = []
    
    for post in posts:
        post_id = post.get('id')
        if post_id and post_id not in seen_ids:
            unique_posts.append(post)
            seen_ids.add(post_id)
    
    if len(unique_posts) < len(posts):
        logger.info(f"Removed {len(posts) - len(unique_posts)} duplicates")
    
    return unique_posts


def validate_post_structure(post: Dict[str, Any]) -> bool:
    """
    Check post structure for required fields
    
    Args:
        post: Post to validate
        
    Returns:
        True if structure is valid
    """
    required_fields = ['id', 'text', 'created_at']
    
    for field in required_fields:
        if field not in post or not post[field]:
            logger.warning(f"Post missing required field: {field}")
            return False
    
    return True


def filter_valid_posts(posts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Filter posts with valid structure
    
    Args:
        posts: List of posts
        
    Returns:
        List of valid posts
    """
    valid_posts = [post for post in posts if validate_post_structure(post)]
    
    if len(valid_posts) < len(posts):
        logger.warning(f"Filtered {len(posts) - len(valid_posts)} invalid posts")
    
    return valid_posts

