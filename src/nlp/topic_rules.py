"""
Rule-based topic matching helpers used by NLP and dashboard filters.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Set


TOPIC_KEYWORDS: Dict[str, List[str]] = {
    "crypto": [
        "crypto", "cryptocurrency", "bitcoin", "btc", "ethereum", "eth", "coin",
        "blockchain", "defi", "token", "nft", "mining", "wallet", "binance",
        "coinbase", "stablecoin", "altcoin",
    ],
    "tariffs": [
        "tariff", "tariffs", "trade", "import", "export", "duty", "customs",
        "levy", "trade war", "trade deal", "trade deficit", "reciprocal",
    ],
    "war": [
        "war", "military", "conflict", "invasion", "troops", "weapon", "defense",
        "army", "nato", "missile", "bomb", "attack", "combat", "soldier",
    ],
    "economy": [
        "economy", "inflation", "gdp", "unemployment", "recession", "growth",
        "market", "jobs", "interest rate", "fed", "federal reserve", "stock",
        "dow", "nasdaq", "wall street",
    ],
    "china": [
        "china", "chinese", "beijing", "xi", "ccp", "taiwan", "hong kong",
        "prc", "mainland",
    ],
    "russia": [
        "russia", "russian", "moscow", "putin", "kremlin", "ukraine",
        "zelensky", "kyiv",
    ],
}


def _normalize_tokens(tokens: Optional[Iterable[str]]) -> Set[str]:
    if not tokens:
        return set()
    return {t.strip().lower() for t in tokens if t and str(t).strip()}


def build_topic_regex(topic: str) -> Optional[re.Pattern]:
    keywords = TOPIC_KEYWORDS.get(topic, [])
    if not keywords:
        return None
    parts = []
    for kw in keywords:
        kw = kw.strip().lower()
        if not kw:
            continue
        if " " in kw:
            parts.append(r"\b" + re.escape(kw).replace(r"\ ", r"\s+") + r"\b")
        else:
            parts.append(r"\b" + re.escape(kw) + r"\b")
    if not parts:
        return None
    return re.compile("|".join(parts), flags=re.IGNORECASE)


def match_topics(
    text: str,
    keywords: Optional[Iterable[str]] = None,
    entities: Optional[Iterable[str]] = None,
) -> List[str]:
    text = (text or "").lower()
    kw_set = _normalize_tokens(keywords)
    ent_set = _normalize_tokens(entities)
    matched = []
    for topic, keys in TOPIC_KEYWORDS.items():
        pattern = build_topic_regex(topic)
        if pattern and pattern.search(text):
            matched.append(topic)
            continue
        if kw_set and any(k.lower() in kw_set for k in keys):
            matched.append(topic)
            continue
        if ent_set and any(k.lower() in ent_set for k in keys):
            matched.append(topic)
            continue
    return matched


# Keywords for classifying tariff posts
TARIFF_THREAT_KEYWORDS = [
    "will impose", "going to impose", "will place", "will put", "will apply",
    "threaten", "threatening", "threat", "warning", "warn", "if they don't",
    "unless", "must", "should", "need to", "have to", "considering",
    "prepared to", "ready to", "planning to", "intend to", "intending",
    "may impose", "might impose", "could impose", "will hit", "will slap",
]

TARIFF_ANNOUNCEMENT_KEYWORDS = [
    "imposed", "imposing", "placed", "placing", "applied", "applying",
    "announced", "announcing", "announcement", "effective", "starting",
    "beginning", "starting today", "starting tomorrow", "as of",
    "today i", "i am imposing", "i am placing", "i am applying",
    "i have imposed", "i have placed", "i have applied", "just imposed",
    "just placed", "just applied", "new tariff", "new tariffs",
]

TARIFF_DISCUSSION_KEYWORDS = [
    "tariff", "tariffs", "trade", "trading", "trade war", "trade deal",
    "import", "export", "duty", "customs", "levy", "trade deficit",
    "reciprocal", "trade agreement", "trade policy", "trade relations",
]


def classify_tariff_post(text: str) -> str:
    """
    Classifies a tariff post into three categories:
    - 'threat': threat of imposing tariffs
    - 'announcement': announcement of tariffs
    - 'discussion': discussion about tariffs (everything else)
    
    Args:
        text: Post text
        
    Returns:
        Category: 'threat', 'announcement' or 'discussion'
    """
    if not text:
        return 'discussion'
    
    text_lower = text.lower()
    
    # First check if there's any mention of tariffs/trade
    has_tariff_mention = False
    for keyword in TARIFF_DISCUSSION_KEYWORDS:
        if keyword in text_lower:
            has_tariff_mention = True
            break
    
    # If there's no mention of tariffs at all, return discussion
    if not has_tariff_mention:
        return 'discussion'
    
    # Check for threat (highest priority) - use word boundaries
    for keyword in TARIFF_THREAT_KEYWORDS:
        # Use regex for exact search
        pattern = r'\b' + re.escape(keyword) + r'\b'
        if re.search(pattern, text_lower, re.IGNORECASE):
            return 'threat'
    
    # Check for announcement
    for keyword in TARIFF_ANNOUNCEMENT_KEYWORDS:
        pattern = r'\b' + re.escape(keyword) + r'\b'
        if re.search(pattern, text_lower, re.IGNORECASE):
            return 'announcement'
    
    # If there's mention of tariffs/trade but no threat or announcement - it's discussion
    return 'discussion'


