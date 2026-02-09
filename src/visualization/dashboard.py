"""
Interactive dashboard for Trump posts & financial markets analysis
Built with Plotly & Dash
"""

import dash
import json
from dash import dcc, html, Input, Output, State, Patch, no_update, ALL
from dash.exceptions import PreventUpdate
import plotly.graph_objs as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any
import logging
import re

from src.nlp.topic_rules import TOPIC_KEYWORDS, build_topic_regex, classify_tariff_post

logger = logging.getLogger(__name__)

# ── Date boundaries ──
DATE_MIN = '2025-01-01'
DATE_MAX = datetime.now().strftime('%Y-%m-%d')
SENTIMENT_POS_THRESHOLD = 0.15
SENTIMENT_NEG_THRESHOLD = -0.15

KEYWORD_FILTERS = TOPIC_KEYWORDS


def _wrap_hover_text(text, max_len=100, line_width=50):
    """Truncate and wrap text for hover tooltips."""
    if not text or text == 'nan':
        return ''
    text = str(text)
    if len(text) > max_len:
        text = text[:max_len] + '…'
    words = text.split()
    lines, current = [], ''
    for word in words:
        if len(current) + len(word) + 1 > line_width and current:
            lines.append(current)
            current = word
        else:
            current = (current + ' ' + word).strip()
    if current:
        lines.append(current)
    return '<br>'.join(lines)


def _compute_marker_sizes(values, min_size=4, max_size=28):
    """
    Min-max normalize engagement values to marker pixel sizes.
    Uses linear scale (not log) for better visual distinction.
    """
    vals = pd.Series(values).fillna(0).astype(float)
    if vals.max() <= 0:
        return np.full(len(vals), min_size)
    
    # Min-max normalization: (x - min) / (max - min)
    mx, mn = vals.max(), vals.min()
    if mx == mn:
        return np.full(len(vals), min_size)
    
    normalized = (vals - mn) / (mx - mn)
    return (min_size + normalized * (max_size - min_size)).values


def _parse_mixed_datetime_to_utc(series: pd.Series) -> pd.Series:
    """
    Parse mixed datetime strings into UTC timestamps.

    Important: some historical rows were stored without timezone (naive) and were
    created using local time (e.g., datetime.fromtimestamp without tz). For those
    values we interpret them as *local time* and convert to UTC.
    """
    if series is None or len(series) == 0:
        return series

    local_tz = datetime.now().astimezone().tzinfo

    def _parse_one(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return pd.NaT
        ts = pd.to_datetime(v, errors='coerce')
        if pd.isna(ts):
            return pd.NaT
        # pd.to_datetime returns Timestamp for scalar inputs
        if ts.tzinfo is None:
            ts = ts.tz_localize(local_tz)
        return ts.tz_convert('UTC')

    # Parse elementwise to avoid pandas "mixed time zones" warnings on vectorized parse
    out = series.map(_parse_one)
    return pd.to_datetime(out, utc=True)


def _normalize_tokens(values: Any) -> set:
    if values is None:
        return set()
    if isinstance(values, str):
        return {values.lower()}
    out = set()
    try:
        for v in values:
            if v is None:
                continue
            out.add(str(v).strip().lower())
    except TypeError:
        pass
    return out


def _post_matches_topic(row: pd.Series, topic: str, overrides: Dict[str, Dict[str, str]], 
                        tariff_category: str = None) -> bool:
    post_id = str(row.get('id', ''))
    if overrides and topic in overrides:
        action = overrides[topic].get(post_id)
        if action == 'include':
            # If this is tariffs and there's a category filter, check category
            if topic == 'tariffs' and tariff_category and tariff_category != 'all':
                text = str(row.get('text', '') or '')
                classified = classify_tariff_post(text)
                if classified != tariff_category:
                    return False
            return True
        if action == 'exclude':
            return False
    text = str(row.get('text', '') or '')
    pattern = build_topic_regex(topic)
    if pattern and pattern.search(text):
        # If this is tariffs and there's a category filter, check category
        if topic == 'tariffs' and tariff_category and tariff_category != 'all':
            classified = classify_tariff_post(text)
            if classified != tariff_category:
                return False
        return True
    kw_set = _normalize_tokens(row.get('keywords'))
    ent_set = _normalize_tokens([e.get('text', '') for e in (row.get('entities') or [])])
    topic_keys = set(k.lower() for k in KEYWORD_FILTERS.get(topic, []))
    if kw_set and (kw_set & topic_keys):
        if topic == 'tariffs' and tariff_category and tariff_category != 'all':
            classified = classify_tariff_post(text)
            if classified != tariff_category:
                return False
        return True
    if ent_set and (ent_set & topic_keys):
        if topic == 'tariffs' and tariff_category and tariff_category != 'all':
            classified = classify_tariff_post(text)
            if classified != tariff_category:
                return False
        return True
    return False


def _apply_topic_filter(df: pd.DataFrame, topics: List[str], overrides: Dict[str, Dict[str, str]], 
                        tariff_category: str = None) -> pd.DataFrame:
    if not topics:
        return df
    mask = []
    for _, row in df.iterrows():
        match_any = False
        for topic in topics:
            if _post_matches_topic(row, topic, overrides, tariff_category):
                match_any = True
                break
        mask.append(match_any)
    return df[pd.Series(mask, index=df.index)]


def _is_intraday_prices(prices: pd.DataFrame) -> bool:
    if prices is None or prices.empty or 'timestamp' not in prices.columns:
        return False
    ts = prices['timestamp'].sort_values()
    if len(ts) < 10:
        return False
    median_gap = ts.diff().median()
    if pd.isna(median_gap):
        return False
    return median_gap <= pd.Timedelta(hours=6)


def _post_price_changes(posts: pd.DataFrame, prices: pd.DataFrame, price_col: str,
                        window_hours: float) -> pd.DataFrame:
    if posts.empty or prices.empty:
        return pd.DataFrame()
    if window_hours < 24 and not _is_intraday_prices(prices):
        return pd.DataFrame()

    p = posts[['id', 'created_at', 'sentiment_score']].copy()
    p = p.sort_values('created_at').reset_index(drop=True)
    pr = prices[['timestamp', price_col]].copy().sort_values('timestamp')

    before = pd.merge_asof(
        p, pr, left_on='created_at', right_on='timestamp', direction='backward'
    )

    future = p[['id', 'created_at', 'sentiment_score']].copy()
    future['target_time'] = future['created_at'] + pd.to_timedelta(window_hours, unit='h')
    after = pd.merge_asof(
        future.sort_values('target_time'),
        pr, left_on='target_time', right_on='timestamp', direction='forward'
    )

    merged = before.merge(after[['id', price_col]], on='id', suffixes=('_before', '_after'))
    merged = merged.dropna(subset=[f'{price_col}_before', f'{price_col}_after', 'sentiment_score'])
    if merged.empty:
        return merged
    merged['pct_change'] = (
        (merged[f'{price_col}_after'] - merged[f'{price_col}_before']) / merged[f'{price_col}_before']
    ) * 100.0
    return merged[['id', 'sentiment_score', 'pct_change']]


def _compute_correlations(posts: pd.DataFrame, prices: pd.DataFrame,
                          group_col: str, price_col: str, window_hours: float,
                          asset_type: str) -> List[Dict[str, Any]]:
    correlations = []
    if posts.empty or prices.empty:
        return correlations
    for asset_id in prices[group_col].unique():
        asset_prices = prices[prices[group_col] == asset_id].copy()
        data = _post_price_changes(posts, asset_prices, price_col, window_hours)
        if data.empty or len(data) < 10:
            continue
        if data['sentiment_score'].std() == 0 or data['pct_change'].std() == 0:
            continue
        try:
            corr = data['sentiment_score'].corr(data['pct_change'])
            if pd.isna(corr):
                continue
            correlations.append({
                'analysis_type': 'post_window_correlation',
                'asset': asset_id,
                'correlation': float(corr),
                'p_value': None,
                'time_window': float(window_hours),
                'sample_size': len(data),
                'asset_type': asset_type,
            })
        except Exception:
            continue
    return correlations


def _build_post_options(posts: pd.DataFrame, max_items: int = 2000, search_query: str = '') -> List[Dict[str, str]]:
    """
    Creates options for post dropdown.
    If search_query is specified, filters posts by date and text.
    Optimized for fast operation.
    """
    if posts.empty:
        return []
    
    df = posts.copy()
    
    # Convert created_at to datetime once
    if 'created_at' in df.columns:
        df['_created_at_dt'] = pd.to_datetime(df['created_at'], errors='coerce')
    else:
        df['_created_at_dt'] = pd.NaT
    
    # Filter by search query
    if search_query and search_query.strip():
        search_lower = search_query.lower().strip()
        search_original = search_query.strip()
        
        # Create mask for filtering
        mask = pd.Series([False] * len(df))
        
        # Text search (fast)
        if 'text' in df.columns:
            text_mask = df['text'].astype(str).str.lower().str.contains(search_lower, na=False, regex=False)
            mask = mask | text_mask
        
        # Date search in different formats (optimized)
        if not df['_created_at_dt'].isna().all():
            date_mask = pd.Series([False] * len(df), index=df.index)
            # Check only valid dates
            valid_dates = df['_created_at_dt'].notna()
            if valid_dates.any():
                # Main date formats
                valid_dt = df.loc[valid_dates, '_created_at_dt']
                date_formats = [
                    ('%Y-%m-%d', 'full'),
                    ('%m/%d/%Y', 'short'),
                    ('%d.%m.%Y', 'alt'),
                    ('%Y-%m', 'year_month'),
                    ('%Y', 'year'),
                ]
                
                for fmt, _ in date_formats:
                    try:
                        date_str = valid_dt.dt.strftime(fmt).astype(str)
                        date_match = date_str.str.contains(search_original, na=False, regex=False)
                        date_mask.loc[valid_dates] = date_mask.loc[valid_dates] | date_match
                    except:
                        pass
            
            mask = mask | date_mask
        
        # Apply filter
        df = df[mask].copy()
    
    if df.empty:
        return []
    
    # Sort by date (use already created column)
    df = df.sort_values('_created_at_dt', ascending=False, na_position='last')
    
    # Limit quantity
    if len(df) > max_items:
        df = df.head(max_items)
    
    # Create options (fast, without row iterations where possible)
    options = []
    for idx, row in df.iterrows():
        created_at = row['_created_at_dt']
        if pd.isna(created_at):
            ts_display = 'Unknown date'
        else:
            ts_display = created_at.strftime('%Y-%m-%d %H:%M')
        
        text = str(row.get('text', '') or '').strip()
        snippet = (text[:100] + '…') if len(text) > 100 else text
        
        label = f"{ts_display} | {snippet}"
        
        options.append({
            'label': label,
            'value': str(row.get('id')),
        })
    
    # Remove temporary column
    df = df.drop(columns=['_created_at_dt'], errors='ignore')
    
    return options


def _post_impact(post: pd.Series, prices: pd.DataFrame, group_col: str, price_col: str,
                 window_hours: float) -> List[Dict[str, Any]]:
    impacts = []
    if post is None or prices.empty:
        return impacts
    for asset_id in prices[group_col].unique():
        asset_prices = prices[prices[group_col] == asset_id].copy()
        change = _post_price_changes(
            pd.DataFrame([post]), asset_prices, price_col, window_hours
        )
        if change.empty:
            continue
        impacts.append({
            'asset': asset_id,
            'pct_change': float(change['pct_change'].iloc[0]),
        })
    return impacts


def _get_post_price_timeline(post: pd.Series, prices: pd.DataFrame, group_col: str, 
                             price_col: str, max_hours: float = 24) -> Dict[str, List[Dict[str, Any]]]:
    """
    Gets timeline of asset price changes after post publication.
    
    Returns:
        Dict with keys - asset_id, values - lists of {hours: float, price: float, pct_change: float}
    """
    timeline_data = {}
    
    if post is None or prices.empty:
        return timeline_data
    
    post_time = pd.to_datetime(post['created_at'])
    if pd.isna(post_time):
        return timeline_data
    
    # Get price before publication (baseline)
    baseline_prices = {}
    for asset_id in prices[group_col].unique():
        asset_prices = prices[prices[group_col] == asset_id].copy()
        asset_prices = asset_prices.sort_values('timestamp')
        
        # Find price immediately before publication
        before_post = asset_prices[asset_prices['timestamp'] <= post_time]
        if not before_post.empty:
            baseline_prices[asset_id] = before_post[price_col].iloc[-1]
    
    # Get prices during window after publication
    end_time = post_time + pd.to_timedelta(max_hours, unit='h')
    
    for asset_id in prices[group_col].unique():
        asset_prices = prices[prices[group_col] == asset_id].copy()
        asset_prices = asset_prices.sort_values('timestamp')
        
        # Filter prices in window after publication
        window_prices = asset_prices[
            (asset_prices['timestamp'] >= post_time) & 
            (asset_prices['timestamp'] <= end_time)
        ].copy()
        
        if window_prices.empty or asset_id not in baseline_prices:
            continue
        
        baseline = baseline_prices[asset_id]
        timeline = []
        
        for _, row in window_prices.iterrows():
            hours_after = (row['timestamp'] - post_time).total_seconds() / 3600.0
            price = row[price_col]
            pct_change = ((price - baseline) / baseline) * 100.0
            
            timeline.append({
                'hours': hours_after,
                'price': float(price),
                'pct_change': float(pct_change),
                'timestamp': row['timestamp']
            })
        
        if timeline:
            timeline_data[asset_id] = timeline
    
    return timeline_data


def create_dashboard(posts_df: List[Dict[str, Any]],
                     crypto_df: List[Dict[str, Any]],
                     stock_df: List[Dict[str, Any]],
                     correlations: List[Dict[str, Any]],
                     host: str = '127.0.0.1',
                     port: int = 8050,
                     db=None) -> dash.Dash:
    """Create an interactive Dash dashboard."""
    logger.info("=" * 60)
    logger.info("DASHBOARD v3.0 - FIXED (NO VIEWS OPTION)")
    logger.info("=" * 60)
    logger.info("Creating interactive dashboard...")

    # Convert to DataFrames
    posts = pd.DataFrame(posts_df) if posts_df else pd.DataFrame()
    # Remove duplicates by ID immediately after creating DataFrame
    if not posts.empty and 'id' in posts.columns:
        initial_count = len(posts)
        posts = posts.drop_duplicates(subset=['id'], keep='first')
        if len(posts) < initial_count:
            logger.warning(f"Removed {initial_count - len(posts)} duplicate posts from DataFrame")
    crypto = pd.DataFrame(crypto_df) if crypto_df else pd.DataFrame()
    stocks = pd.DataFrame(stock_df) if stock_df else pd.DataFrame()
    corr = pd.DataFrame(correlations) if correlations else pd.DataFrame()

    # Parse dates
    if not posts.empty and 'created_at' in posts.columns:
        posts['created_at'] = _parse_mixed_datetime_to_utc(posts['created_at'])
    if not crypto.empty and 'timestamp' in crypto.columns:
        crypto['timestamp'] = _parse_mixed_datetime_to_utc(crypto['timestamp'])
    if not stocks.empty and 'timestamp' in stocks.columns:
        stocks['timestamp'] = _parse_mixed_datetime_to_utc(stocks['timestamp'])

    # ── Prepare data for callback closure ──
    eth_data = None
    btc_data = None
    sp500_data = None

    if not crypto.empty:
        _eth = crypto[crypto['coin_id'] == 'ethereum'].copy()
        eth_data = _eth.sort_values('timestamp') if not _eth.empty else None
        _btc = crypto[crypto['coin_id'] == 'bitcoin'].copy()
        btc_data = _btc.sort_values('timestamp') if not _btc.empty else None

    if not stocks.empty:
        _sp = stocks[stocks['index_symbol'] == '^GSPC'].copy()
        sp500_data = _sp.sort_values('timestamp') if not _sp.empty else None

    app = dash.Dash(__name__, 
                    suppress_callback_exceptions=True)

    colors = {
        'background': '#0f0f23',
        'card_bg': '#1a1a2e',
        'text': '#e0e0e0',
        'accent': '#00d4ff',
        'positive': '#00cc96',
        'negative': '#ef553b',
        'neutral': '#636efa',
        'eth_color': '#627eea',
        'btc_color': '#f2a900',
        'sp500_color': '#00cc96',
    }

    # Build static charts
    heatmap_fig = create_correlation_heatmap(corr)
    sentiment_fig = create_sentiment_distribution(posts)
    top_correlations_fig = create_top_correlations(corr)

    # Summary stats
    total_posts = len(posts)
    crypto_coins = crypto['coin_id'].nunique() if not crypto.empty else 0
    total_corr = len(corr)
    avg_sentiment = (posts['sentiment_score'].mean()
                     if not posts.empty and 'sentiment_score' in posts.columns else None)

    card_style = {
        'backgroundColor': colors['card_bg'], 'padding': '20px',
        'borderRadius': '10px', 'border': '1px solid #2a2a4a',
        'textAlign': 'center', 'minWidth': '180px', 'flex': '1', 'margin': '0 8px',
    }

    initial_timeline = _build_timeline_figure(posts, crypto, stocks, colors, 'fixed')

    # ── Serialize posts for Store (remove duplicates) ──
    if not posts.empty:
        ps = posts.copy()
        # Remove duplicates by ID before serialization
        ps = ps.drop_duplicates(subset=['id'], keep='first')
        ps['created_at'] = ps['created_at'].dt.strftime('%Y-%m-%dT%H:%M:%S+00:00')
        posts_store_data = ps.to_dict('records')
        logger.info(f"Posts serialized: {len(posts_store_data)} unique posts (was {len(posts)} before deduplication)")
    else:
        posts_store_data = []

    overrides_map = db.get_topic_overrides_map() if db else {}
    post_options = _build_post_options(posts) if not posts.empty else []

    app.layout = html.Div(
        id='main-container',
        style={'backgroundColor': colors['background'], 'padding': '30px',
               'fontFamily': 'Arial, sans-serif', 'minHeight': '100vh'},
        children=[
            html.Div(
                style={'textAlign': 'right', 'color': '#00ff00', 'fontSize': '12px', 'marginBottom': '5px', 'fontWeight': 'bold'},
                children='🔄 Dashboard v2.0 FIXED (No Views!) - 2026-02-08 11:15'
            ),
            html.H1("Trump's Truth Social Posts & Financial Markets",
                     style={'textAlign': 'center', 'color': colors['accent'],
                            'marginBottom': '10px', 'fontSize': '28px'}),
            html.P("Correlation analysis between Trump's posts, cryptocurrency, and stock markets",
                    style={'textAlign': 'center', 'color': '#888',
                           'marginBottom': '30px', 'fontSize': '14px'}),

            # ── Summary cards ──
            html.Div(
                style={'display': 'flex', 'justifyContent': 'center',
                       'marginBottom': '30px', 'flexWrap': 'wrap', 'gap': '8px'},
                children=[
                    html.Div(style=card_style, children=[
                        html.P('Total Posts', style={'color': '#888', 'margin': '0', 'fontSize': '12px'}),
                        html.H2(f"{total_posts:,}", style={'color': colors['accent'], 'margin': '5px 0 0 0'})
                    ]),
                    html.Div(style=card_style, children=[
                        html.P('Cryptocurrencies', style={'color': '#888', 'margin': '0', 'fontSize': '12px'}),
                        html.H2(f"{crypto_coins}", style={'color': colors['btc_color'], 'margin': '5px 0 0 0'})
                    ]),
                    html.Div(style=card_style, children=[
                        html.P('Correlations Found', style={'color': '#888', 'margin': '0', 'fontSize': '12px'}),
                        html.H2(f"{total_corr:,}", style={'color': colors['positive'], 'margin': '5px 0 0 0'})
                    ]),
                    html.Div(style=card_style, children=[
                        html.P('Avg. Sentiment', style={'color': '#888', 'margin': '0', 'fontSize': '12px'}),
                        html.H2(
                            f"{avg_sentiment:.3f}" if avg_sentiment is not None else "N/A",
                            style={'color': (colors['positive'] if avg_sentiment and avg_sentiment > 0
                                             else colors['negative'] if avg_sentiment and avg_sentiment < 0
                                             else '#aaa'), 'margin': '5px 0 0 0'})
                    ]),
                ]
            ),

            # ════════════════════════════════════════════
            #  FILTERS PANEL
            # ════════════════════════════════════════════
            html.Div(
                style={'backgroundColor': colors['card_bg'], 'borderRadius': '10px',
                       'padding': '15px 20px', 'marginBottom': '20px',
                       'border': '1px solid #2a2a4a'},
                children=[
                    html.Div(
                        style={'display': 'flex', 'justifyContent': 'space-between',
                               'alignItems': 'center', 'marginBottom': '12px'},
                        children=[
                            html.H4('Post Filters',
                                    style={'color': colors['accent'], 'margin': '0'}),
                            # ── Live post count badge ──
                            html.Span(id='filtered-post-count',
                                      children=f'Showing {total_posts:,} posts',
                                      style={'color': colors['accent'], 'fontSize': '14px',
                                             'fontWeight': 'bold',
                                             'backgroundColor': 'rgba(0,212,255,0.1)',
                                             'padding': '4px 14px', 'borderRadius': '12px',
                                             'border': f'1px solid {colors["accent"]}'}),
                        ]
                    ),
                    html.Div(
                        style={'display': 'flex', 'gap': '30px', 'flexWrap': 'wrap',
                               'alignItems': 'center'},
                        children=[
                            # Sentiment
                            html.Div(children=[
                                html.Label('Sentiment:',
                                           style={'color': colors['text'], 'marginRight': '10px',
                                                  'fontWeight': 'bold'}),
                                dcc.Checklist(
                                    id='sentiment-filter',
                                    options=[
                                        {'label': ' Positive', 'value': 'positive'},
                                        {'label': ' Negative', 'value': 'negative'},
                                        {'label': ' Neutral', 'value': 'neutral'},
                                    ],
                                    value=['positive', 'negative'],
                                    inline=True,
                                    style={'color': colors['text']},
                                    labelStyle={'marginRight': '15px', 'color': colors['text']},
                                    inputStyle={'marginRight': '5px'},
                                )
                            ]),
                            # Topics
                            html.Div(children=[
                                html.Label('Topics:',
                                           style={'color': colors['text'], 'marginRight': '10px',
                                                  'fontWeight': 'bold'}),
                                dcc.Dropdown(
                                    id='keyword-filter',
                                    options=[
                                        {'label': 'Crypto', 'value': 'crypto'},
                                        {'label': 'Tariffs / Trade', 'value': 'tariffs'},
                                        {'label': 'War / Military', 'value': 'war'},
                                        {'label': 'Economy', 'value': 'economy'},
                                        {'label': 'China', 'value': 'china'},
                                        {'label': 'Russia / Ukraine', 'value': 'russia'},
                                    ],
                                    multi=True,
                                    placeholder='All topics',
                                    style={'minWidth': '300px'},
                                    className='dash-dropdown-dark',
                                )
                            ]),
                            # Tariff categories (only shown when tariffs topic is selected)
                            html.Div(id='tariff-category-filter-container', children=[
                                html.Label('Tariff Category:',
                                           style={'color': colors['text'], 'marginRight': '10px',
                                                  'fontWeight': 'bold'}),
                                dcc.Dropdown(
                                    id='tariff-category-filter',
                                    options=[
                                        {'label': 'All Tariffs / Trade', 'value': 'all'},
                                        {'label': 'Threats', 'value': 'threat'},
                                        {'label': 'Announcements', 'value': 'announcement'},
                                        {'label': 'Discussion', 'value': 'discussion'},
                                    ],
                                    value='all',
                                    clearable=False,
                                    style={'minWidth': '300px'},
                                    className='dash-dropdown-dark',
                                )
                            ], style={'display': 'none'}),
                            # Dot sizing
                            html.Div(children=[
                                html.Label('Dot size:',
                                           style={'color': colors['text'], 'marginRight': '10px',
                                                  'fontWeight': 'bold'}),
                                dcc.RadioItems(
                                    id='sizing-mode',
                                    options=[
                                        {'label': ' Fixed', 'value': 'fixed'},
                                        {'label': ' By Likes', 'value': 'likes'},
                                        {'label': ' By Reposts', 'value': 'reposts'},
                                    ],
                                    value='fixed',
                                    inline=True,
                                    style={'color': colors['text']},
                                    labelStyle={'marginRight': '12px', 'color': colors['text']},
                                    inputStyle={'marginRight': '4px'},
                                )
                            ]),
                        ]
                    ),
                ]
            ),

            # ── Timeline chart ──
            html.Div(
                style={'backgroundColor': colors['card_bg'], 'borderRadius': '10px',
                       'padding': '20px', 'marginBottom': '25px', 'border': '1px solid #2a2a4a'},
                children=[
                    html.H3('Timeline: Posts & Market Data',
                            style={'color': colors['accent'], 'marginTop': '0'}),
                    html.P('Scroll to zoom, drag to pan. Click a post dot to read all posts for that day.',
                           style={'color': '#666', 'fontSize': '12px', 'marginBottom': '10px'}),
                    dcc.Graph(id='timeline-chart', figure=initial_timeline,
                              config={'scrollZoom': True, 'displayModeBar': True}),
                ]
            ),

            # ── Modal for post details ──
            html.Div(
                id='post-modal', style={'display': 'none'},
                children=[
                    html.Div(id='modal-overlay', n_clicks=0,
                             style={'position': 'fixed', 'top': 0, 'left': 0,
                                    'width': '100%', 'height': '100%',
                                    'backgroundColor': 'rgba(0,0,0,0.85)', 'zIndex': 1000}),
                    html.Div(
                        style={'position': 'fixed', 'top': '50%', 'left': '50%',
                               'transform': 'translate(-50%, -50%)',
                               'backgroundColor': colors['card_bg'],
                               'padding': '30px', 'borderRadius': '15px',
                               'border': f'2px solid {colors["accent"]}',
                               'width': '650px', 'maxWidth': '90vw',
                               'maxHeight': '80vh', 'overflowY': 'auto',
                               'zIndex': 1001,
                               'boxShadow': '0 10px 50px rgba(0,212,255,0.3)'},
                        children=[
                            html.Div(
                                style={'display': 'flex', 'justifyContent': 'space-between',
                                       'alignItems': 'center', 'marginBottom': '15px'},
                                children=[
                                    html.H3(id='modal-title',
                                            style={'color': colors['accent'], 'margin': '0'}),
                                    html.Button('✕', id='close-modal',
                                                style={'backgroundColor': 'transparent',
                                                       'border': 'none', 'color': colors['text'],
                                                       'fontSize': '24px', 'cursor': 'pointer',
                                                       'padding': 0, 'width': '30px', 'height': '30px'})
                                ]
                            ),
                            html.Div(id='modal-post-date',
                                     style={'color': '#888', 'fontSize': '13px', 'marginBottom': '10px'}),
                            html.Div(id='modal-post-sentiment',
                                     style={'fontSize': '13px', 'marginBottom': '15px'}),
                            html.Div(
                                style={'display': 'flex', 'flexDirection': 'column', 'gap': '12px',
                                       'marginBottom': '15px'},
                                children=[
                                    html.Div(
                                        style={'display': 'flex', 'alignItems': 'center', 'gap': '12px',
                                               'flexWrap': 'wrap'},
                                        children=[
                                            html.Label('Filter by topic:',
                                                       style={'color': colors['text'], 'fontWeight': 'bold'}),
                                            dcc.Dropdown(
                                                id='modal-topic-filter',
                                                options=[
                                                    {'label': 'All topics', 'value': 'all'},
                                                    {'label': 'Crypto', 'value': 'crypto'},
                                                    {'label': 'Tariffs / Trade', 'value': 'tariffs'},
                                                    {'label': 'War / Military', 'value': 'war'},
                                                    {'label': 'Economy', 'value': 'economy'},
                                                    {'label': 'China', 'value': 'china'},
                                                    {'label': 'Russia / Ukraine', 'value': 'russia'},
                                                ],
                                                value='all',
                                                clearable=False,
                                                style={'minWidth': '200px'},
                                                className='dash-dropdown-dark',
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        style={'display': 'flex', 'alignItems': 'center', 'gap': '12px',
                                               'flexWrap': 'wrap'},
                                        children=[
                                            html.Label('Topic override:',
                                                       style={'color': colors['text'], 'fontWeight': 'bold'}),
                                            dcc.Dropdown(
                                                id='topic-override-topic',
                                                options=[
                                                    {'label': 'Crypto', 'value': 'crypto'},
                                                    {'label': 'Tariffs / Trade', 'value': 'tariffs'},
                                                    {'label': 'War / Military', 'value': 'war'},
                                                    {'label': 'Economy', 'value': 'economy'},
                                                    {'label': 'China', 'value': 'china'},
                                                    {'label': 'Russia / Ukraine', 'value': 'russia'},
                                                ],
                                                placeholder='Select topic for buttons',
                                                style={'minWidth': '260px'},
                                                className='dash-dropdown-dark',
                                            ),
                                            html.Span('Select topic, then use buttons per post',
                                                      style={'color': '#888', 'fontSize': '12px'}),
                                        ],
                                    ),
                                ],
                            ),
                            html.Hr(style={'borderColor': '#2a2a4a', 'margin': '15px 0'}),
                            html.Div(id='modal-post-text',
                                     style={'color': colors['text'], 'fontSize': '15px',
                                            'lineHeight': '1.6'})
                        ]
                    ),
                ]
            ),

            # Hidden stores
            dcc.Store(id='posts-store', data=posts_store_data),
            dcc.Store(id='topic-overrides-store', data=overrides_map),
            dcc.Store(id='modal-clicked-date-store', data=None),  # Store selected date for modal window

            # ── Correlation heatmap ──
            html.Div(
                style={'backgroundColor': colors['card_bg'], 'borderRadius': '10px',
                       'padding': '20px', 'marginBottom': '25px', 'border': '1px solid #2a2a4a'},
                children=[
                    html.H3('Correlation Heatmap', style={'color': colors['accent'], 'marginTop': '0'}),
                    html.Div(
                        style={'display': 'flex', 'gap': '18px', 'flexWrap': 'wrap',
                               'alignItems': 'center', 'marginBottom': '12px'},
                        children=[
                            html.Div(children=[
                                html.Label('Window:',
                                           style={'color': colors['text'], 'fontWeight': 'bold',
                                                  'marginRight': '8px'}),
                                dcc.Dropdown(
                                    id='corr-time-window',
                                    options=[
                                        {'label': '30m', 'value': 0.5},
                                        {'label': '1h', 'value': 1},
                                        {'label': '3h', 'value': 3},
                                        {'label': '6h', 'value': 6},
                                        {'label': '12h', 'value': 12},
                                        {'label': '24h', 'value': 24},
                                    ],
                                    value=6,
                                    clearable=False,
                                    style={'minWidth': '140px'},
                                    className='dash-dropdown-dark',
                                ),
                            ]),
                            html.Div(children=[
                                html.Label('Sentiment:',
                                           style={'color': colors['text'], 'fontWeight': 'bold',
                                                  'marginRight': '8px'}),
                                dcc.Dropdown(
                                    id='corr-sentiment-filter',
                                    options=[
                                        {'label': 'All', 'value': 'all'},
                                        {'label': 'Positive', 'value': 'positive'},
                                        {'label': 'Negative', 'value': 'negative'},
                                        {'label': 'Neutral', 'value': 'neutral'},
                                    ],
                                    value='all',
                                    clearable=False,
                                    style={'minWidth': '160px'},
                                    className='dash-dropdown-dark',
                                ),
                            ]),
                            html.Div(children=[
                                html.Label('Topics:',
                                           style={'color': colors['text'], 'fontWeight': 'bold',
                                                  'marginRight': '8px'}),
                                dcc.Dropdown(
                                    id='corr-topic-filter',
                                    options=[
                                        {'label': 'Crypto', 'value': 'crypto'},
                                        {'label': 'Tariffs / Trade', 'value': 'tariffs'},
                                        {'label': 'War / Military', 'value': 'war'},
                                        {'label': 'Economy', 'value': 'economy'},
                                        {'label': 'China', 'value': 'china'},
                                        {'label': 'Russia / Ukraine', 'value': 'russia'},
                                    ],
                                    multi=True,
                                    placeholder='All topics',
                                    style={'minWidth': '240px'},
                                    className='dash-dropdown-dark',
                                ),
                            ]),
                            html.Div(children=[
                                html.Label('Period:',
                                           style={'color': colors['text'], 'fontWeight': 'bold',
                                                  'marginRight': '8px'}),
                                dcc.DatePickerRange(
                                    id='corr-date-range',
                                    start_date=DATE_MIN,
                                    end_date=DATE_MAX,
                                    min_date_allowed=DATE_MIN,
                                    max_date_allowed=DATE_MAX,
                                    display_format='YYYY-MM-DD',
                                ),
                            ]),
                        ],
                    ),
                    dcc.Graph(id='correlation-heatmap', figure=heatmap_fig)
                ]
            ),

            # ── Sentiment + Top correlations ──
            html.Div(
                style={'display': 'flex', 'gap': '20px', 'marginBottom': '25px', 'flexWrap': 'wrap'},
                children=[
                    html.Div(
                        style={'backgroundColor': colors['card_bg'], 'borderRadius': '10px',
                               'padding': '20px', 'flex': '1', 'minWidth': '400px',
                               'border': '1px solid #2a2a4a'},
                        children=[
                            html.H3('Sentiment Distribution',
                                    style={'color': colors['accent'], 'marginTop': '0'}),
                            dcc.Graph(id='sentiment-distribution', figure=sentiment_fig)
                        ]
                    ),
                    html.Div(
                        style={'backgroundColor': colors['card_bg'], 'borderRadius': '10px',
                               'padding': '20px', 'flex': '1', 'minWidth': '400px',
                               'border': '1px solid #2a2a4a'},
                        children=[
                            html.H3('Top Correlations',
                                    style={'color': colors['accent'], 'marginTop': '0'}),
                            dcc.Graph(id='top-correlations', figure=top_correlations_fig)
                        ]
                    ),
                ]
            ),

            # ── Post impact ──
            html.Div(
                style={'backgroundColor': colors['card_bg'], 'borderRadius': '10px',
                       'padding': '20px', 'marginBottom': '25px', 'border': '1px solid #2a2a4a'},
                children=[
                    html.H3('Post Impact on Assets', style={'color': colors['accent'], 'marginTop': '0'}),
                    html.Div(
                        style={'display': 'flex', 'flexDirection': 'column', 'gap': '12px', 'marginBottom': '12px'},
                        children=[
                            html.Div(
                                style={'display': 'flex', 'gap': '12px', 'flexWrap': 'wrap',
                                       'alignItems': 'center'},
                                children=[
                                    dcc.Input(
                                        id='post-search-input',
                                        type='text',
                                        placeholder='Search by date (2025-01-15) or text...',
                                        style={
                                            'minWidth': '300px', 'flex': '1',
                                            'padding': '10px', 'borderRadius': '5px',
                                            'backgroundColor': '#1a1a2e', 'color': '#e0e0e0',
                                            'border': '1px solid #2a2a4a', 'fontSize': '14px'
                                        },
                                        debounce=True,
                                    ),
                                    html.Button(
                                        'Clear',
                                        id='post-search-clear',
                                        n_clicks=0,
                                        style={
                                            'padding': '10px 20px', 'borderRadius': '5px',
                                            'backgroundColor': '#2a2a4a', 'color': '#e0e0e0',
                                            'border': '1px solid #2a2a4a', 'cursor': 'pointer',
                                            'fontSize': '14px'
                                        },
                                    ),
                                ],
                            ),
                            dcc.Dropdown(
                                id='corr-post-select',
                                options=post_options,
                                placeholder='Select a post to analyze',
                                style={'minWidth': '100%'},
                                className='dash-dropdown-dark',
                                searchable=False,  # Disable built-in search, use our own
                                clearable=True,
                            ),
                            html.Span('Uses the same time window as the correlation filter',
                                      style={'color': '#888', 'fontSize': '12px'}),
                        ],
                    ),
                    html.Div(
                        style={'display': 'flex', 'gap': '12px', 'flexWrap': 'wrap',
                               'alignItems': 'center', 'marginBottom': '12px'},
                        children=[
                            html.Label('Timeline window:',
                                      style={'color': colors['text'], 'fontWeight': 'bold',
                                             'marginRight': '8px'}),
                            dcc.Dropdown(
                                id='post-timeline-window',
                                options=[
                                    {'label': '30 minutes', 'value': 0.5},
                                    {'label': '1 hour', 'value': 1},
                                    {'label': '3 hours', 'value': 3},
                                    {'label': '6 hours', 'value': 6},
                                    {'label': '12 hours', 'value': 12},
                                    {'label': '24 hours', 'value': 24},
                                ],
                                value=24,
                                style={'minWidth': '150px'},
                                className='dash-dropdown-dark',
                            ),
                        ],
                    ),
                    dcc.Graph(id='post-impact-chart'),
                    html.H4('Price Timeline After Post', 
                           style={'color': colors['accent'], 'marginTop': '30px', 'marginBottom': '10px'}),
                    dcc.Graph(id='post-price-timeline-chart'),
                ],
            ),

            html.Div(
                style={'textAlign': 'center', 'color': '#444', 'marginTop': '40px', 'fontSize': '12px'},
                children=[
                    html.P(f'Last updated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'),
                    html.P('Data sources: Truth Social, CoinGecko, Yahoo Finance')
                ]
            ),
        ]
    )

    # ══════════════════════════════════════════════════════════════
    #  Callback 0 — Show/hide tariff category filter
    # ══════════════════════════════════════════════════════════════
    @app.callback(
        Output('tariff-category-filter-container', 'style'),
        Input('keyword-filter', 'value'),
        prevent_initial_call=False,
    )
    def toggle_tariff_category_filter(keyword_vals):
        """Shows tariff category filter only when 'tariffs' topic is selected"""
        if keyword_vals and 'tariffs' in keyword_vals:
            return {'display': 'block'}
        return {'display': 'none'}

    # ══════════════════════════════════════════════════════════════
    #  Callback 1 — Update timeline + post count
    # ══════════════════════════════════════════════════════════════
    @app.callback(
        [Output('timeline-chart', 'figure'),
         Output('filtered-post-count', 'children')],
        [Input('sentiment-filter', 'value'),
         Input('keyword-filter', 'value'),
         Input('tariff-category-filter', 'value'),
         Input('sizing-mode', 'value'),
         Input('timeline-chart', 'relayoutData')],
        [State('posts-store', 'data'),
         State('topic-overrides-store', 'data')],
    )
    def update_timeline(sentiment_vals, keyword_vals, tariff_category, sizing_mode, relayout_data, posts_store, overrides_store):
        ctx = dash.callback_context
        if not ctx.triggered:
            raise PreventUpdate

        trigger = ctx.triggered[0]['prop_id']

        # ─── A) ZOOM / PAN → Patch Y-axes only (sentiment always fixed) ───
        if 'relayoutData' in trigger:
            if not relayout_data:
                raise PreventUpdate

            x0 = relayout_data.get('xaxis.range[0]')
            x1 = relayout_data.get('xaxis.range[1]')

            if x0 is None or x1 is None:
                if 'xaxis.autorange' in relayout_data:
                    p = Patch()
                    p['layout']['yaxis']['autorange'] = True
                    p['layout']['yaxis2']['autorange'] = True
                    p['layout']['yaxis3']['autorange'] = True
                    # Sentiment ALWAYS [-1, 1]
                    p['layout']['yaxis4']['range'] = [-1, 1]
                    return p, no_update
                raise PreventUpdate

            try:
                x0_dt = pd.to_datetime(x0, format='ISO8601', utc=True)
                x1_dt = pd.to_datetime(x1, format='ISO8601', utc=True)
            except Exception:
                try:
                    x0_dt = pd.to_datetime(x0, utc=True)
                    x1_dt = pd.to_datetime(x1, utc=True)
                except Exception:
                    raise PreventUpdate

            p = Patch()
            PAD = 0.05
            # Switch x-axis tick formatting for short ranges (<= 7 days)
            try:
                visible_hours = (x1_dt - x0_dt).total_seconds() / 3600.0
            except Exception:
                visible_hours = None
            if visible_hours is not None and visible_hours <= 24 * 7:
                # 6-hour ticks with time labels
                p['layout']['xaxis']['tickformat'] = '%d %b<br>%H:%M'
                p['layout']['xaxis']['dtick'] = 6 * 3600 * 1000
            else:
                p['layout']['xaxis']['tickformat'] = '%d %b %Y'
                p['layout']['xaxis']['dtick'] = None

            def _vis_rng(ts_col, val_col):
                mask = (ts_col >= x0_dt) & (ts_col <= x1_dt)
                vals = val_col[mask]
                if vals.empty:
                    return None
                lo, hi = float(vals.min()), float(vals.max())
                d = (hi - lo) * PAD if hi > lo else max(abs(hi), 1) * PAD
                return [lo - d, hi + d]

            if eth_data is not None and not eth_data.empty:
                rng = _vis_rng(eth_data['timestamp'], eth_data['price'])
                if rng:
                    p['layout']['yaxis']['range'] = rng
                    p['layout']['yaxis']['autorange'] = False
            if btc_data is not None and not btc_data.empty:
                rng = _vis_rng(btc_data['timestamp'], btc_data['price'])
                if rng:
                    p['layout']['yaxis2']['range'] = rng
                    p['layout']['yaxis2']['autorange'] = False
            if sp500_data is not None and not sp500_data.empty:
                rng = _vis_rng(sp500_data['timestamp'], sp500_data['close'])
                if rng:
                    p['layout']['yaxis3']['range'] = rng
                    p['layout']['yaxis3']['autorange'] = False

            # Sentiment ALWAYS [-1, 1]
            p['layout']['yaxis4']['range'] = [-1, 1]

            return p, no_update

        # ─── B) FILTER / SIZING change → rebuild figure ───
        if not posts_store:
            fig = _build_timeline_figure(pd.DataFrame(), crypto, stocks, colors, sizing_mode or 'fixed')
            return fig, 'Showing 0 posts'

        df = pd.DataFrame(posts_store)
        # Remove duplicates by ID
        if 'id' in df.columns:
            initial_count = len(df)
            df = df.drop_duplicates(subset=['id'], keep='first')
            if len(df) < initial_count:
                logger.warning(f"Removed {initial_count - len(df)} duplicate posts in callback")
        df['created_at'] = pd.to_datetime(df['created_at'], format='ISO8601', utc=True)

        # Classify sentiment
        if 'sentiment_score' in df.columns:
            df['_sclass'] = np.where(
                df['sentiment_score'] > SENTIMENT_POS_THRESHOLD, 'positive',
                np.where(df['sentiment_score'] < SENTIMENT_NEG_THRESHOLD, 'negative', 'neutral'))

        # 1) Sentiment filter
        if sentiment_vals and '_sclass' in df.columns:
            df = df[df['_sclass'].isin(sentiment_vals)]

        # 2) Topic filter (regex + keywords/entities + overrides)
        if keyword_vals:
            df = _apply_topic_filter(df, keyword_vals, overrides_store or {}, tariff_category)

        post_count = len(df)

        # 3) Build figure (NO aggregation — show ALL filtered posts, ScatterGL handles perf)
        fig = _build_timeline_figure(df, crypto, stocks, colors, sizing_mode or 'fixed')

        # 4) Preserve current zoom
        if relayout_data:
            x0 = relayout_data.get('xaxis.range[0]')
            x1 = relayout_data.get('xaxis.range[1]')
            if x0 and x1:
                fig.update_layout(xaxis_range=[x0, x1])
                try:
                    x0_dt = pd.to_datetime(x0, format='ISO8601', utc=True)
                    x1_dt = pd.to_datetime(x1, format='ISO8601', utc=True)
                    _autoscale_y_axes(fig, x0_dt, x1_dt, eth_data, btc_data, sp500_data)
                except Exception:
                    pass

        return fig, f'Showing {post_count:,} posts'

    # ══════════════════════════════════════════════════════════════
    #  Callback 2 — Click post → show ALL posts for that day
    # ══════════════════════════════════════════════════════════════
    @app.callback(
        [Output('post-modal', 'style'),
         Output('modal-title', 'children'),
         Output('modal-post-date', 'children'),
         Output('modal-post-sentiment', 'children'),
         Output('modal-post-text', 'children'),
         Output('modal-clicked-date-store', 'data')],  # Store date
        [Input('timeline-chart', 'clickData'),
         Input('close-modal', 'n_clicks'),
         Input('modal-overlay', 'n_clicks'),
         Input('modal-topic-filter', 'value')],  # Removed automatic update when overrides change
        [State('posts-store', 'data'),
         State('topic-override-topic', 'value'),
         State('modal-clicked-date-store', 'data'),
         State('topic-overrides-store', 'data'),
         State('tariff-category-filter', 'value')],  # Added for tariff category filtering
        prevent_initial_call=True,
    )
    def toggle_modal(click_data, _close, _overlay, topic_filter, posts_store, override_topic, stored_date, overrides_store, tariff_category):
        ctx = dash.callback_context
        if not ctx.triggered:
            raise PreventUpdate
        trigger = ctx.triggered[0]['prop_id'].split('.')[0]
        logger.debug(f"Modal callback triggered by: {trigger}, click_data: {click_data is not None}")

        hide = {'display': 'none'}
        if trigger in ('close-modal', 'modal-overlay'):
            return hide, '', '', '', '', None  # Clear stored date when closing

        # Determine date for display
        clicked_date = None
        clicked_date_str = None
        if trigger == 'timeline-chart':
            if not click_data:
                logger.warning("Click data is None for timeline-chart")
                raise PreventUpdate
            
            if 'points' not in click_data or len(click_data['points']) == 0:
                logger.warning("Click data has no points")
                raise PreventUpdate
            
            point = click_data['points'][0]
            # Get date from x coordinate (timestamp)
            clicked_date_str = point.get('x', '')
            if not clicked_date_str:
                logger.warning(f"No x coordinate in click data. Point keys: {point.keys()}")
                raise PreventUpdate
            
            try:
                clicked_date = pd.to_datetime(clicked_date_str).date()
                logger.info(f"Successfully parsed clicked date: {clicked_date}")
            except Exception as e:
                logger.warning(f"Failed to parse date from click: {clicked_date_str}, error: {e}")
                raise PreventUpdate
        elif trigger == 'modal-topic-filter' and stored_date:
            # Use stored date when updating filter
            try:
                clicked_date = pd.to_datetime(stored_date).date()
                clicked_date_str = stored_date
            except Exception as e:
                logger.warning(f"Failed to parse stored date: {stored_date}, error: {e}")
                raise PreventUpdate
        else:
            # If it's not a chart click and not a filter, don't update
            raise PreventUpdate

        if not clicked_date or not posts_store:
            raise PreventUpdate

        # Remove duplicates from posts_store before processing
        seen_ids = set()
        unique_posts_store = []
        for p in posts_store:
            post_id = p.get('id')
            if post_id and post_id not in seen_ids:
                seen_ids.add(post_id)
                unique_posts_store.append(p)
        posts_store = unique_posts_store

        # Find ALL posts for the clicked date
        day_posts = []
        for p in posts_store:
            try:
                p_date = pd.to_datetime(p['created_at']).date()
            except Exception:
                continue
            if p_date == clicked_date:
                day_posts.append(p)

        if not day_posts:
            raise PreventUpdate

        # Filter by topic if selected
        if topic_filter and topic_filter != 'all':
            filtered_posts = []
            for p in day_posts:
                # Check if post matches topic
                post_series = pd.Series(p)
                matches = _post_matches_topic(post_series, topic_filter, overrides_store or {}, tariff_category)
                if matches:
                    filtered_posts.append(p)
            day_posts = filtered_posts

        if not day_posts:
            # If no posts after filtering, show message
            return (
                {'display': 'block'},
                f'Posts for {clicked_date.strftime("%A, %B %d, %Y")}',
                f'No posts match the selected topic filter',
                html.Span('Try selecting a different topic or "All topics"', 
                         style={'color': '#888', 'fontStyle': 'italic'}),
                html.Div('No posts to display', style={'color': '#888', 'fontStyle': 'italic'}),
                clicked_date_str,  # Store date
            )

        # Limit number of posts to prevent freezing
        MAX_POSTS_IN_MODAL = 50
        if len(day_posts) > MAX_POSTS_IN_MODAL:
            logger.warning(f"Too many posts ({len(day_posts)}), limiting to {MAX_POSTS_IN_MODAL}")
            day_posts = day_posts[:MAX_POSTS_IN_MODAL]

        # Sort by time
        day_posts.sort(key=lambda p: p.get('created_at', ''))
        n = len(day_posts)
        date_label = clicked_date.strftime('%A, %B %d, %Y')

        # Summary line
        sentiments = [p.get('sentiment_score', 0) or 0 for p in day_posts]
        pos = sum(1 for s in sentiments if s > SENTIMENT_POS_THRESHOLD)
        neg = sum(1 for s in sentiments if s < SENTIMENT_NEG_THRESHOLD)
        neu = n - pos - neg
        summary = html.Span([
            html.Span(f'{pos} positive', style={'color': colors['positive']}),
            ' · ',
            html.Span(f'{neg} negative', style={'color': colors['negative']}),
            ' · ',
            html.Span(f'{neu} neutral', style={'color': colors['neutral']}),
        ], style={'fontWeight': 'bold'})

        # Build content blocks
        blocks = []
        all_topics = ['crypto', 'tariffs', 'war', 'economy', 'china', 'russia']
        topic_labels = {
            'crypto': 'Crypto',
            'tariffs': 'Tariffs',
            'war': 'War',
            'economy': 'Economy',
            'china': 'China',
            'russia': 'Russia'
        }
        
        for i, p in enumerate(day_posts, 1):
            t = pd.to_datetime(p['created_at']).strftime('%H:%M')
            likes = int(p.get('likes', 0) or 0)
            reposts = int(p.get('reposts', 0) or 0)
            s = p.get('sentiment_score', 0) or 0

            if s > SENTIMENT_POS_THRESHOLD:
                s_col = colors['positive']
            elif s < SENTIMENT_NEG_THRESHOLD:
                s_col = colors['negative']
            else:
                s_col = colors['neutral']

            post_id = str(p.get('id', ''))
            
            # Show status for all topics (compact)
            override_statuses = []
            if overrides_store:
                for topic_name, topic_overrides in overrides_store.items():
                    action = topic_overrides.get(post_id)
                    if action == 'include':
                        override_statuses.append(f'{topic_name}: +')
                    elif action == 'exclude':
                        override_statuses.append(f'{topic_name}: -')
            
            override_status_text = ' | '.join(override_statuses) if override_statuses else ''

            # Limit post text length to prevent freezing
            post_text = str(p.get('text', ''))
            MAX_TEXT_LENGTH = 5000
            if len(post_text) > MAX_TEXT_LENGTH:
                post_text = post_text[:MAX_TEXT_LENGTH] + '... [text truncated]'

            blocks.append(html.Div([
                html.Div([
                    html.Span(f'#{i}  ', style={'color': colors['accent'], 'fontWeight': 'bold'}),
                    html.Span(f'{t}', style={'color': '#aaa'}),
                    html.Span(f'  ❤ {likes:,}', style={'color': '#e06666', 'marginLeft': '12px'}),
                    html.Span(f'  🔁 {reposts:,}', style={'color': '#66aaee', 'marginLeft': '8px'}),
                    html.Span(f'  Sentiment: {s:.3f}',
                              style={'color': s_col, 'marginLeft': '12px'}),
                    html.Span(f'  {override_status_text}' if override_status_text else '',
                              style={'color': '#999', 'marginLeft': '12px', 'fontSize': '10px', 'fontStyle': 'italic'}),
                ], style={'fontSize': '12px', 'marginBottom': '6px'}),
                html.Div(
                    style={'display': 'flex', 'gap': '8px', 'alignItems': 'center', 'marginBottom': '6px', 'flexWrap': 'wrap'},
                    children=[
                        html.Button(
                            'Add to topic',
                            id={'type': 'topic-add-simple', 'index': post_id},
                            n_clicks=0,
                            style={
                                'backgroundColor': '#00cc96',
                                'border': 'none',
                                'color': '#0f0f23',
                                'padding': '6px 12px',
                                'borderRadius': '6px',
                                'cursor': 'pointer',
                                'fontSize': '11px',
                                'fontWeight': 'bold'
                            }
                        ),
                        html.Button(
                            'Exclude from topic',
                            id={'type': 'topic-exclude-simple', 'index': post_id},
                            n_clicks=0,
                            style={
                                'backgroundColor': '#ef553b',
                                'border': 'none',
                                'color': '#0f0f23',
                                'padding': '6px 12px',
                                'borderRadius': '6px',
                                'cursor': 'pointer',
                                'fontSize': '11px',
                                'fontWeight': 'bold'
                            }
                        ),
                        html.Span('(uses topic from dropdown above)', 
                                 style={'color': '#888', 'fontSize': '10px', 'fontStyle': 'italic'}),
                    ],
                ),
                html.Div(
                    post_text,
                    style={'color': colors['text'], 'fontSize': '14px',
                           'lineHeight': '1.5', 'whiteSpace': 'pre-wrap',
                           'wordBreak': 'break-word', 'marginBottom': '12px'}
                ),
            ]))
            if i < n:
                blocks.append(html.Hr(style={'borderColor': '#2a2a4a', 'margin': '8px 0'}))

        return (
            {'display': 'block'},
            f'Posts for {date_label}',
            f'{n} post{"s" if n != 1 else ""} on this day',
            summary,
            blocks,
            clicked_date_str,  # Store date
        )

    # ══════════════════════════════════════════════════════════════
    #  Callback 3 — Topic overrides (include/exclude)
    # ══════════════════════════════════════════════════════════════
    @app.callback(
        Output('topic-overrides-store', 'data'),
        [Input({'type': 'topic-add', 'index': ALL}, 'n_clicks'),
         Input({'type': 'topic-exclude', 'index': ALL}, 'n_clicks'),
         Input({'type': 'topic-add-simple', 'index': ALL}, 'n_clicks'),
         Input({'type': 'topic-exclude-simple', 'index': ALL}, 'n_clicks')],
        [State('topic-override-topic', 'value'),
         State('topic-overrides-store', 'data')],
        prevent_initial_call=False,
    )
    def update_topic_overrides(add_clicks, exclude_clicks, add_simple_clicks, exclude_simple_clicks,
                               topic, overrides):
        ctx = dash.callback_context
        if not ctx.triggered:
            raise PreventUpdate

        trigger = ctx.triggered[0]['prop_id'].split('.')[0]
        try:
            trigger_id = json.loads(trigger)
        except Exception:
            raise PreventUpdate

        post_id = str(trigger_id.get('index', ''))
        if not post_id:
            raise PreventUpdate

        # All buttons use global dropdown for topic selection
        if not topic:
            raise PreventUpdate

        # Determine action
        if trigger_id.get('type') in ('topic-add', 'topic-add-simple'):
            action = 'include'
        elif trigger_id.get('type') in ('topic-exclude', 'topic-exclude-simple'):
            action = 'exclude'
        else:
            raise PreventUpdate

        overrides = overrides or {}
        overrides.setdefault(topic, {})[post_id] = action

        if db is not None:
            try:
                db.set_topic_override(post_id, topic, action)
                logger.info(f"Saved topic override: post {post_id}, topic {topic}, action {action}")
            except Exception as e:
                logger.warning(f"Failed to save topic override: {e}")

        return overrides

    # ══════════════════════════════════════════════════════════════
    #  Callback 4 — Update correlations by filters
    # ══════════════════════════════════════════════════════════════
    @app.callback(
        [Output('correlation-heatmap', 'figure'),
         Output('top-correlations', 'figure')],
        [Input('corr-time-window', 'value'),
         Input('corr-sentiment-filter', 'value'),
         Input('corr-topic-filter', 'value'),
         Input('corr-date-range', 'start_date'),
         Input('corr-date-range', 'end_date')],
        [State('posts-store', 'data'),
         State('topic-overrides-store', 'data')],
    )
    def update_correlations(window_hours, sent_filter, topic_vals, start_date, end_date,
                            posts_store, overrides_store):
        if not posts_store:
            empty = pd.DataFrame()
            return create_correlation_heatmap(empty), create_top_correlations(empty)

        df = pd.DataFrame(posts_store)
        # Remove duplicates by ID
        if 'id' in df.columns:
            df = df.drop_duplicates(subset=['id'], keep='first')
        df['created_at'] = pd.to_datetime(df['created_at'], format='ISO8601', utc=True)

        if start_date:
            df = df[df['created_at'] >= pd.to_datetime(start_date, utc=True)]
        if end_date:
            df = df[df['created_at'] <= pd.to_datetime(end_date, utc=True) + pd.Timedelta(days=1)]

        if sent_filter and sent_filter != 'all' and 'sentiment_score' in df.columns:
            df['_sclass'] = np.where(
                df['sentiment_score'] > SENTIMENT_POS_THRESHOLD, 'positive',
                np.where(df['sentiment_score'] < SENTIMENT_NEG_THRESHOLD, 'negative', 'neutral'))
            df = df[df['_sclass'] == sent_filter]

        if topic_vals:
            df = _apply_topic_filter(df, topic_vals, overrides_store or {})

        if df.empty:
            empty = pd.DataFrame()
            return create_correlation_heatmap(empty), create_top_correlations(empty)

        corr_rows = []
        if not crypto.empty:
            corr_rows.extend(_compute_correlations(df, crypto, 'coin_id', 'price',
                                                   float(window_hours), 'crypto'))
        if not stocks.empty:
            corr_rows.extend(_compute_correlations(df, stocks, 'index_symbol', 'close',
                                                   float(window_hours), 'stock'))

        corr_df = pd.DataFrame(corr_rows) if corr_rows else pd.DataFrame()
        return create_correlation_heatmap(corr_df), create_top_correlations(corr_df)

    # ══════════════════════════════════════════════════════════════
    #  Callback 5 — Update post dropdown options with search
    # ══════════════════════════════════════════════════════════════
    @app.callback(
        [Output('corr-post-select', 'options'),
         Output('post-search-input', 'value')],
        [Input('posts-store', 'data'),
         Input('post-search-input', 'value'),
         Input('post-search-clear', 'n_clicks')],
    )
    def update_post_options(posts_store, search_query, clear_clicks):
        ctx = dash.callback_context
        if not ctx.triggered:
            raise PreventUpdate
        
        trigger_id = ctx.triggered[0]['prop_id']
        
        # If Clear button is pressed, clear search
        if 'post-search-clear' in trigger_id:
            if not posts_store:
                return [], ''
            df = pd.DataFrame(posts_store)
            if df.empty:
                return [], ''
            if 'id' in df.columns:
                df = df.drop_duplicates(subset=['id'], keep='first')
            if 'created_at' in df.columns:
                df['created_at'] = pd.to_datetime(df['created_at'], format='ISO8601', utc=True, errors='coerce')
            return _build_post_options(df, search_query=''), ''
        
        # Normal update with search
        if not posts_store:
            return [], search_query or ''
        
        df = pd.DataFrame(posts_store)
        if df.empty:
            return [], search_query or ''
        
        # Remove duplicates by ID
        if 'id' in df.columns:
            df = df.drop_duplicates(subset=['id'], keep='first')
        
        # Convert created_at back to datetime
        if 'created_at' in df.columns:
            df['created_at'] = pd.to_datetime(df['created_at'], format='ISO8601', utc=True, errors='coerce')
        
        # Filter by search query
        options = _build_post_options(df, search_query=search_query or '')
        
        return options, search_query or ''

    # ══════════════════════════════════════════════════════════════
    #  Callback 6 — Single post impact chart
    # ══════════════════════════════════════════════════════════════
    @app.callback(
        Output('post-impact-chart', 'figure'),
        [Input('corr-post-select', 'value'),
         Input('corr-time-window', 'value')],
        [State('posts-store', 'data')],
    )
    def update_post_impact(post_id, window_hours, posts_store):
        fig = go.Figure()
        if not post_id or not posts_store:
            fig.add_annotation(text="Select a post to see asset impact",
                               xref="paper", yref="paper", x=0.5, y=0.5,
                               showarrow=False, font=dict(size=16, color='gray'))
            fig.update_layout(template='plotly_dark', height=350,
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            return fig

        df = pd.DataFrame(posts_store)
        # Remove duplicates by ID
        if 'id' in df.columns:
            df = df.drop_duplicates(subset=['id'], keep='first')
        
        # Convert created_at back to datetime
        if 'created_at' in df.columns:
            df['created_at'] = pd.to_datetime(df['created_at'], format='ISO8601', utc=True)
        
        # Find post by ID (try different comparison methods)
        row = df[df['id'].astype(str) == str(post_id)]
        if row.empty:
            # Try to find by numeric ID
            try:
                row = df[df['id'] == int(post_id)]
            except (ValueError, TypeError):
                pass
        
        if row.empty:
            fig.add_annotation(text=f"Post {post_id} not found",
                               xref="paper", yref="paper", x=0.5, y=0.5,
                               showarrow=False, font=dict(size=16, color='gray'))
            fig.update_layout(template='plotly_dark', height=350,
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            return fig
        
        post = row.iloc[0]
        
        # Check that all required fields are present
        required_fields = ['id', 'created_at', 'sentiment_score']
        if not all(field in post.index for field in required_fields):
            missing = [f for f in required_fields if f not in post.index]
            fig.add_annotation(text=f"Post missing fields: {', '.join(missing)}",
                               xref="paper", yref="paper", x=0.5, y=0.5,
                               showarrow=False, font=dict(size=16, color='gray'))
            fig.update_layout(template='plotly_dark', height=350,
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            return fig
        
        # Use crypto and stocks from closure
        impacts = []
        try:
            if not crypto.empty:
                impacts.extend(_post_impact(post, crypto, 'coin_id', 'price', float(window_hours)))
            if not stocks.empty:
                impacts.extend(_post_impact(post, stocks, 'index_symbol', 'close', float(window_hours)))
        except Exception as e:
            logger.error(f"Error calculating post impact: {e}")
            fig.add_annotation(text=f"Error calculating impact: {str(e)}",
                               xref="paper", yref="paper", x=0.5, y=0.5,
                               showarrow=False, font=dict(size=16, color='gray'))
            fig.update_layout(template='plotly_dark', height=350,
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            return fig

        if not impacts:
            fig.add_annotation(text="No price data for selected window",
                               xref="paper", yref="paper", x=0.5, y=0.5,
                               showarrow=False, font=dict(size=16, color='gray'))
            fig.update_layout(template='plotly_dark', height=350,
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            return fig

        impact_df = pd.DataFrame(impacts).sort_values('pct_change')
        colors = ['#00cc96' if x > 0 else '#ef553b' for x in impact_df['pct_change']]
        fig.add_trace(go.Bar(
            x=impact_df['pct_change'], y=impact_df['asset'],
            orientation='h', marker_color=colors
        ))
        fig.update_layout(
            template='plotly_dark', height=max(350, len(impact_df) * 24),
            xaxis_title='Price change (%)', yaxis_title='Asset',
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            showlegend=False,
        )
        return fig

    # ══════════════════════════════════════════════════════════════
    #  Callback 7 — Post price timeline chart
    # ══════════════════════════════════════════════════════════════
    @app.callback(
        Output('post-price-timeline-chart', 'figure'),
        [Input('corr-post-select', 'value'),
         Input('post-timeline-window', 'value')],
        [State('posts-store', 'data')],
    )
    def update_post_price_timeline(post_id, timeline_window, posts_store):
        fig = go.Figure()
        
        if not post_id or not posts_store:
            fig.add_annotation(text="Select a post to see price timeline",
                               xref="paper", yref="paper", x=0.5, y=0.5,
                               showarrow=False, font=dict(size=16, color='gray'))
            fig.update_layout(template='plotly_dark', height=400,
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            return fig
        
        if timeline_window is None:
            timeline_window = 24
        
        df = pd.DataFrame(posts_store)
        if 'id' in df.columns:
            df = df.drop_duplicates(subset=['id'], keep='first')
        
        if 'created_at' in df.columns:
            df['created_at'] = pd.to_datetime(df['created_at'], format='ISO8601', utc=True, errors='coerce')
        
        # Find post by ID
        row = df[df['id'].astype(str) == str(post_id)]
        if row.empty:
            try:
                row = df[df['id'] == int(post_id)]
            except (ValueError, TypeError):
                pass
        
        if row.empty:
            fig.add_annotation(text=f"Post {post_id} not found",
                               xref="paper", yref="paper", x=0.5, y=0.5,
                               showarrow=False, font=dict(size=16, color='gray'))
            fig.update_layout(template='plotly_dark', height=400,
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            return fig
        
        post = row.iloc[0]
        
        # Get timeline data for cryptocurrencies
        timeline_data = {}
        try:
            if not crypto.empty:
                crypto_timeline = _get_post_price_timeline(post, crypto, 'coin_id', 'price', float(timeline_window))
                timeline_data.update(crypto_timeline)
            
            if not stocks.empty:
                stocks_timeline = _get_post_price_timeline(post, stocks, 'index_symbol', 'close', float(timeline_window))
                timeline_data.update(stocks_timeline)
        except Exception as e:
            logger.error(f"Error getting price timeline: {e}")
            fig.add_annotation(text=f"Error getting timeline: {str(e)}",
                               xref="paper", yref="paper", x=0.5, y=0.5,
                               showarrow=False, font=dict(size=16, color='gray'))
            fig.update_layout(template='plotly_dark', height=400,
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            return fig
        
        if not timeline_data:
            fig.add_annotation(text="No price data available for timeline",
                               xref="paper", yref="paper", x=0.5, y=0.5,
                               showarrow=False, font=dict(size=16, color='gray'))
            fig.update_layout(template='plotly_dark', height=400,
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            return fig
        
        # Create chart for each asset
        colors_list = px.colors.qualitative.Set3
        color_idx = 0
        
        for asset_id, timeline in timeline_data.items():
            if not timeline:
                continue
            
            # Sort by hours
            timeline_sorted = sorted(timeline, key=lambda x: x['hours'])
            hours = [t['hours'] for t in timeline_sorted]
            pct_changes = [t['pct_change'] for t in timeline_sorted]
            
            color = colors_list[color_idx % len(colors_list)]
            color_idx += 1
            
            fig.add_trace(go.Scatter(
                x=hours,
                y=pct_changes,
                mode='lines+markers',
                name=asset_id,
                line=dict(color=color, width=2),
                marker=dict(size=4),
                hovertemplate='<b>%{fullData.name}</b><br>' +
                              'Hours after post: %{x:.2f}<br>' +
                              'Price change: %{y:.2f}%<extra></extra>',
            ))
        
        # Add vertical line at 0 hours (publication moment)
        fig.add_vline(x=0, line_dash="dash", line_color="gray", 
                     annotation_text="Post published", annotation_position="top")
        
        # Add horizontal line at 0% change
        fig.add_hline(y=0, line_dash="dot", line_color="white", opacity=0.3)
        
        fig.update_layout(
            template='plotly_dark',
            height=500,
            xaxis_title='Hours after post publication',
            yaxis_title='Price change (%)',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            hovermode='closest',
            legend=dict(
                orientation="v",
                yanchor="top",
                y=1,
                xanchor="left",
                x=1.02,
                bgcolor='rgba(0,0,0,0)',
            ),
        )
        
        return fig

    logger.info("Dashboard created successfully")
    return app


# ═══════════════════════════════════════════════════════════════════
#                        CHART BUILDERS
# ═══════════════════════════════════════════════════════════════════

def _build_timeline_figure(posts: pd.DataFrame, crypto: pd.DataFrame,
                           stocks: pd.DataFrame, colors: dict,
                           sizing_mode: str = 'fixed') -> go.Figure:
    """Build timeline chart. ScatterGL for posts (GPU). Sentiment axis fixed [-1,1]."""
    fig = go.Figure()

    # --- ETH ---
    if not crypto.empty:
        eth = crypto[crypto['coin_id'] == 'ethereum'].copy()
        if not eth.empty:
            eth = eth.sort_values('timestamp').reset_index(drop=True)
            eth['pct_change'] = eth['price'].pct_change() * 100
            eth['pct_change'] = eth['pct_change'].fillna(0).round(2)
            fig.add_trace(go.Scattergl(
                x=eth['timestamp'], y=eth['price'],
                name='ETH (USD)',
                line=dict(color=colors.get('eth_color', '#627eea'), width=2.5),
                yaxis='y',
                customdata=eth['pct_change'].values,
                hovertemplate=(
                    'ETH: $%{y:,.2f}<br>'
                    'Change: %{customdata:+.2f}%<br>'
                    '%{x|%d %b %Y, %H:%M}<extra></extra>'
                ),
            ))
            _add_price_timestamps(fig, eth['timestamp'], eth['price'],
                                  colors.get('eth_color', '#627eea'), 'y',
                                  prefix='$', decimals=2, ay_offset=-18)

    # --- BTC ---
    if not crypto.empty:
        btc = crypto[crypto['coin_id'] == 'bitcoin'].copy()
        if not btc.empty:
            btc = btc.sort_values('timestamp').reset_index(drop=True)
            btc['pct_change'] = btc['price'].pct_change() * 100
            btc['pct_change'] = btc['pct_change'].fillna(0).round(2)
            fig.add_trace(go.Scattergl(
                x=btc['timestamp'], y=btc['price'],
                name='BTC (USD)',
                line=dict(color=colors.get('btc_color', '#f2a900'), width=2, dash='dot'),
                yaxis='y2',
                customdata=btc['pct_change'].values,
                hovertemplate=(
                    'BTC: $%{y:,.0f}<br>'
                    'Change: %{customdata:+.2f}%<br>'
                    '%{x|%d %b %Y, %H:%M}<extra></extra>'
                ),
            ))
            _add_price_timestamps(fig, btc['timestamp'], btc['price'],
                                  colors.get('btc_color', '#f2a900'), 'y2',
                                  prefix='$', decimals=0, ay_offset=-28)

    # --- S&P 500 ---
    if not stocks.empty:
        sp500 = stocks[stocks['index_symbol'] == '^GSPC'].copy()
        if not sp500.empty:
            sp500 = sp500.sort_values('timestamp').reset_index(drop=True)
            sp500['pct_change'] = sp500['close'].pct_change() * 100
            sp500['pct_change'] = sp500['pct_change'].fillna(0).round(2)
            fig.add_trace(go.Scattergl(
                x=sp500['timestamp'], y=sp500['close'],
                name='S&P 500',
                line=dict(color=colors.get('sp500_color', '#00cc96'), width=1.5, dash='dash'),
                yaxis='y3',
                customdata=sp500['pct_change'].values,
                hovertemplate=(
                    'S&P 500: %{y:,.0f}<br>'
                    'Change: %{customdata:+.2f}%<br>'
                    '%{x|%d %b %Y, %H:%M}<extra></extra>'
                ),
            ))
            _add_price_timestamps(fig, sp500['timestamp'], sp500['close'],
                                  colors.get('sp500_color', '#00cc96'), 'y3',
                                  prefix='', decimals=0, ay_offset=22)

    # --- Posts (ScatterGL, GPU) ---
    if not posts.empty and 'created_at' in posts.columns and 'sentiment_score' in posts.columns:
        post_colors = posts['sentiment_score'].apply(
            lambda x: '#00cc96' if x and x > SENTIMENT_POS_THRESHOLD else
            '#ef553b' if x and x < SENTIMENT_NEG_THRESHOLD else '#636efa')

        # ── Marker sizes ──
        if sizing_mode == 'likes' and 'likes' in posts.columns:
            sizes = _compute_marker_sizes(posts['likes'])
        elif sizing_mode == 'reposts' and 'reposts' in posts.columns:
            sizes = _compute_marker_sizes(posts['reposts'])
        else:
            sizes = 6

        # Hover text: truncated + likes + reposts
        def _hover_line(r):
            txt = _wrap_hover_text(r['text'])
            likes = int(r.get('likes', 0) or 0)
            reposts = int(r.get('reposts', 0) or 0)
            meta = f'<br>❤ {likes:,}  🔁 {reposts:,}'
            return txt + meta
        hover_texts = posts.apply(_hover_line, axis=1)

        fig.add_trace(go.Scattergl(
            x=posts['created_at'],
            y=posts['sentiment_score'],
            mode='markers',
            name='Posts (sentiment)',
            marker=dict(size=sizes, color=post_colors, opacity=0.7,
                        line=dict(width=0.5, color='white')),
            text=hover_texts,
            customdata=posts['text'].fillna('').values,
            hovertemplate='%{text}<br>Sentiment: %{y:.3f}<br>%{x|%d %b %Y, %H:%M}<extra></extra>',
            yaxis='y4',
        ))

    # ── Layout ──
    fig.update_layout(
        template='plotly_dark',
        height=700,
        hovermode='closest',
        hoverlabel=dict(bgcolor='#1a1a2e', font_color='#e0e0e0', font_size=12, namelength=-1),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',

        xaxis=dict(
            title='Date',
            rangeslider=dict(visible=True, thickness=0.05),
            rangeselector=dict(
                buttons=[
                    dict(count=7, label="1W", step="day", stepmode="backward"),
                    dict(count=1, label="1M", step="month", stepmode="backward"),
                    dict(count=3, label="3M", step="month", stepmode="backward"),
                    dict(count=6, label="6M", step="month", stepmode="backward"),
                    dict(label="All", step="all"),
                ],
                bgcolor='#1a1a2e', activecolor='#00d4ff',
                font=dict(color='#e0e0e0'), x=0, y=1.12,
            ),
            type='date',
            range=[DATE_MIN, DATE_MAX],
            minallowed=DATE_MIN, maxallowed=DATE_MAX,
        ),

        yaxis=dict(
            title=dict(text='ETH (USD)', font=dict(color='#627eea')),
            tickfont=dict(color='#627eea'), tickformat='$,.0f',
            side='left', showgrid=False, autorange=True, fixedrange=False,
        ),
        yaxis2=dict(
            title=dict(text='BTC (USD)', font=dict(color='#f2a900')),
            tickfont=dict(color='#f2a900'), tickformat='$,.0f',
            side='right', overlaying='y', showgrid=False, autorange=True, fixedrange=False,
        ),
        yaxis3=dict(
            title=dict(text='S&P 500', font=dict(color='#00cc96')),
            tickfont=dict(color='#00cc96'), tickformat=',.0f',
            side='right', overlaying='y', position=0.95,
            showgrid=False, anchor='free', autorange=True, fixedrange=False,
        ),
        # Sentiment axis: ALWAYS fixed [-1, 1]
        yaxis4=dict(
            title=dict(text='Sentiment', font=dict(color='#636efa')),
            tickfont=dict(color='#636efa'),
            side='left', overlaying='y', position=0.05,
            showgrid=False, anchor='free',
            range=[-1, 1], fixedrange=True,
        ),

        legend=dict(orientation='h', yanchor='bottom', y=1.15,
                    xanchor='center', x=0.5, font=dict(size=11)),
        margin=dict(l=80, r=80, t=80, b=40),
    )
    return fig


def _autoscale_y_axes(fig, x0, x1, eth_data, btc_data, sp500_data):
    """Auto-scale price Y-axes to visible data. Sentiment is NEVER touched."""
    PAD = 0.05

    def _rng(ts_col, val_col):
        mask = (ts_col >= x0) & (ts_col <= x1)
        vals = val_col[mask]
        if vals.empty:
            return None
        lo, hi = float(vals.min()), float(vals.max())
        d = (hi - lo) * PAD if hi > lo else max(abs(hi), 1) * PAD
        return [lo - d, hi + d]

    if eth_data is not None and not eth_data.empty:
        r = _rng(eth_data['timestamp'], eth_data['price'])
        if r:
            fig.layout.yaxis.range = r
            fig.layout.yaxis.autorange = False
    if btc_data is not None and not btc_data.empty:
        r = _rng(btc_data['timestamp'], btc_data['price'])
        if r:
            fig.layout.yaxis2.range = r
            fig.layout.yaxis2.autorange = False
    if sp500_data is not None and not sp500_data.empty:
        r = _rng(sp500_data['timestamp'], sp500_data['close'])
        if r:
            fig.layout.yaxis3.range = r
            fig.layout.yaxis3.autorange = False


def _add_price_timestamps(fig, timestamps, prices, color, yref,
                          prefix='$', decimals=0, ay_offset=-20):
    """Add date+price annotations at ~monthly intervals."""
    if len(timestamps) == 0:
        return
    df = pd.DataFrame({'timestamp': timestamps.values, 'price': prices.values})
    df['ym'] = df['timestamp'].dt.strftime('%Y-%m')
    monthly = df.groupby('ym').first().reset_index()
    for _, row in monthly.iterrows():
        ts, price = row['timestamp'], row['price']
        price_str = f"{prefix}{price:,.{decimals}f}"
        date_str = pd.Timestamp(ts).strftime('%d %b')
        fig.add_annotation(
            x=ts, y=price,
            text=f"{date_str}: {price_str}",
            showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=color,
            ax=0, ay=ay_offset,
            font=dict(size=8, color='#e0e0e0'),
            bgcolor='rgba(26,26,46,0.9)', borderpad=2, yref=yref, opacity=0.95,
        )


# ═══════════════════════════════════════════════════════════════
#                    OTHER CHARTS
# ═══════════════════════════════════════════════════════════════

def create_correlation_heatmap(correlations: pd.DataFrame) -> go.Figure:
    if correlations.empty:
        fig = go.Figure()
        fig.add_annotation(text="No correlation data available",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(size=20, color="gray"))
        fig.update_layout(template='plotly_dark', height=500,
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        return fig
    if 'time_window' in correlations.columns and 'asset' in correlations.columns:
        pivot = correlations.pivot_table(values='correlation', index='asset',
                                         columns='time_window', aggfunc='mean')
        if len(pivot) > 20:
            pivot = pivot.loc[pivot.abs().max(axis=1).nlargest(20).index]
        def _fmt_window(v):
            try:
                v = float(v)
            except Exception:
                return str(v)
            return f"{v:g}h"
        fig = go.Figure(data=go.Heatmap(
            z=pivot.values, x=[_fmt_window(c) for c in pivot.columns], y=pivot.index,
            colorscale='RdBu', zmid=0, text=np.round(pivot.values, 3),
            texttemplate='%{text}', textfont=dict(size=10, color='#e0e0e0'),
            colorbar=dict(title='Correlation')))
        fig.update_layout(template='plotly_dark', height=max(500, len(pivot)*30),
                          xaxis_title='Time Window', yaxis_title='Asset',
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    else:
        fig = px.bar(correlations.head(20), x='asset', y='correlation',
                     color='correlation', color_continuous_scale='RdBu',
                     color_continuous_midpoint=0, template='plotly_dark')
        fig.update_layout(height=500, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig


def create_sentiment_distribution(posts: pd.DataFrame) -> go.Figure:
    if posts.empty or 'sentiment_score' not in posts.columns:
        fig = go.Figure()
        fig.add_annotation(text="No sentiment data available",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(size=16, color='gray'))
        fig.update_layout(template='plotly_dark', height=400,
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        return fig
    scores = posts['sentiment_score'].dropna()
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=scores, nbinsx=40, marker_color='#636efa',
                               opacity=0.8, name='Distribution'))
    fig.update_layout(template='plotly_dark', height=400,
                      xaxis_title='Sentiment Score', yaxis_title='Number of Posts',
                      showlegend=False,
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    fig.add_vline(x=0, line_dash="dash", line_color="gray", annotation_text="Neutral")
    mean_val = scores.mean()
    fig.add_vline(x=mean_val, line_dash="dot", line_color="#00d4ff",
                  annotation_text=f"Mean: {mean_val:.3f}")
    return fig


def create_top_correlations(correlations: pd.DataFrame, top_n: int = 15) -> go.Figure:
    if correlations.empty:
        fig = go.Figure()
        fig.add_annotation(text="No correlation data available",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(size=16, color='gray'))
        fig.update_layout(template='plotly_dark', height=400,
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        return fig
    sc = correlations.copy()
    sc['abs_corr'] = sc['correlation'].abs()
    top = sc.nlargest(top_n, 'abs_corr')
    bar_colors = ['#00cc96' if x > 0 else '#ef553b' for x in top['correlation']]
    labels = []
    for _, row in top.iterrows():
        tw = row.get('time_window', 'N/A')
        if tw and not pd.isna(tw):
            try:
                tw_str = f"{float(tw):g}h"
            except Exception:
                tw_str = "N/A"
        else:
            tw_str = "N/A"
        labels.append(f"{row['asset']} ({tw_str})")
    fig = go.Figure(data=[go.Bar(x=top['correlation'], y=labels,
                                  orientation='h', marker_color=bar_colors)])
    fig.update_layout(template='plotly_dark', height=400,
                      xaxis_title='Correlation', yaxis_title='Asset (Time Window)',
                      showlegend=False,
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig
