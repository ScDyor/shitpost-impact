#!/usr/bin/env python3
"""
Lightweight entry point for the Trump Posts Analysis dashboard.

This script does NOT collect new data and does NOT run heavy NLP pipelines.
It only starts the interactive dashboard on top of an existing SQLite dataset.

Intended use:
- Production server (Ubuntu)
- Local read-only exploration by other users
"""

import argparse
import logging
import os
import sys

from src.storage.database import Database
from src.visualization.dashboard import create_dashboard


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _get_base_dir() -> str:
    """
    Returns the base directory for locating bundled data.

    Works both:
    - When running from source
    - When running as a PyInstaller one-file binary (uses sys._MEIPASS)
    """
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        # PyInstaller one-file / one-dir
        return getattr(sys, "_MEIPASS")  # type: ignore[attr-defined]
    return os.path.dirname(os.path.abspath(__file__))


def _resolve_db_path(cli_db: str | None) -> str:
    """
    Resolve SQLite database path with the following priority:
    1) --db CLI argument
    2) TRUMP_DB_PATH environment variable
    3) data/trump_posts.db relative to project/bundle root
    """
    if cli_db:
        return cli_db

    env_db = os.getenv("TRUMP_DB_PATH")
    if env_db:
        return env_db

    base_dir = _get_base_dir()
    return os.path.join(base_dir, "data", "trump_posts.db")


def main() -> None:
    """
    Start Dash dashboard using an existing precomputed dataset.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Start the Trump Posts Analysis dashboard using an existing "
            "SQLite database (no data collection or NLP)."
        )
    )
    parser.add_argument(
        "--host",
        default=os.getenv("DASH_HOST", "127.0.0.1"),
        help="Host interface to bind (default: 127.0.0.1, use 0.0.0.0 on servers)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("DASH_PORT", "8050")),
        help="Port to listen on (default: 8050)",
    )
    parser.add_argument(
        "--db",
        dest="db_path",
        default=None,
        help="Path to existing SQLite database (overrides TRUMP_DB_PATH and default path)",
    )

    args = parser.parse_args()

    db_path = _resolve_db_path(args.db_path)

    if not os.path.exists(db_path):
        logger.error("Database file not found: %s", db_path)
        logger.error(
            "Make sure you have a precomputed dataset (trump_posts.db) "
            "and that TRUMP_DB_PATH/--db points to it."
        )
        sys.exit(1)

    logger.info("Using database: %s", db_path)
    db = Database(db_path)

    # Load precomputed data
    logger.info("Loading posts with NLP results...")
    posts = db.get_posts_with_nlp()
    if not posts:
        logger.warning(
            "Database contains no posts with NLP results. "
            "The dashboard will be limited. Make sure NLP analysis was run beforehand."
        )

    logger.info("Loading cryptocurrency data...")
    crypto = db.get_crypto_data()

    logger.info("Loading stock index data...")
    stocks = db.get_stock_data()

    logger.info("Loading correlations...")
    correlations = db.get_all_correlations()

    logger.info("Creating dashboard app...")
    app = create_dashboard(posts, crypto, stocks, correlations, db=db)

    logger.info(
        "Starting dashboard on http://%s:%s (read-only, no data collection)...",
        args.host,
        args.port,
    )
    # Dash 4+: use app.run instead of deprecated app.run_server
    app.run(
        host=args.host,
        port=args.port,
        debug=False,
    )


if __name__ == "__main__":
    main()


