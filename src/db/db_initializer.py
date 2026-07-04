import logging

import duckdb

import src.config as config
import src.utils as utils


def init_db(db_path: str) -> None:
    """Initialize DuckDB database schema."""
    # Database connection establishment.
    with duckdb.connect(db_path) as conn:

        # 1. games table creation.
        # Metadata recording for each game.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS games (
                game_id VARCHAR PRIMARY KEY,
                game_type INTEGER,
                played_at TIMESTAMP
            );
            """)

        # 2. game_results table creation.
        # Final results recording for each player in each game.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS game_results (
                game_id VARCHAR,
                player_name VARCHAR,
                is_ai BOOLEAN DEFAULT FALSE,
                seat_index INTEGER,
                final_score INTEGER,
                rank INTEGER,
                PRIMARY KEY (game_id, player_name)
            );
            """)

        # 3. round_player_stats table creation.
        # Detailed statistics recording for each player in each round of each game.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS round_player_stats (
                game_id VARCHAR,
                round_index INTEGER,
                player_name VARCHAR,
                is_ai BOOLEAN DEFAULT FALSE,
                did_call BOOLEAN,
                did_riichi BOOLEAN,
                is_win BOOLEAN,
                win_score INTEGER,
                is_deal_in BOOLEAN,
                deal_in_score INTEGER,
                PRIMARY KEY (game_id, round_index, player_name)
            );
            """)

    logging.info("Successfully initialized DuckDB database at: %s", db_path)


if __name__ == "__main__":
    # Logging configuration initialization.
    utils.setup_logging()

    # Database directory creation.
    config.DB_DIR.mkdir(parents=True, exist_ok=True)

    # Database schema initialization execution.
    init_db(str(config.MAHJONG_DB_PATH))
