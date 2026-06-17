import duckdb
import pandas as pd


def fetch_player_raw_stats(conn: duckdb.DuckDBPyConnection, is_ai: bool = False) -> pd.DataFrame:
    """Fetch raw statistics for players."""
    query = """
        SELECT 
            player_name,
            COUNT(*) AS total_rounds,
            CAST(SUM(CAST(did_call AS INTEGER)) AS INTEGER) AS total_calls,
            CAST(SUM(CAST(did_riichi AS INTEGER)) AS INTEGER) AS total_riichis,
            CAST(SUM(CAST(is_win AS INTEGER)) AS INTEGER) AS total_wins,
            CAST(SUM(win_score) AS INTEGER) AS total_win_score,
            CAST(SUM(CAST(is_deal_in AS INTEGER)) AS INTEGER) AS total_deal_ins,
            CAST(SUM(deal_in_score) AS INTEGER) AS total_deal_in_score
        FROM round_player_stats
        WHERE is_ai = ?
        GROUP BY player_name
        ORDER BY player_name DESC
    """

    return conn.execute(query, [is_ai]).fetchdf()
