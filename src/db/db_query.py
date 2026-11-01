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


def fetch_population_raw_stats(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Fetch raw statistics summed over all seats of population games."""
    query = """
        SELECT
            COUNT(*) AS total_rounds,
            CAST(SUM(CAST(s.did_call AS INTEGER)) AS BIGINT) AS total_calls,
            CAST(SUM(CAST(s.did_riichi AS INTEGER)) AS BIGINT) AS total_riichis,
            CAST(SUM(CAST(s.is_win AS INTEGER)) AS BIGINT) AS total_wins,
            CAST(SUM(s.win_score) AS BIGINT) AS total_win_score,
            CAST(SUM(CAST(s.is_deal_in AS INTEGER)) AS BIGINT) AS total_deal_ins,
            CAST(SUM(s.deal_in_score) AS BIGINT) AS total_deal_in_score
        FROM population_games g
        JOIN round_player_stats s ON g.game_id = s.game_id
    """

    return conn.execute(query).fetchdf()


def fetch_target_game_raw_stats(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Fetch raw statistics of each game for target players."""
    query = """
        SELECT
            s.player_name,
            s.game_id,
            COUNT(*) AS total_rounds,
            CAST(SUM(CAST(s.did_call AS INTEGER)) AS INTEGER) AS total_calls,
            CAST(SUM(CAST(s.did_riichi AS INTEGER)) AS INTEGER) AS total_riichis,
            CAST(SUM(CAST(s.is_win AS INTEGER)) AS INTEGER) AS total_wins,
            CAST(SUM(s.win_score) AS INTEGER) AS total_win_score,
            CAST(SUM(CAST(s.is_deal_in AS INTEGER)) AS INTEGER) AS total_deal_ins,
            CAST(SUM(s.deal_in_score) AS INTEGER) AS total_deal_in_score
        FROM targets t
        JOIN round_player_stats s ON t.player_name = s.player_name
        GROUP BY s.player_name, s.game_id
        ORDER BY s.player_name, s.game_id
    """

    return conn.execute(query).fetchdf()


def fetch_target_game_results(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Fetch the rank and final score of each game for target players."""
    query = """
        SELECT
            r.player_name,
            r.game_id,
            r.rank,
            r.final_score
        FROM targets t
        JOIN game_results r ON t.player_name = r.player_name
        ORDER BY r.player_name, r.game_id
    """

    return conn.execute(query).fetchdf()


def fetch_target_opponent_counts(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Fetch the opponent seat counts of target players, including those of other target players."""
    query = """
        SELECT
            COUNT(*) AS total_opponent_seats,
            COUNT(o.player_name) AS target_opponent_seats
        FROM targets t
        JOIN game_results r ON t.player_name = r.player_name
        JOIN game_results s ON r.game_id = s.game_id AND r.player_name != s.player_name
        LEFT JOIN targets o ON s.player_name = o.player_name
    """

    return conn.execute(query).fetchdf()


def fetch_game_ids(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Fetch the IDs of all games."""
    query = """
        SELECT
            game_id
        FROM games
        ORDER BY game_id
    """

    return conn.execute(query).fetchdf()


def fetch_target_game_seats(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Fetch the games and seats of target personas."""
    query = """
        SELECT
            r.player_name,
            r.game_id,
            r.seat_index
        FROM targets t
        JOIN game_results r ON t.player_name = r.player_name
        ORDER BY r.player_name, r.game_id
    """

    return conn.execute(query).fetchdf()


def fetch_cluster_strength(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Fetch the absolute strength of each cluster."""
    query = """
        SELECT 
            c.cluster_id,
            COUNT(DISTINCT c.player_name) AS total_players,
            COUNT(r.game_id) AS total_games_played,
            AVG(r.rank) AS avg_rank,
            AVG(r.final_score) AS avg_score
        FROM clusters c
        JOIN game_results r ON c.player_name = r.player_name
        GROUP BY c.cluster_id
        ORDER BY c.cluster_id
    """

    return conn.execute(query).fetchdf()


def fetch_cluster_ranks_scores(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Fetch all raw ranks and final scores for players in each cluster."""
    query = """
        SELECT 
            c.cluster_id,
            c.player_name,
            r.rank,
            r.final_score
        FROM clusters c
        JOIN game_results r ON c.player_name = r.player_name
    """

    return conn.execute(query).fetchdf()


def fetch_cluster_matchups(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Fetch the matchup between different clusters."""
    query = """
        SELECT 
            target_cluster,
            opponent_cluster,
            AVG(rank) AS avg_rank_vs_opponent,
            AVG(final_score) AS avg_score_vs_opponent,
            COUNT(*) AS matchup_games_count
        FROM (
            SELECT DISTINCT
                c1.cluster_id AS target_cluster,
                c2.cluster_id AS opponent_cluster,
                r1.game_id,
                r1.player_name,
                r1.rank,
                r1.final_score
            FROM clusters c1
            JOIN game_results r1 ON c1.player_name = r1.player_name
            JOIN game_results r2 ON r1.game_id = r2.game_id AND r1.player_name != r2.player_name
            JOIN clusters c2 ON r2.player_name = c2.player_name
        )
        GROUP BY target_cluster, opponent_cluster
        ORDER BY target_cluster, opponent_cluster
    """

    return conn.execute(query).fetchdf()
