import argparse
import gzip
import json
import logging
import multiprocessing as mp
from pathlib import Path

import duckdb
import pandas as pd
from tqdm.rich import tqdm

import src.config as config
from src.db.data_ingestor import extract_round_events, extract_round_terminal, parse_ranks
from src.db.db_initializer import init_db
import src.utils as utils


def _parse_chunk(chunk_path: Path) -> tuple[list[tuple], list[tuple]]:
    """Parse the results and round statistics of each seat in a chunk."""
    result_rows = []
    stat_rows = []

    with gzip.open(chunk_path, "rt", encoding="utf-8") as f:
        for line in f:
            game = json.loads(line)
            game_index = game["game_index"]

            # Extract round features.
            for round_index, round_data in enumerate(game["rounds"]):
                did_call, did_riichi = extract_round_events(round_data.get("publicObservation", {}).get("events", []))
                is_win, win_score, is_deal_in, deal_in_score = extract_round_terminal(round_data.get("roundTerminal", {}).get("wins", []))
                stat_rows += [
                    (game_index, round_index, i, did_call[i], did_riichi[i], is_win[i], win_score[i], is_deal_in[i], deal_in_score[i])
                    for i in range(4)
                ]

            # Extract final game results.
            final_scores = game["rounds"][-1]["roundTerminal"]["finalScore"]["tens"]
            ranks = parse_ranks(final_scores)
            result_rows += [(game_index, i, final_scores[i], ranks[i]) for i in range(4)]

    return result_rows, stat_rows


def _get_seat_players(target: str, method: str, df_schedule: pd.DataFrame) -> pd.DataFrame:
    """Get the player names of the measured seats of each game."""
    match_name = target if target == "base_opponent" else f"{target}_{method}"

    # Measure only the seat of each agent in the base opponent match.
    if target == "base_opponent":
        df = pd.DataFrame({"game_index": df_schedule["game_index"], "seat_index": df_schedule["measured_seat"], "agent": df_schedule["agent"]})

    else:
        df = df_schedule.melt(id_vars="game_index", value_vars=[f"agent_{seat_index}" for seat_index in range(4)], value_name="agent")
        df["seat_index"] = df["variable"].str[-1].astype(int)

    df["player_name"] = match_name + ":" + df["agent"]
    df["game_id"] = match_name + "_" + df["game_index"].astype(str)

    return df.loc[:, ["game_index", "seat_index", "game_id", "player_name"]]


def _insert_batch(conn: duckdb.DuckDBPyConnection, df_players: pd.DataFrame, result_rows: list[tuple], stat_rows: list[tuple]) -> None:
    """Insert batched data of the measured seats into DuckDB."""
    df_results = pd.DataFrame(result_rows, columns=pd.Index(["game_index", "seat_index", "final_score", "rank"])).merge(
        df_players, on=["game_index", "seat_index"]
    )
    df_stats = pd.DataFrame(
        stat_rows,
        columns=pd.Index(["game_index", "round_index", "seat_index", "did_call", "did_riichi", "is_win", "win_score", "is_deal_in", "deal_in_score"]),
    ).merge(df_players, on=["game_index", "seat_index"])
    df_results["is_ai"] = True
    df_stats["is_ai"] = True
    df_games = df_results.loc[:, ["game_id"]].drop_duplicates().assign(game_type=None, played_at=None)

    conn.execute("INSERT OR IGNORE INTO games SELECT game_id, game_type, played_at FROM df_games")
    conn.execute("INSERT OR IGNORE INTO game_results SELECT game_id, player_name, is_ai, seat_index, final_score, rank FROM df_results")
    conn.execute(
        """
        INSERT OR IGNORE INTO round_player_stats
        SELECT game_id, round_index, player_name, is_ai, did_call, did_riichi, is_win, win_score, is_deal_in, deal_in_score
        FROM df_stats
        """
    )


def run_ingestion(target: str) -> None:
    """Match log ingestion into DuckDB."""
    logging.info("Starting %s match ingestion into DuckDB...", target)
    df_schedule = pd.read_parquet(Path(str(config.MATCH_SCHEDULE_PATH).format(target=target)))
    methods = ["base"] + list(config.FINETUNE_METHODS_MAPPING) if target == "base_opponent" else list(config.FINETUNE_METHODS_MAPPING)

    # Connect to DuckDB.
    init_db(str(config.MATCHES_DB_PATH))
    conn = duckdb.connect(str(config.MATCHES_DB_PATH))

    # Method-by-method ingestion execution.
    for method in methods:
        chunk_paths = sorted((config.MATCHES_DIR / target / method).glob("*.jsonl.gz"))
        df_players = _get_seat_players(target, method, df_schedule)
        result_rows: list[tuple] = []
        stat_rows: list[tuple] = []

        # Parsing execution.
        with mp.Pool(processes=config.NUM_PROCESSES) as pool:
            for chunk_result_rows, chunk_stat_rows in tqdm(
                pool.imap(_parse_chunk, chunk_paths), total=len(chunk_paths), desc=f"Ingesting [{target}/{method}]", unit="chunk"
            ):
                result_rows += chunk_result_rows
                stat_rows += chunk_stat_rows

                # Batch insert.
                if len(result_rows) >= config.DB_BATCH_SIZE * 4:
                    _insert_batch(conn, df_players, result_rows, stat_rows)
                    result_rows.clear()
                    stat_rows.clear()

        # Insert remaining buffer.
        _insert_batch(conn, df_players, result_rows, stat_rows)

    # Close DuckDB connection.
    conn.close()

    logging.info("Successfully ingested %s match logs into DuckDB.", target)


if __name__ == "__main__":
    # Argument parser configuration.
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, required=True, choices=list(config.MATCH_TARGETS_MAPPING.keys()))
    args = parser.parse_args()

    # Logging configuration initialization.
    utils.setup_logging()

    # Ingestion process execution.
    run_ingestion(args.target)
