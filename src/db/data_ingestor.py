import argparse
import datetime
import json
import logging
import multiprocessing as mp
from pathlib import Path
from typing import Optional

import duckdb
from tqdm.rich import tqdm

import src.config as config
import src.utils as utils


def _parse_game_metadata(game_id: str) -> Optional[tuple[int, datetime.datetime]]:
    """Parse game metadata."""
    try:
        parts = game_id.split("gm-")
        played_at = datetime.datetime.strptime(parts[0], "%Y%m%d%H")
        game_type = int(parts[1].split("-")[0], 16)

        return game_type, played_at

    except (IndexError, ValueError):
        return None


def _is_target_rule(game_type: int) -> bool:
    """Determine whether the rule is a target."""
    # Target: Human vs Human, Red tiles, Open Tanyao, East-South, 4-player, Normal speed, Houou Table.
    return (
        (game_type & 0x01) != 0
        and (game_type & 0x02) == 0
        and (game_type & 0x04) == 0
        and (game_type & 0x08) != 0
        and (game_type & 0x10) == 0
        and (game_type & 0x40) == 0
        and (game_type & 0xA0) == 0xA0
    )


def _extract_round_events(events: list[dict]) -> tuple[dict[int, bool], dict[int, bool]]:
    """Extract call and riichi events for each player."""
    did_call = {0: False, 1: False, 2: False, 3: False}
    did_riichi = {0: False, 1: False, 2: False, 3: False}

    for event in events:
        event_type = event.get("type", "")
        who = event.get("who", 0)

        if event_type in [
            "EVENT_TYPE_CHI",
            "EVENT_TYPE_PON",
            "EVENT_TYPE_OPEN_KAN",
            "EVENT_TYPE_ADDED_KAN",
        ]:
            did_call[who] = True

        elif event_type == "EVENT_TYPE_RIICHI":
            did_riichi[who] = True

    return did_call, did_riichi


def _extract_round_terminal(
    wins: list[dict],
) -> tuple[dict[int, bool], dict[int, int], dict[int, bool], dict[int, int]]:
    """Extract win and deal-in statistics for each player."""
    is_win = {0: False, 1: False, 2: False, 3: False}
    win_score = {0: 0, 1: 0, 2: 0, 3: 0}
    is_deal_in = {0: False, 1: False, 2: False, 3: False}
    deal_in_score = {0: 0, 1: 0, 2: 0, 3: 0}

    for win in wins:
        who = win.get("who", 0)
        from_who = win.get("fromWho", 0)
        ten = win.get("ten", 0)

        if who in is_win:
            is_win[who] = True
            win_score[who] += ten

        if from_who in is_deal_in and who != from_who:
            is_deal_in[from_who] = True
            deal_in_score[from_who] += ten

    return is_win, win_score, is_deal_in, deal_in_score


def _parse_ranks(scores: list[int]) -> list[int]:
    """Calculate ranks from scores."""
    score_with_seats = []

    for i, score in enumerate(scores):
        score_with_seats.append((score, i))

    sorted_scores = sorted(score_with_seats, key=lambda x: x[0], reverse=True)

    ranks = [0] * 4

    for rank, (_, seat_index) in enumerate(sorted_scores, start=1):
        ranks[seat_index] = rank

    return ranks


def _process_single_json(json_path: Path) -> Optional[dict]:
    """Parse a single JSON file."""
    game_id = json_path.stem

    # Parse game metadata.
    metadata = _parse_game_metadata(game_id)

    if not metadata:
        return None

    game_type, played_at = metadata

    # Filter by target rule.
    if not _is_target_rule(game_type):
        return None

    # Read JSON file content.
    try:
        content = json_path.read_text(encoding="utf-8").strip()

    except Exception:
        return None

    if not content:
        return None

    lines = content.split("\n")

    game_row = (game_id, game_type, played_at)
    result_rows = []
    stat_rows = []

    last_round_data = None
    player_names: list[str] = []

    for round_index, line in enumerate(lines):
        if not line.strip():
            continue

        # Parse JSON state directly.
        round_data = json.loads(line)
        public_observation = round_data.get("publicObservation", {})
        round_terminal = round_data.get("roundTerminal", {})

        if not player_names:
            player_names = public_observation.get("playerIds", ["", "", "", ""])

        last_round_data = round_data

        # Extract round features.
        did_call, did_riichi = _extract_round_events(public_observation.get("events", []))
        is_win, win_score, is_deal_in, deal_in_score = _extract_round_terminal(round_terminal.get("wins", []))

        for i in range(4):
            stat_rows.append(
                (
                    game_id,
                    round_index,
                    player_names[i],
                    False,
                    did_call[i],
                    did_riichi[i],
                    is_win[i],
                    win_score[i],
                    is_deal_in[i],
                    deal_in_score[i],
                )
            )

    # Extract final game results.
    if last_round_data and player_names:
        final_scores = last_round_data.get("roundTerminal", {}).get("finalScore", {}).get("tens", [0, 0, 0, 0])
        ranks = _parse_ranks(final_scores)

        for i in range(4):
            result_rows.append(
                (
                    game_id,
                    player_names[i],
                    False,
                    i,
                    final_scores[i],
                    ranks[i],
                )
            )

    return {
        "game": game_row,
        "results": result_rows,
        "stats": stat_rows,
    }


def _escape_sql_string(value: str) -> str:
    """Escape SQL string literals."""
    return value.replace("'", "''")


def _insert_batch(
    conn: duckdb.DuckDBPyConnection,
    games_buffer: list[tuple],
    results_buffer: list[tuple],
    stats_buffer: list[tuple],
) -> None:
    """Insert batched data into DuckDB."""
    if games_buffer:
        values = ", ".join(
            [
                (f"('{_escape_sql_string(game_id)}', " f"{game_type}, " f"'{played_at}')")
                for game_id, game_type, played_at in games_buffer
            ]
        )

        conn.execute(f"""
            INSERT INTO games
            VALUES {values}
            ON CONFLICT (game_id) DO NOTHING
            """)

    if results_buffer:
        values = ", ".join(
            [
                (
                    f"('{_escape_sql_string(game_id)}', "
                    f"'{_escape_sql_string(player_name)}', "
                    f"{is_ai}, "
                    f"{seat_index}, "
                    f"{final_score}, "
                    f"{rank})"
                )
                for game_id, player_name, is_ai, seat_index, final_score, rank in results_buffer
            ]
        )

        conn.execute(f"""
            INSERT INTO game_results
            VALUES {values}
            ON CONFLICT (game_id, player_name) DO NOTHING
            """)

    if stats_buffer:
        values = ", ".join(
            [
                (
                    f"('{_escape_sql_string(game_id)}', "
                    f"{round_index}, "
                    f"'{_escape_sql_string(player_name)}', "
                    f"{is_ai}, "
                    f"{did_call}, "
                    f"{did_riichi}, "
                    f"{is_win}, "
                    f"{win_score}, "
                    f"{is_deal_in}, "
                    f"{deal_in_score})"
                )
                for (
                    game_id,
                    round_index,
                    player_name,
                    is_ai,
                    did_call,
                    did_riichi,
                    is_win,
                    win_score,
                    is_deal_in,
                    deal_in_score,
                ) in stats_buffer
            ]
        )

        conn.execute(f"""
            INSERT INTO round_player_stats
            VALUES {values}
            ON CONFLICT (game_id, round_index, player_name) DO NOTHING
            """)


def run_ingestion(years: list[int]) -> None:
    """JSON data ingestion into DuckDB."""
    logging.info("Starting JSON data ingestion into DuckDB...")

    # Connect to DuckDB.
    conn = duckdb.connect(str(config.MAHJONG_DB_PATH))

    # Year-by-year ingestion execution.
    for year in years:
        year_str = str(year)
        json_files = sorted(list((config.JSON_LOG_DIR / year_str).glob("*.json")))

        if not json_files:
            logging.info("No JSON files found in %s.", config.JSON_LOG_DIR / year_str)
            continue

        logging.info("Ingesting %d games for %s...", len(json_files), year_str)

        games_buffer = []
        results_buffer = []
        stats_buffer = []

        # Conversion execution.
        with mp.Pool(processes=config.NUM_PROCESSES) as pool:
            with tqdm(total=len(json_files), desc=f"Ingesting [{year_str}]", unit="game") as pbar:
                for data in pool.imap(_process_single_json, json_files, chunksize=config.CHUNK_SIZE):
                    pbar.update(1)

                    if not data:
                        continue

                    games_buffer.append(data["game"])
                    results_buffer.extend(data["results"])
                    stats_buffer.extend(data["stats"])

                    # Batch insert.
                    if len(games_buffer) >= config.DB_BATCH_SIZE:
                        _insert_batch(conn, games_buffer, results_buffer, stats_buffer)

                        games_buffer.clear()
                        results_buffer.clear()
                        stats_buffer.clear()

        # Insert remaining buffer.
        _insert_batch(conn, games_buffer, results_buffer, stats_buffer)

    # Close DuckDB connection.
    conn.close()

    logging.info("Successfully ingested all JSON data into DuckDB.")


if __name__ == "__main__":
    # Argument parser configuration.
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2016, 2026)))
    args = parser.parse_args()

    # Logging configuration initialization.
    utils.setup_logging()

    # Ingestion process execution.
    run_ingestion(args.years)
