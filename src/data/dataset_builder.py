import argparse
import json
import logging
import multiprocessing as mp
from pathlib import Path
from typing import Any, cast, Iterator, Optional

import duckdb
from mjx import Action, Observation, State
import numpy as np
import pandas as pd
from tqdm.rich import tqdm

import src.config as config
from src.data.state_encoder import StateEncoder
import src.db.db_query as query
import src.utils as utils


def _get_json_path(game_id: str) -> Path:
    """Get the JSON path of a game."""
    return config.JSON_LOG_DIR / game_id[:4] / f"{game_id}.json"


def _is_unreplayable_game(json_path: Path) -> bool:
    """Check whether a game has a round that mjx cannot replay."""
    discard_types = ["EVENT_TYPE_DISCARD", "EVENT_TYPE_TSUMOGIRI"]
    abortive_draw_types = ["EVENT_TYPE_ABORTIVE_DRAW_FOUR_WINDS", "EVENT_TYPE_ABORTIVE_DRAW_FOUR_KANS"]

    for line in json_path.read_text(encoding="utf-8").splitlines():
        if '"EVENT_TYPE_RIICHI"' not in line:
            continue

        # Ignore riichi score changes between the discard and the next event.
        events = json.loads(line).get("publicObservation", {}).get("events", [])
        events = [event for event in events if event.get("type") != "EVENT_TYPE_RIICHI_SCORE_CHANGE"]
        event_types = [event.get("type", "EVENT_TYPE_DISCARD") for event in events]

        for i in range(1, len(events)):
            is_same_player = events[i].get("who", 0) == events[i - 1].get("who", 0)

            # Riichi declarations recorded after the discard.
            if event_types[i] == "EVENT_TYPE_RIICHI" and event_types[i - 1] in discard_types and is_same_player:
                return True

            # Abortive draws caused by the riichi discard.
            if event_types[i] in abortive_draw_types and event_types[i - 1] in discard_types and i >= 2 and event_types[i - 2] == "EVENT_TYPE_RIICHI":
                return True

    return False


def _is_overridden_pass(observation: Observation, action_id: int, legal_action_mask: np.ndarray, events: list[dict]) -> bool:
    """Check whether a pass decision is overridden by a higher-priority call of another player."""
    pass_action_id = config.ACTION_CATEGORY_RANGES["pass"][0]
    ron_action_id = config.ACTION_CATEGORY_RANGES["ron"][0]

    # Passes with a legal ron are always observable.
    if action_id != pass_action_id or legal_action_mask[ron_action_id]:
        return False

    # Find the first response event except riichi score changes.
    for event in events[len(observation.events()) :]:
        event_type = event.get("type", "EVENT_TYPE_DISCARD")

        if event_type == "EVENT_TYPE_RIICHI_SCORE_CHANGE":
            continue

        return event_type in ["EVENT_TYPE_RON", "EVENT_TYPE_PON", "EVENT_TYPE_OPEN_KAN"] and event.get("who", 0) != observation.who()

    return False


def _iterate_strategic_decisions(json_path: Path, seat_index: Optional[int] = None) -> Iterator[tuple[Observation, int, np.ndarray, int, int]]:
    """Iterate strategic decisions with multiple legal actions and their round and decision indices."""
    for round_index, line in enumerate(json_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue

        # Replay past decisions of the round.
        state = State(line)
        events = json.loads(line).get("publicObservation", {}).get("events", [])

        for decision_index, (cpp_observation, cpp_action) in enumerate(cast(Any, state._cpp_obj).past_decisions()):
            observation = Observation._from_cpp_obj(cpp_observation)

            # Filter by seat.
            if seat_index is not None and observation.who() != seat_index:
                continue

            # Filter by the number of legal actions.
            legal_action_mask = observation.action_mask()[: config.NUM_ACTIONS] > 0

            if np.count_nonzero(legal_action_mask) < 2:
                continue

            action_id = Action._from_cpp_obj(cpp_action).to_idx()

            if action_id >= config.NUM_ACTIONS:
                continue

            # Filter out passes whose choice is not observable.
            if _is_overridden_pass(observation, action_id, legal_action_mask, events):
                continue

            yield observation, action_id, legal_action_mask, round_index, decision_index


def _calculate_histograms_in_subprocess(json_paths: list[Path], conn: Any) -> None:
    """Calculate seat-wise action histograms of games in a subprocess."""
    try:
        for json_path in json_paths:
            histogram = np.zeros((4, config.NUM_ACTIONS), dtype=np.uint16)

            # Skip games that mjx cannot replay.
            if _is_unreplayable_game(json_path):
                logging.warning("Skipped unreplayable game: %s", json_path.name)
                conn.send(histogram)
                continue

            try:
                for observation, action_id, _, _, _ in _iterate_strategic_decisions(json_path):
                    histogram[observation.who(), action_id] += 1

                conn.send(histogram)

            except Exception:
                conn.send(None)

    finally:
        conn.close()


def _start_histogram_subprocess(json_paths: list[Path]) -> tuple[Any, Any]:
    """Start a subprocess to calculate histograms."""
    # Temporarily allow the daemonic pool worker to spawn a subprocess.
    current_process = mp.current_process()
    is_daemon = current_process.daemon
    current_process.daemon = False

    parent_conn, child_conn = mp.Pipe()
    process = mp.Process(target=_calculate_histograms_in_subprocess, args=(json_paths, child_conn))
    process.start()

    current_process.daemon = is_daemon
    child_conn.close()

    return process, parent_conn


def _calculate_chunk_histograms(json_paths: list[Path]) -> list[Optional[np.ndarray]]:
    """Calculate seat-wise action histograms of a chunk of games with a timeout per game."""
    histograms: list[Optional[np.ndarray]] = []

    # Restart the subprocess from the next game after a timeout or a crash.
    while len(histograms) < len(json_paths):
        process, parent_conn = _start_histogram_subprocess(json_paths[len(histograms) :])

        while len(histograms) < len(json_paths):
            json_path = json_paths[len(histograms)]

            # Receive the histogram within the timeout.
            if not parent_conn.poll(config.SUBPROCESS_TIMEOUT):
                logging.error("Timeout calculating: %s", json_path.name)
                histograms.append(None)
                process.terminate()
                break

            try:
                histogram = parent_conn.recv()

            except EOFError:
                logging.error("Failed to calculate: %s", json_path.name)
                histograms.append(None)
                break

            if histogram is None:
                logging.error("Failed to calculate: %s", json_path.name)

            histograms.append(histogram)

        process.join()
        parent_conn.close()

    return histograms


def _calculate_game_histograms() -> None:
    """Calculate seat-wise action histograms of all games."""
    logging.info("Calculating game action histograms...")

    # Fetch game IDs.
    conn = duckdb.connect(str(config.MAHJONG_DB_PATH), read_only=True)

    try:
        game_ids = query.fetch_game_ids(conn)["game_id"].to_numpy(dtype=str)

    finally:
        conn.close()

    json_paths = [_get_json_path(game_id) for game_id in game_ids]
    json_path_chunks = [json_paths[i : i + config.CHUNK_SIZE] for i in range(0, len(json_paths), config.CHUNK_SIZE)]
    histograms = np.zeros((len(game_ids), 4, config.NUM_ACTIONS), dtype=np.uint16)
    is_valid = np.zeros(len(game_ids), dtype=np.bool_)

    # Calculation execution.
    with mp.Pool(processes=config.NUM_PROCESSES) as pool:
        with tqdm(total=len(json_paths), desc="Calculating", unit="game") as pbar:
            for chunk_index, chunk_histograms in enumerate(pool.imap(_calculate_chunk_histograms, json_path_chunks)):
                pbar.update(len(chunk_histograms))

                for offset, histogram in enumerate(chunk_histograms):
                    if histogram is None or not histogram.any():
                        continue

                    game_index = chunk_index * config.CHUNK_SIZE + offset
                    histograms[game_index] = histogram
                    is_valid[game_index] = True

    logging.info("Calculated histograms for %d valid games out of %d games.", int(is_valid.sum()), len(game_ids))

    # Save histograms.
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(config.GAME_ACTION_HISTOGRAMS_PATH, game_ids=game_ids, histograms=histograms, is_valid=is_valid)
    logging.info("Successfully saved game action histograms to %s", config.GAME_ACTION_HISTOGRAMS_PATH)


def _load_game_histograms() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load seat-wise action histograms of all games."""
    # Calculate histograms if not cached.
    if not config.GAME_ACTION_HISTOGRAMS_PATH.exists():
        _calculate_game_histograms()

    logging.info("Loading game action histograms from %s...", config.GAME_ACTION_HISTOGRAMS_PATH)
    histogram_data = np.load(config.GAME_ACTION_HISTOGRAMS_PATH)

    return histogram_data["game_ids"], histogram_data["histograms"], histogram_data["is_valid"]


def _fetch_target_game_seats(df_targets: pd.DataFrame) -> pd.DataFrame:
    """Fetch the games and seats of target personas."""
    conn = duckdb.connect(str(config.MAHJONG_DB_PATH), read_only=True)

    try:
        # Register the target personas as a virtual table in DuckDB.
        conn.register("targets", df_targets[["player_name"]])
        df_target_seats = query.fetch_target_game_seats(conn)

    finally:
        conn.close()

    return df_target_seats


def _split_games_randomly(game_count: int, split_ratios: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Split games randomly according to the split ratios."""
    # Calculate the number of games for each split.
    split_game_counts = game_count * split_ratios // split_ratios.sum()
    split_game_counts[0] += game_count - split_game_counts.sum()

    # Assign splits in random order.
    split_indices = np.repeat(np.arange(len(split_ratios)), split_game_counts)

    return rng.permutation(split_indices)


def _sample_action_counts(action_counts: np.ndarray, action_ratio: np.ndarray, target_size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample action counts of each game stratified by the action ratio."""
    sampled_counts = np.zeros(action_counts.shape, dtype=np.int64)

    for action_id in range(config.NUM_ACTIONS):
        available_count = int(np.sum(action_counts[:, action_id]))
        target_count = min(available_count, int(np.floor(target_size * action_ratio[action_id])))

        if target_count == 0:
            continue

        # Sample decisions uniformly from all occurrences of the action.
        sampled_counts[:, action_id] = rng.multivariate_hypergeometric(action_counts[:, action_id], target_count, method="marginals")

    return sampled_counts


def _select_decision_indices(action_ids: np.ndarray, sampled_counts: Optional[np.ndarray], game_index: int) -> np.ndarray:
    """Select decision indices according to the sampled action counts."""
    # Select all decisions without sampling.
    if sampled_counts is None:
        return np.arange(len(action_ids))

    rng = np.random.default_rng((config.RANDOM_SEED, game_index))
    selected_indices = []

    for action_id in np.flatnonzero(sampled_counts):
        candidate_indices = np.flatnonzero(action_ids == action_id)
        sample_count = min(int(sampled_counts[action_id]), len(candidate_indices))
        selected_indices.append(rng.choice(candidate_indices, size=sample_count, replace=False))

    if not selected_indices:
        return np.array([], dtype=np.int64)

    return np.sort(np.concatenate(selected_indices))


def _get_state_shape(json_path: Path) -> list[int]:
    """Get the state shape encoded by StateEncoder."""
    observation, _, _, _, _ = next(_iterate_strategic_decisions(json_path))

    return list(StateEncoder().encode(observation).shape)


def _encode_decisions(decisions: list[tuple], selected_indices: np.ndarray, game_index: int) -> dict[str, np.ndarray]:
    """Encode the selected decisions with their decision keys."""
    state_encoder = StateEncoder()
    states = []
    actions = []
    legal_actions = []
    decision_keys = []

    # Encode states and legal actions as packed bits.
    for selected_index in selected_indices:
        observation, action_id, legal_action_mask, round_index, decision_index = decisions[selected_index]
        states.append(np.packbits(state_encoder.encode(observation)))
        actions.append(action_id)
        legal_actions.append(np.packbits(legal_action_mask))
        decision_keys.append((game_index, round_index, decision_index, observation.who()))

    return {
        "states": np.array(states, dtype=np.uint8),
        "actions": np.array(actions, dtype=np.uint8),
        "legal_actions": np.array(legal_actions, dtype=np.uint8),
        "keys": np.array(decision_keys, dtype=config.DECISION_KEY_DTYPE),
    }


def _encode_game(task: tuple[Path, int, Optional[int], Optional[np.ndarray]]) -> dict[str, np.ndarray]:
    """Encode the selected strategic decisions of a single game."""
    json_path, game_index, seat_index, sampled_counts = task

    # Extract strategic decisions.
    try:
        decisions = list(_iterate_strategic_decisions(json_path, seat_index))

    except Exception:
        logging.error("Failed to encode: %s", json_path.name)
        decisions = []

    # Select decisions to encode.
    action_ids = np.array([action_id for _, action_id, _, _, _ in decisions], dtype=np.int64)
    selected_indices = _select_decision_indices(action_ids, sampled_counts, game_index)

    return _encode_decisions(decisions, selected_indices, game_index)


def _save_shard(split_dir: Path, shard_index: int, batches: list[dict[str, np.ndarray]], rng: np.random.Generator) -> int:
    """Save a shuffled shard of encoded decisions."""
    states = np.concatenate([batch["states"] for batch in batches])
    actions = np.concatenate([batch["actions"] for batch in batches])
    legal_actions = np.concatenate([batch["legal_actions"] for batch in batches])
    keys = np.concatenate([batch["keys"] for batch in batches])

    # Shuffle decisions within the shard.
    permutation = rng.permutation(len(actions))

    np.save(split_dir / f"state_{shard_index:03d}.npy", states[permutation])
    np.save(split_dir / f"action_{shard_index:03d}.npy", actions[permutation])
    np.save(split_dir / f"legal_action_{shard_index:03d}.npy", legal_actions[permutation])
    np.save(split_dir / f"key_{shard_index:03d}.npy", keys[permutation])

    return len(actions)


def _write_split(pool: Any, tasks: list[tuple], split_dir: Path, rng: np.random.Generator, pbar: Any) -> tuple[list[int], np.ndarray]:
    """Encode games in parallel and write a split as shuffled shards."""
    # Remove old shards.
    split_dir.mkdir(parents=True, exist_ok=True)

    for shard_path in split_dir.glob("*.npy"):
        shard_path.unlink()

    shard_sizes: list[int] = []
    action_counts = np.zeros(config.NUM_ACTIONS, dtype=np.int64)
    buffered_batches = []
    buffered_count = 0

    # Encoding execution.
    for batch in pool.imap(_encode_game, tasks):
        pbar.update(1)

        if len(batch["actions"]) == 0:
            continue

        buffered_batches.append(batch)
        buffered_count += len(batch["actions"])
        action_counts += np.bincount(batch["actions"], minlength=config.NUM_ACTIONS)

        # Save a shard when the buffer is full.
        if buffered_count >= config.SHARD_SIZE:
            shard_sizes.append(_save_shard(split_dir, len(shard_sizes), buffered_batches, rng))
            buffered_batches = []
            buffered_count = 0

    # Save the remaining buffer.
    if buffered_batches:
        shard_sizes.append(_save_shard(split_dir, len(shard_sizes), buffered_batches, rng))

    return shard_sizes, action_counts


def _aggregate_action_categories(action_counts: np.ndarray) -> np.ndarray:
    """Aggregate action counts into action categories."""
    return np.array([np.sum(action_counts[start:end]) for start, end in config.ACTION_CATEGORY_RANGES.values()])


def _calculate_distribution_deviations(action_counts: np.ndarray, reference_counts: np.ndarray) -> dict[str, float]:
    """Calculate deviations of the action distribution from the reference distribution."""
    action_ratio = action_counts / max(int(action_counts.sum()), 1)
    reference_ratio = reference_counts / max(int(reference_counts.sum()), 1)

    # Total variation distance over actions.
    total_variation_distance = 0.5 * np.sum(np.abs(action_ratio - reference_ratio))

    # Maximum absolute difference over action categories.
    max_category_ratio_diff = np.max(np.abs(_aggregate_action_categories(action_ratio) - _aggregate_action_categories(reference_ratio)))

    return {
        "total_variation_distance": float(total_variation_distance),
        "max_category_ratio_diff": float(max_category_ratio_diff),
    }


def _create_distribution_table(reference_name: str, reference_counts: np.ndarray, split_counts: dict[str, np.ndarray]) -> pd.DataFrame:
    """Create a table of counts and ratios for the reference and each split."""
    df_distribution = pd.DataFrame(
        {
            f"{reference_name}_count": reference_counts,
            f"{reference_name}_ratio": reference_counts / max(int(reference_counts.sum()), 1),
        }
    )

    for split_name, counts in split_counts.items():
        df_distribution[f"{split_name}_count"] = counts
        df_distribution[f"{split_name}_ratio"] = counts / max(int(counts.sum()), 1)

    return df_distribution


def run_base_dataset_building() -> None:
    """Build the base dataset."""
    logging.info("Starting base dataset building...")
    rng = np.random.default_rng(config.RANDOM_SEED)
    split_names = list(config.BASE_SPLIT_SAMPLES.keys())
    split_ratios = np.array(list(config.BASE_SPLIT_SAMPLES.values()), dtype=np.int64)

    # Load game action histograms.
    game_ids, histograms, is_valid = _load_game_histograms()

    # Exclude games with target personas.
    logging.info("Loading target personas from %s...", config.TARGET_PERSONAS_PATH)
    df_targets = pd.read_csv(config.TARGET_PERSONAS_PATH)
    df_target_seats = _fetch_target_game_seats(df_targets)

    has_target = np.isin(game_ids, df_target_seats["game_id"].to_numpy(dtype=str))
    game_indices = np.flatnonzero(is_valid & ~has_target)
    logging.info("Selected %d games without target personas.", len(game_indices))

    # Calculate the population action ratio.
    action_counts = histograms[game_indices].sum(axis=1, dtype=np.int64)
    population_counts = action_counts.sum(axis=0)
    action_ratio = population_counts / population_counts.sum()

    # Split games randomly.
    split_indices = _split_games_randomly(len(game_indices), split_ratios, rng)

    split_game_frames = []
    split_summaries = {}
    split_metadata = {}
    split_action_counts = {}

    # Sample and encode decisions for each split.
    with mp.Pool(processes=config.NUM_PROCESSES) as pool:
        for split_index, split_name in enumerate(split_names):
            logging.info("Building %s split...", split_name)
            split_mask = split_indices == split_index
            split_game_indices = game_indices[split_mask]
            sampled_counts = _sample_action_counts(action_counts[split_mask], action_ratio, config.BASE_SPLIT_SAMPLES[split_name], rng)

            # Create encoding tasks in random order.
            tasks = [
                (_get_json_path(cast(str, game_ids[game_index])), int(game_index), None, game_sampled_counts)
                for game_index, game_sampled_counts in zip(split_game_indices, sampled_counts)
                if game_sampled_counts.any()
            ]
            tasks = [tasks[task_index] for task_index in rng.permutation(len(tasks))]

            with tqdm(total=len(tasks), desc=f"Encoding [{split_name}]", unit="game") as pbar:
                shard_sizes, split_action_counts[split_name] = _write_split(pool, tasks, config.BASE_DATASET_DIR / split_name, rng, pbar)

            logging.info("Built %s split with %d samples.", split_name, sum(shard_sizes))

            split_game_frames.append(
                pd.DataFrame(
                    {
                        "game_id": game_ids[split_game_indices],
                        "game_index": split_game_indices,
                        "split": split_name,
                        "sample_count": sampled_counts.sum(axis=1),
                    }
                )
            )
            split_summaries[split_name] = {
                "game_count": len(split_game_indices),
                "available_decision_count": int(action_counts[split_mask].sum()),
                "sample_count": sum(shard_sizes),
                "shard_count": len(shard_sizes),
                **_calculate_distribution_deviations(split_action_counts[split_name], population_counts),
            }
            split_metadata[split_name] = {
                "sample_count": sum(shard_sizes),
                "shard_sizes": shard_sizes,
            }

    # Save split games and metadata.
    pd.concat(split_game_frames, ignore_index=True).to_parquet(config.BASE_SPLIT_GAMES_PATH, index=False)
    logging.info("Successfully saved base split games to %s", config.BASE_SPLIT_GAMES_PATH)

    metadata = {
        "state_shape": _get_state_shape(_get_json_path(cast(str, game_ids[game_indices[0]]))),
        "num_actions": config.NUM_ACTIONS,
        "decision_key_fields": [field_name for field_name, _ in config.DECISION_KEY_DTYPE],
        "splits": split_metadata,
    }
    config.BASE_DATASET_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logging.info("Successfully saved base dataset metadata to %s", config.BASE_DATASET_METADATA_PATH)

    # Save Summary.
    config.RESULTS_DATA_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "total_game_count": len(game_ids),
        "invalid_game_count": int(np.sum(~is_valid)),
        "target_game_count": int(np.sum(is_valid & has_target)),
        "candidate_game_count": len(game_indices),
        "strategic_decision_count": int(population_counts.sum()),
        "splits": split_summaries,
    }
    config.BASE_DATASET_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Successfully saved base dataset summary to %s", config.BASE_DATASET_SUMMARY_PATH)

    # Save Tables.
    config.RESULTS_DATA_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Action distribution of the population and each split.
    df_action_distribution = _create_distribution_table("population", population_counts, split_action_counts)
    df_action_distribution.insert(0, "action_id", np.arange(config.NUM_ACTIONS))
    df_action_distribution.to_csv(config.BASE_DATASET_ACTION_DISTRIBUTION_PATH, index=False)
    logging.info("Successfully saved base dataset action distribution to %s", config.BASE_DATASET_ACTION_DISTRIBUTION_PATH)

    # Action category distribution of the population and each split.
    df_category_distribution = _create_distribution_table(
        "population",
        _aggregate_action_categories(population_counts),
        {split_name: _aggregate_action_categories(counts) for split_name, counts in split_action_counts.items()},
    )
    df_category_distribution.insert(0, "action_category", list(config.ACTION_CATEGORY_RANGES.keys()))
    df_category_distribution.to_csv(config.BASE_DATASET_CATEGORY_DISTRIBUTION_PATH, index=False)
    logging.info("Successfully saved base dataset category distribution to %s", config.BASE_DATASET_CATEGORY_DISTRIBUTION_PATH)


def run_finetune_dataset_building() -> None:
    """Build the fine-tuning datasets of target personas."""
    logging.info("Starting fine-tuning dataset building...")
    rng = np.random.default_rng(config.RANDOM_SEED)
    split_names = list(config.FINETUNE_SPLIT_RATIOS.keys())
    split_ratios = np.array(list(config.FINETUNE_SPLIT_RATIOS.values()), dtype=np.int64)

    # Load game action histograms.
    game_ids, histograms, is_valid = _load_game_histograms()

    # Fetch valid games and seats of target personas.
    logging.info("Loading target personas from %s...", config.TARGET_PERSONAS_PATH)
    df_targets = pd.read_csv(config.TARGET_PERSONAS_PATH)
    df_target_seats = _fetch_target_game_seats(df_targets)

    df_target_seats["game_index"] = pd.Index(game_ids).get_indexer(pd.Index(df_target_seats["game_id"]))
    df_target_seats = df_target_seats[df_target_seats["game_index"] >= 0]
    df_target_seats = df_target_seats[is_valid[df_target_seats["game_index"].to_numpy()]]

    persona_game_counts = df_target_seats.groupby("player_name").size()
    total_game_count = int(np.minimum(persona_game_counts, config.FINETUNE_GAMES_PER_PERSONA).sum())
    comparison_names = ["sampled_vs_all"] + [f"{split_name}_vs_train" for split_name in split_names[1:]]

    split_game_frames = []
    stats_rows = []
    category_frames = []
    persona_metadata = {}

    # Sample, split, and encode games for each persona.
    with mp.Pool(processes=config.NUM_PROCESSES) as pool:
        with tqdm(total=total_game_count, desc="Encoding", unit="game") as pbar:
            for persona_index, persona in df_targets.iterrows():
                persona_id = f"persona_{persona_index:03d}"
                df_persona = df_target_seats[df_target_seats["player_name"] == persona["player_name"]]
                all_action_counts = histograms[df_persona["game_index"].to_numpy(), df_persona["seat_index"].to_numpy()].sum(axis=0, dtype=np.int64)

                # Sample games of the persona.
                sample_game_count = min(config.FINETUNE_GAMES_PER_PERSONA, len(df_persona))

                if sample_game_count < config.FINETUNE_GAMES_PER_PERSONA:
                    logging.warning("Only %d valid games found for %s.", sample_game_count, persona_id)

                df_persona = df_persona.sample(n=sample_game_count, random_state=rng).sort_values("game_id").reset_index(drop=True)

                # Split games randomly.
                split_indices = _split_games_randomly(len(df_persona), split_ratios, rng)
                split_action_counts = {}
                split_metadata = {}

                for split_index, split_name in enumerate(split_names):
                    df_split = df_persona[split_indices == split_index]

                    # Encode all decisions of the persona seat.
                    tasks = [
                        (_get_json_path(game_id), int(game_index), int(seat_index), None)
                        for game_id, game_index, seat_index in zip(df_split["game_id"], df_split["game_index"], df_split["seat_index"])
                    ]
                    shard_sizes, split_action_counts[split_name] = _write_split(
                        pool, tasks, config.FINETUNE_DATASET_DIR / persona_id / split_name, rng, pbar
                    )

                    split_game_frames.append(
                        df_split[["player_name", "game_id", "game_index", "seat_index"]].assign(persona_id=persona_id, split=split_name)
                    )
                    split_metadata[split_name] = {
                        "sample_count": sum(shard_sizes),
                        "shard_sizes": shard_sizes,
                    }

                # Record game and sample counts of each split.
                sampled_action_counts = np.sum(list(split_action_counts.values()), axis=0)
                stats_row = {
                    "persona_id": persona_id,
                    "player_name": persona["player_name"],
                    "selection_category": persona["selection_category"],
                    "available_game_count": int(persona_game_counts.get(persona["player_name"], 0)),
                }

                for split_index, split_name in enumerate(split_names):
                    stats_row[f"{split_name}_game_count"] = int(np.sum(split_indices == split_index))
                    stats_row[f"{split_name}_sample_count"] = int(split_action_counts[split_name].sum())

                # Record deviations of the sampled games from all games and of the evaluation splits from the train split.
                comparison_counts = [(sampled_action_counts, all_action_counts)] + [
                    (split_action_counts[split_name], split_action_counts[split_names[0]]) for split_name in split_names[1:]
                ]

                for comparison_name, (action_counts, reference_counts) in zip(comparison_names, comparison_counts):
                    deviations = _calculate_distribution_deviations(action_counts, reference_counts)
                    stats_row[f"{comparison_name}_total_variation_distance"] = deviations["total_variation_distance"]
                    stats_row[f"{comparison_name}_max_category_ratio_diff"] = deviations["max_category_ratio_diff"]

                stats_rows.append(stats_row)

                df_category = _create_distribution_table(
                    "all",
                    _aggregate_action_categories(all_action_counts),
                    {
                        "sampled": _aggregate_action_categories(sampled_action_counts),
                        **{split_name: _aggregate_action_categories(counts) for split_name, counts in split_action_counts.items()},
                    },
                )
                df_category.insert(0, "action_category", list(config.ACTION_CATEGORY_RANGES.keys()))
                df_category.insert(0, "persona_id", persona_id)
                category_frames.append(df_category)

                persona_metadata[persona_id] = {
                    "player_name": persona["player_name"],
                    "splits": split_metadata,
                }

    df_stats = pd.DataFrame(stats_rows)

    # Save split games and metadata.
    pd.concat(split_game_frames, ignore_index=True).to_parquet(config.FINETUNE_SPLIT_GAMES_PATH, index=False)
    logging.info("Successfully saved fine-tuning split games to %s", config.FINETUNE_SPLIT_GAMES_PATH)

    metadata = {
        "state_shape": _get_state_shape(_get_json_path(df_target_seats["game_id"].iloc[0])),
        "num_actions": config.NUM_ACTIONS,
        "decision_key_fields": [field_name for field_name, _ in config.DECISION_KEY_DTYPE],
        "personas": persona_metadata,
    }
    config.FINETUNE_DATASET_METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.info("Successfully saved fine-tuning dataset metadata to %s", config.FINETUNE_DATASET_METADATA_PATH)

    # Save Summary.
    config.RESULTS_DATA_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "persona_count": len(df_stats),
        "games_per_persona": config.FINETUNE_GAMES_PER_PERSONA,
        "splits": {
            split_name: {
                "game_count_per_persona": int(df_stats[f"{split_name}_game_count"].max()),
                "total_sample_count": int(df_stats[f"{split_name}_sample_count"].sum()),
                "min_sample_count": int(df_stats[f"{split_name}_sample_count"].min()),
                "mean_sample_count": float(df_stats[f"{split_name}_sample_count"].mean()),
                "max_sample_count": int(df_stats[f"{split_name}_sample_count"].max()),
            }
            for split_name in split_names
        },
        "deviations": {
            comparison_name: {
                "mean_total_variation_distance": float(df_stats[f"{comparison_name}_total_variation_distance"].mean()),
                "max_total_variation_distance": float(df_stats[f"{comparison_name}_total_variation_distance"].max()),
                "mean_max_category_ratio_diff": float(df_stats[f"{comparison_name}_max_category_ratio_diff"].mean()),
                "max_max_category_ratio_diff": float(df_stats[f"{comparison_name}_max_category_ratio_diff"].max()),
            }
            for comparison_name in comparison_names
        },
    }
    config.FINETUNE_DATASET_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Successfully saved fine-tuning dataset summary to %s", config.FINETUNE_DATASET_SUMMARY_PATH)

    # Save Tables.
    config.RESULTS_DATA_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Statistics of each persona.
    df_stats.to_csv(config.FINETUNE_DATASET_STATS_PATH, index=False)
    logging.info("Successfully saved fine-tuning dataset stats to %s", config.FINETUNE_DATASET_STATS_PATH)

    # Action category distribution of each persona and split.
    pd.concat(category_frames, ignore_index=True).to_csv(config.FINETUNE_DATASET_CATEGORY_DISTRIBUTION_PATH, index=False)
    logging.info("Successfully saved fine-tuning dataset category distribution to %s", config.FINETUNE_DATASET_CATEGORY_DISTRIBUTION_PATH)


if __name__ == "__main__":
    # Argument parser configuration.
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, required=True, choices=["base", "finetune"])
    args = parser.parse_args()

    # Logging configuration initialization.
    utils.setup_logging()

    # Dataset building process execution.
    if args.target == "base":
        run_base_dataset_building()

    else:
        run_finetune_dataset_building()
