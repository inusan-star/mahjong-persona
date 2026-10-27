import argparse
import gzip
import json
import logging
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import time
from typing import Any

import mjx
import numpy as np
import pandas as pd
import torch
from tqdm.rich import tqdm

import src.config as config
from src.data.state_encoder import StateEncoder
from src.model.policy_network import load_policy_network, PolicyNetwork
import src.utils as utils


def _create_base_opponent_schedule(persona_ids: list[str]) -> pd.DataFrame:
    """Create the schedule of the base opponent match."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    seeds = rng.integers(0, 2**31, config.MATCH_GAMES_PER_AGENT)
    agents = ["base"] + [f"{method}/{persona_id}" for method in config.FINETUNE_METHODS_MAPPING for persona_id in persona_ids]
    agent_column = np.repeat(agents, config.MATCH_GAMES_PER_AGENT)
    game_numbers = np.tile(np.arange(config.MATCH_GAMES_PER_AGENT), len(agents))
    df = pd.DataFrame(
        {
            "game_index": np.arange(len(agent_column)),
            "agent": agent_column,
            "game_number": game_numbers,
            "seed": np.tile(seeds, len(agents)),
            "measured_seat": game_numbers % 4,
        }
    )

    # Measure each agent with three base agents on common walls.
    for seat_index in range(4):
        df[f"agent_{seat_index}"] = np.where(df["measured_seat"] == seat_index, agent_column, "base")

    return df


def _create_league_schedule(persona_ids: list[str]) -> pd.DataFrame:
    """Create the schedule of the league match."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    agents = np.array(["base"] + persona_ids)
    tables = rng.permutation(np.repeat(np.arange(len(agents)), config.MATCH_GAMES_PER_AGENT)).reshape(-1, 4)

    # Reshuffle tables with the same agent.
    while True:
        sorted_tables = np.sort(tables, axis=1)
        conflicts = np.flatnonzero((sorted_tables[:, 1:] == sorted_tables[:, :-1]).any(axis=1))

        if len(conflicts) == 0:
            break

        rows = np.union1d(conflicts, rng.choice(len(tables), len(conflicts), replace=False))
        tables[rows] = rng.permutation(tables[rows].ravel()).reshape(-1, 4)

    return pd.DataFrame(
        {
            "game_index": np.arange(len(tables)),
            "seed": rng.integers(0, 2**31, len(tables)),
            **{f"agent_{seat_index}": agents[tables[:, seat_index]] for seat_index in range(4)},
        }
    )


def _load_schedule(target: str, persona_ids: list[str]) -> pd.DataFrame:
    """Load the match schedule."""
    schedule_path = Path(str(config.MATCH_SCHEDULE_PATH).format(target=target))

    # Create the schedule if not cached.
    if not schedule_path.exists():
        df = _create_base_opponent_schedule(persona_ids) if target == "base_opponent" else _create_league_schedule(persona_ids)
        schedule_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(schedule_path, index=False)
        logging.info("Successfully saved %s match schedule to %s", target, schedule_path)

    return pd.read_parquet(schedule_path)


def _create_tasks(target: str, df_schedule: pd.DataFrame, model_indices: dict[str, int]) -> list[tuple[Path, list[tuple[int, int, list[int]]]]]:
    """Create the tasks of unfinished chunks."""
    seat_cols = [f"agent_{seat_index}" for seat_index in range(4)]
    chunks = []

    # Base opponent match chunks of each agent.
    if target == "base_opponent":
        for agent, df_agent in df_schedule.groupby("agent", sort=False):
            method, model_persona_id = str(agent).split("/") if agent != "base" else ("base", "base")
            seat_indices = df_agent[seat_cols].apply(lambda col: col.map(model_indices)).to_numpy()
            chunks += [
                (method, f"{model_persona_id}_{i // config.CHUNK_SIZE:03d}", df_agent, seat_indices, i)
                for i in range(0, len(df_agent), config.CHUNK_SIZE)
            ]

    # League match chunks of each method.
    else:
        for method in config.FINETUNE_METHODS_MAPPING:
            league_indices = {
                agent.split("/")[-1]: index for agent, index in model_indices.items() if agent == "base" or agent.startswith(f"{method}/")
            }
            seat_indices = df_schedule[seat_cols].apply(lambda col: col.map(league_indices)).to_numpy()
            chunks += [(method, f"{i // config.CHUNK_SIZE:05d}", df_schedule, seat_indices, i) for i in range(0, len(df_schedule), config.CHUNK_SIZE)]

    tasks = []

    for method, chunk_name, df, seat_indices, start in chunks:
        chunk_path = Path(str(config.MATCH_CHUNK_PATH).format(target=target, method=method, chunk_name=chunk_name))

        # Skip finished chunks.
        if not chunk_path.exists():
            end = start + config.CHUNK_SIZE
            game_indices = df["game_index"].to_numpy()[start:end].tolist()
            seeds = df["seed"].to_numpy()[start:end].tolist()
            tasks.append((chunk_path, list(zip(game_indices, seeds, seat_indices[start:end].tolist()))))

    return tasks


def _play_games(
    games: list[tuple[int, int, list[int]]],
    worker_index: int,
    encoder: StateEncoder,
    request_queue: Any,
    response_queue: Any,
) -> list[str]:
    """Play games and return the round states of each game."""
    envs = [mjx.MjxEnv(config.MATCH_PLAYER_IDS) for _ in games]
    observations = [env.reset(seed=seed, dealer_order=config.MATCH_PLAYER_IDS) for env, (_, seed, _) in zip(envs, games)]
    rngs = [np.random.default_rng(seed) for _, seed, _ in games]
    round_states: list[list[str]] = [[] for _ in games]
    active_indices = list(range(len(games)))

    while active_indices:
        actions: list[dict[str, mjx.Action]] = [{} for _ in games]
        decisions = []

        # Take single legal actions directly.
        for i in active_indices:
            for player_id, observation in observations[i].items():
                legal_actions = observation.legal_actions()

                if len(legal_actions) == 1:
                    actions[i][player_id] = legal_actions[0]

                else:
                    decisions.append((i, player_id, observation, legal_actions))

        # Sample actions from the policy of each seat.
        if decisions:
            request_queue.put(
                (
                    "request",
                    worker_index,
                    np.array([games[i][2][observation.who()] for i, _, observation, _ in decisions]),
                    np.stack([np.packbits(encoder.encode(observation)) for _, _, observation, _ in decisions]),
                    np.stack([observation.action_mask()[: config.NUM_ACTIONS] > 0 for _, _, observation, _ in decisions]),
                )
            )
            cumulative_probs = np.cumsum(response_queue.get(), axis=1, dtype=np.float64)

            for (i, player_id, _, legal_actions), probs in zip(decisions, cumulative_probs):
                action_id = int(np.searchsorted(probs, rngs[i].random() * probs[-1], side="right"))
                actions[i][player_id] = mjx.Action.select_from(action_id, legal_actions)

        # Step each game and record finished rounds.
        for i in active_indices:
            observations[i] = envs[i].step(actions[i])

            if envs[i].done("round"):
                round_states[i].append(envs[i].state().to_json())

        active_indices = [i for i in active_indices if not envs[i].done()]

    return [f'{{"game_index": {game_index}, "rounds": [{", ".join(states)}]}}' for (game_index, _, _), states in zip(games, round_states)]


def _run_worker(worker_index: int, task_queue: Any, request_queue: Any, response_queue: Any) -> None:
    """Play the games of each task and save them as a chunk."""
    encoder = StateEncoder()

    while True:
        task = task_queue.get()

        if task is None:
            break

        chunk_path, games = task
        lines = _play_games(games, worker_index, encoder, request_queue, response_queue)
        request_queue.put(("chunk", worker_index))

        # Save the chunk atomically.
        temp_path = chunk_path.with_name(f"{chunk_path.name}.tmp")

        with gzip.open(temp_path, "wt", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        temp_path.rename(chunk_path)

    request_queue.put(("exit", worker_index))


def _predict(model: PolicyNetwork, graphs: dict, states: torch.Tensor, legal_actions: torch.Tensor) -> torch.Tensor:
    """Predict logits with a CUDA graph of the padded batch size."""
    batch_size = -(-len(states) // config.MATCH_GRAPH_BATCH_STEP) * config.MATCH_GRAPH_BATCH_STEP

    # Predict large batches without graphs.
    if batch_size > config.MATCH_GRAPH_MAX_BATCH_SIZE:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(states, legal_actions)

    # Share the inputs and memory pool among the graphs of each batch size.
    if batch_size not in graphs:
        graphs[batch_size] = (
            torch.zeros((batch_size, *states.shape[1:]), dtype=states.dtype, device=states.device),
            torch.zeros((batch_size, legal_actions.shape[1]), dtype=legal_actions.dtype, device=states.device),
            torch.cuda.graph_pool_handle(),
            {},
        )

    static_states, static_legal_actions, pool, model_graphs = graphs[batch_size]

    # Capture the graph after a warmup on a side stream.
    if model not in model_graphs:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(stream), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            model(static_states, static_legal_actions)

        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(graph, pool=pool), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            model_graphs[model] = (graph, model(static_states, static_legal_actions))

    graph, static_logits = model_graphs[model]
    static_states[: len(states)] = states
    static_legal_actions[: len(states)] = legal_actions
    graph.replay()

    return static_logits[: len(states)]


@torch.inference_mode()
def _respond(
    requests: list[tuple], models: list[PolicyNetwork], graphs: dict, state_shape: list[int], response_queues: list[Any], device: torch.device
) -> None:
    """Predict action probabilities of the requested decisions."""
    model_indices = np.concatenate([request[2] for request in requests])
    order = np.argsort(model_indices, kind="stable")
    packed_states = torch.from_numpy(np.concatenate([request[3] for request in requests])[order]).to(device)
    legal_actions = torch.from_numpy(np.concatenate([request[4] for request in requests])[order]).to(device)

    # Unpack the packed bits.
    bit_masks = torch.tensor([1 << (7 - i) for i in range(8)], dtype=torch.uint8, device=device)
    bits = (packed_states.unsqueeze(-1) & bit_masks) != 0
    states = bits.reshape(len(bits), -1)[:, : math.prod(state_shape)].reshape(-1, *state_shape)

    # Predict with the model of each contiguous group of decisions.
    probs = torch.empty(legal_actions.shape, device=device)

    for model_index, start, count in zip(*np.unique(model_indices[order], return_index=True, return_counts=True)):
        logits = _predict(models[model_index], graphs, states[start : start + count], legal_actions[start : start + count])
        probs[start : start + count] = torch.softmax(logits.float(), dim=1)

    # Return the probabilities to each worker in the request order.
    probs_array = np.empty(probs.shape, dtype=np.float32)
    probs_array[order] = probs.cpu().numpy()
    start = 0

    for request in requests:
        response_queues[request[1]].put(probs_array[start : start + len(request[2])])
        start += len(request[2])


def run_matches(target: str, device: torch.device) -> None:
    """Run the matches of the target."""
    logging.info("Starting %s match...", target)
    start_time = time.time()
    metadata = json.loads(config.FINETUNE_DATASET_METADATA_PATH.read_text(encoding="utf-8"))
    persona_ids = list(metadata["personas"].keys())

    # Load all models on the device.
    torch.cuda.set_device(device)
    agents = ["base"] + [f"{method}/{persona_id}" for method in config.FINETUNE_METHODS_MAPPING for persona_id in persona_ids]
    models = [
        load_policy_network(metadata["state_shape"], device, *(agent.split("/") if agent != "base" else []))
        for agent in tqdm(agents, desc="Loading models", unit="model")
    ]
    model_indices = {agent: model_index for model_index, agent in enumerate(agents)}

    # Create the tasks of unfinished chunks.
    df_schedule = _load_schedule(target, persona_ids)
    tasks = _create_tasks(target, df_schedule, model_indices)

    for chunk_path, _ in tasks:
        chunk_path.parent.mkdir(parents=True, exist_ok=True)

    logging.info("Found %d unfinished chunks.", len(tasks))

    # Start workers without the terminal input.
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    context = mp.get_context("spawn")
    task_queue = context.Queue()
    request_queue = context.Queue()
    response_queues = [context.Queue() for _ in range(config.MATCH_NUM_WORKERS)]

    for task in tasks:
        task_queue.put(task)

    for _ in range(config.MATCH_NUM_WORKERS):
        task_queue.put(None)

    workers = [
        context.Process(target=_run_worker, args=(worker_index, task_queue, request_queue, response_queues[worker_index]), daemon=True)
        for worker_index in range(config.MATCH_NUM_WORKERS)
    ]

    for worker in workers:
        worker.start()

    # Respond to the requests until all workers exit.
    exited_count = 0
    playing_workers: set[int] = set()
    requests: list[tuple] = []
    graphs: dict = {}

    with tqdm(total=len(tasks), desc=f"Running {target} match", unit="chunk", options={"speed_estimate_period": 60 * 60}) as progress:
        while exited_count < len(workers):
            try:
                messages = [request_queue.get(timeout=config.MATCH_WORKER_CHECK_INTERVAL)]

            except queue.Empty:
                messages = []

            # Stop when a worker exits abnormally.
            exit_codes = [worker.exitcode for worker in workers if worker.exitcode not in [None, 0]]

            if exit_codes:
                raise RuntimeError(f"Workers exited abnormally with codes {exit_codes}.")

            while True:
                try:
                    messages.append(request_queue.get_nowait())

                except queue.Empty:
                    break

            for message in messages:
                if message[0] == "request":
                    requests.append(message)
                    playing_workers.add(message[1])

                elif message[0] == "chunk":
                    playing_workers.discard(message[1])
                    progress.update(1)

                else:
                    exited_count += 1

            # Respond at once in base opponent matches, or when all workers wait.
            if requests and (target == "base_opponent" or len(requests) == len(playing_workers)):
                _respond(requests, models, graphs, metadata["state_shape"], response_queues, device)
                requests = []

    for worker in workers:
        worker.join()

    # Save Summary.
    config.RESULTS_MATCH_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = Path(str(config.MATCH_SUMMARY_PATH).format(target=target))
    league_count = 1 if target == "base_opponent" else len(config.FINETUNE_METHODS_MAPPING)
    summary = {
        "target": target,
        "game_count": len(df_schedule) * league_count,
        "games_per_agent": config.MATCH_GAMES_PER_AGENT,
        "agent_count": len(agents) if target == "base_opponent" else (len(persona_ids) + 1) * league_count,
        "worker_count": config.MATCH_NUM_WORKERS,
        "gpu_name": torch.cuda.get_device_name(device),
        "match_seconds": time.time() - start_time,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Successfully saved %s match summary to %s", target, summary_path)


if __name__ == "__main__":
    # Argument parser configuration.
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, required=True, choices=list(config.MATCH_TARGETS_MAPPING.keys()))
    parser.add_argument("--device", type=str, required=True)
    args = parser.parse_args()

    # Logging configuration initialization.
    utils.setup_logging()

    # Match process execution.
    run_matches(args.target, torch.device(args.device))
