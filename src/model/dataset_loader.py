from concurrent.futures import Future, ThreadPoolExecutor
import math
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import torch

import src.config as config


class DatasetLoader:
    """Dataset loader."""

    def __init__(
        self,
        split_dir: Path,
        shard_sizes: list[int],
        state_shape: list[int],
        batch_size: int,
        shuffle: bool,
        device: torch.device,
    ):
        self._split_dir = split_dir
        self._shard_sizes = shard_sizes
        self._state_shape = state_shape
        self._batch_size = batch_size
        self._shuffle = shuffle
        self._epoch = 0
        self._device = device
        self._is_loaded = False
        self.sample_count = sum(shard_sizes)

        # Create bit masks.
        self._bit_masks = torch.tensor([1 << (7 - i) for i in range(8)], dtype=torch.uint8, device=self._device)

        # Allocate GPU buffers.
        self._gpu_buffers = self._allocate_buffers(max(shard_sizes), self._device)

        # Allocate pinned CPU buffers.
        self._cpu_buffers: Optional[dict[str, torch.Tensor]] = None

        if len(shard_sizes) > 1:
            self._cpu_buffers = self._allocate_buffers(max(shard_sizes), torch.device("cpu"))

    def __len__(self) -> int:
        """Count the batches in an epoch."""
        return sum(math.ceil(shard_size / self._batch_size) for shard_size in self._shard_sizes)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Iterate the batches."""
        rng = np.random.default_rng((config.RANDOM_SEED, self._epoch))
        shard_order = rng.permutation(len(self._shard_sizes)).tolist() if self._shuffle else list(range(len(self._shard_sizes)))
        generator = torch.Generator(device=self._device)

        with ThreadPoolExecutor(max_workers=1) as executor:
            future: Optional[Future] = None

            if self._cpu_buffers is not None:
                future = executor.submit(self._load_shard, shard_order[0], self._cpu_buffers)

            for order_index, shard_index in enumerate(shard_order):
                shard_size = self._shard_sizes[shard_index]

                # Transfer the prefetched shard.
                if self._cpu_buffers is not None and future is not None:
                    future.result()

                    for name, buffer in self._gpu_buffers.items():
                        buffer[:shard_size].copy_(self._cpu_buffers[name][:shard_size])

                    # Prefetch the next shard.
                    if order_index + 1 < len(shard_order):
                        future = executor.submit(self._load_shard, shard_order[order_index + 1], self._cpu_buffers)

                # Load a single shard once.
                elif not self._is_loaded:
                    self._load_shard(shard_index, self._gpu_buffers)
                    self._is_loaded = True

                # Shuffle decisions within the shard.
                permutation = None

                if self._shuffle:
                    generator.manual_seed(int(rng.integers(np.iinfo(np.int64).max)))
                    permutation = torch.randperm(shard_size, generator=generator, device=self._device)

                for start in range(0, shard_size, self._batch_size):
                    end = min(start + self._batch_size, shard_size)

                    if permutation is None:
                        batch = {name: buffer[start:end] for name, buffer in self._gpu_buffers.items()}

                    else:
                        indices = permutation[start:end]
                        batch = {name: buffer.index_select(0, indices) for name, buffer in self._gpu_buffers.items()}

                    # Unpack and copy the batch.
                    yield (
                        self._unpack_bits(batch["state"], self._state_shape),
                        batch["action"].long(),
                        self._unpack_bits(batch["legal_action"], [config.NUM_ACTIONS]),
                        batch["key"].clone(),
                    )

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for shuffling."""
        self._epoch = epoch

    def decode_keys(self, keys: torch.Tensor) -> np.ndarray:
        """Decode the decision keys."""
        return keys.cpu().numpy().view(np.dtype(config.DECISION_KEY_DTYPE))

    def _allocate_buffers(self, capacity: int, device: torch.device) -> dict[str, torch.Tensor]:
        """Allocate the shard buffers."""
        state_bytes = math.ceil(math.prod(self._state_shape) / 8)
        legal_action_bytes = math.ceil(config.NUM_ACTIONS / 8)
        pin_memory = device.type == "cpu"

        return {
            "state": torch.empty((capacity, state_bytes), dtype=torch.uint8, device=device, pin_memory=pin_memory),
            "action": torch.empty(capacity, dtype=torch.uint8, device=device, pin_memory=pin_memory),
            "legal_action": torch.empty((capacity, legal_action_bytes), dtype=torch.uint8, device=device, pin_memory=pin_memory),
            "key": torch.empty(capacity, dtype=torch.int64, device=device, pin_memory=pin_memory),
        }

    def _load_shard(self, shard_index: int, buffers: dict[str, torch.Tensor]) -> None:
        """Load a shard."""
        shard_size = self._shard_sizes[shard_index]

        for name, buffer in buffers.items():
            array = np.load(self._split_dir / config.SHARD_FILE_NAME.format(name=name, shard_index=shard_index))

            # Convert decision keys.
            if name == "key":
                array = array.view(np.int64)

            buffer[:shard_size].copy_(torch.from_numpy(array))

    def _unpack_bits(self, packed: torch.Tensor, shape: list[int]) -> torch.Tensor:
        """Unpack the packed bits."""
        bits = (packed.unsqueeze(-1) & self._bit_masks) != 0

        return bits.reshape(packed.shape[0], -1)[:, : math.prod(shape)].reshape(-1, *shape)
