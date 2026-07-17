"""nanoGPT-style pretraining for the 125M SLM (Phase 5)."""

from __future__ import annotations

import glob
import math
import os

import numpy as np


class WindowDataset:
    """Read-only view over packed uint16 windows across all *.bin in a dir."""

    def __init__(self, data_dir: str, seq_len: int):
        self.seq_len = seq_len
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.bin")))
        if not self.files:
            raise FileNotFoundError(f"no .bin files in {data_dir}")
        self.memmaps: list[np.memmap] = []
        counts: list[int] = []
        for path in self.files:
            n_tokens = os.path.getsize(path) // 2  # uint16 -> 2 bytes
            n_windows = n_tokens // seq_len        # drop trailing partial window
            mm = np.memmap(path, dtype=np.uint16, mode="r",
                           shape=(n_windows, seq_len))
            self.memmaps.append(mm)
            counts.append(n_windows)
        self.window_counts = counts
        self.total_windows = int(sum(counts))
        self._cum = np.cumsum([0] + counts)

    def get_window(self, global_idx: int) -> np.ndarray:
        file_idx = int(np.searchsorted(self._cum, global_idx, side="right") - 1)
        local_idx = global_idx - int(self._cum[file_idx])
        return np.asarray(self.memmaps[file_idx][local_idx])


def iter_windows(dataset: "WindowDataset", micro_batch: int, world_size: int,
                 rank: int, seed: int, device):
    """Yield LongTensor (micro_batch, seq_len) batches for one full epoch.

    A seeded permutation of all window indices is split evenly across ranks so
    the union of ranks covers the whole corpus exactly once (1 epoch). The
    trailing remainder that does not divide evenly is dropped.
    """
    import torch

    rng = np.random.default_rng(seed)
    perm = rng.permutation(dataset.total_windows)
    per_rank = dataset.total_windows // world_size
    perm = perm[: per_rank * world_size].reshape(world_size, per_rank)
    my = perm[rank]
    for start in range(0, per_rank - micro_batch + 1, micro_batch):
        idx = my[start : start + micro_batch]
        windows = np.stack([dataset.get_window(int(i)) for i in idx])
        x = torch.from_numpy(windows.astype(np.int64))
        yield x.to(device, non_blocking=True)
