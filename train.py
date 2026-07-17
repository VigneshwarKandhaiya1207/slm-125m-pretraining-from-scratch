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


def get_lr(tokens_seen: int, warmup_tokens: int, total_tokens: int,
           lr: float, min_lr: float) -> float:
    """Linear warmup over warmup_tokens, then cosine decay to min_lr."""
    if tokens_seen < warmup_tokens:
        return lr * tokens_seen / max(1, warmup_tokens)
    if tokens_seen >= total_tokens:
        return min_lr
    ratio = (tokens_seen - warmup_tokens) / max(1, total_tokens - warmup_tokens)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (lr - min_lr)


def configure_optimizer(model, weight_decay: float, lr: float, betas):
    """AdamW with weight decay only on >=2D params (matmuls/embeddings' weight
    matrices), never on norms/biases (nanoGPT convention)."""
    import torch

    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(betas))


def build_model():
    """Instantiate LlamaForCausalLM from config.MODEL (125.8M params)."""
    from transformers import LlamaConfig, LlamaForCausalLM

    import config

    llama_cfg = LlamaConfig(**config.MODEL.to_llama_kwargs())
    return LlamaForCausalLM(llama_cfg)


def evaluate(model, val_dataset, micro_batch, device, world_size, rank,
             max_batches=None):
    """Return (mean_cross_entropy, perplexity) over val windows.

    Batches are equal-sized (micro_batch x seq_len), so a simple mean of
    per-batch losses is the token-weighted mean. Reductions are summed across
    ranks so every rank returns the same global number.
    """
    import torch

    model.eval()
    loss_sum = torch.zeros(1, device=device)
    n_batches = torch.zeros(1, device=device)
    with torch.no_grad():
        for i, x in enumerate(iter_windows(val_dataset, micro_batch, world_size,
                                           rank, seed=0, device=device)):
            if max_batches is not None and i >= max_batches:
                break
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(input_ids=x, labels=x)
            loss_sum += out.loss.float()
            n_batches += 1
    if world_size > 1:
        torch.distributed.all_reduce(loss_sum)
        torch.distributed.all_reduce(n_batches)
    model.train()
    mean_loss = (loss_sum / torch.clamp(n_batches, min=1)).item()
    return mean_loss, math.exp(mean_loss)
