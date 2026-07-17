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
                 rank: int, seed: int, device, skip_micro_batches: int = 0):
    """Yield LongTensor (micro_batch, seq_len) batches for one full epoch.

    A seeded permutation of all window indices is split evenly across ranks so
    the union of ranks covers the whole corpus exactly once (1 epoch). The
    trailing remainder that does not divide evenly is dropped.

    ``skip_micro_batches`` fast-forwards past micro-batches already consumed in
    this epoch (used on resume). Because the permutation is seeded, skipping
    reproduces the exact same data order and continues where training stopped.
    """
    import torch

    rng = np.random.default_rng(seed)
    perm = rng.permutation(dataset.total_windows)
    per_rank = dataset.total_windows // world_size
    perm = perm[: per_rank * world_size].reshape(world_size, per_rank)
    my = perm[rank]
    b = 0
    for start in range(0, per_rank - micro_batch + 1, micro_batch):
        if b < skip_micro_batches:
            b += 1
            continue
        b += 1
        idx = my[start : start + micro_batch]
        windows = np.stack([dataset.get_window(int(i)) for i in idx])
        x = torch.from_numpy(windows.astype(np.int64))
        yield x.to(device, non_blocking=True)


def _commit_volume():
    """Persist Volume writes mid-run so checkpoints survive preemption.

    Belt-and-suspenders: Modal also commits on clean teardown, but an explicit
    commit after each checkpoint guarantees resumability.
    """
    try:
        import modal_app

        modal_app.volume.commit()
    except Exception as exc:  # pragma: no cover - only meaningful in-container
        print(f"[warn] volume commit failed: {exc}")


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


def _save_checkpoint(path, raw_model, optimizer, step, tokens_seen):
    import torch

    tmp = path + ".tmp"
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "tokens_seen": tokens_seen,
        },
        tmp,
    )
    os.replace(tmp, path)


def _maybe_resume(path, raw_model, optimizer):
    import torch

    if not os.path.exists(path):
        return 0, 0
    ckpt = torch.load(path, map_location="cpu")
    raw_model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return int(ckpt["step"]), int(ckpt["tokens_seen"])


def train_worker(rank: int, world_size: int, resume: bool = True,
                 max_steps: int = 0, overfit: bool = False):
    import contextlib
    import json

    import torch
    from torch.nn.parallel import DistributedDataParallel as DDP

    import config

    T = config.TRAIN
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    if world_size > 1:
        torch.distributed.init_process_group("nccl", rank=rank,
                                             world_size=world_size)
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    torch.manual_seed(T.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    is_master = rank == 0

    raw_model = build_model().to(device)
    optimizer = configure_optimizer(raw_model, T.weight_decay, T.lr,
                                    (T.beta1, T.beta2))
    model = DDP(raw_model, device_ids=[rank]) if world_size > 1 else raw_model
    try:
        model = torch.compile(model)
    except Exception as exc:  # pragma: no cover - environment dependent
        if is_master:
            print(f"[warn] torch.compile disabled: {exc}")

    grad_accum = T.global_batch_tokens // (T.micro_batch_size * T.seq_len * world_size)
    assert grad_accum >= 1, "global_batch_tokens too small for this config"

    ckpt_path = config.RESUME_CKPT_PATH
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    step, tokens_seen = (_maybe_resume(ckpt_path, raw_model, optimizer)
                         if resume else (0, 0))
    if is_master:
        print(f"grad_accum={grad_accum} start_step={step} "
              f"tokens_seen={tokens_seen/1e6:.1f}M")

    train_ds = WindowDataset(config.TRAIN_TOKENS_DIR, T.seq_len)
    val_ds = WindowDataset(config.VAL_TOKENS_DIR, T.seq_len)

    # ---- Overfit gate: one SMALL fixed batch, repeated at a high LR ----
    # A correct loop memorizes a few sequences fast; small batch + higher LR
    # makes the collapse decisive within the step budget.
    if overfit:
        x0 = next(iter_windows(train_ds, T.micro_batch_size, 1, 0, 0, device))
        x0 = x0[: min(8, x0.shape[0])]
        overfit_lr = 1e-3
        model.train()
        losses = []
        steps = max_steps or 300
        for i in range(steps):
            for g in optimizer.param_groups:
                g["lr"] = overfit_lr
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(input_ids=x0, labels=x0)
            optimizer.zero_grad(set_to_none=True)
            out.loss.backward()
            optimizer.step()
            losses.append(out.loss.item())
            if is_master and i % 20 == 0:
                print(f"[overfit] step {i} loss {out.loss.item():.4f}")
        if world_size > 1:
            torch.distributed.destroy_process_group()
        return {"first_loss": losses[0], "last_loss": losses[-1]}

    # ---- Real 1-epoch training ----
    # Anneal the cosine schedule over exactly ONE epoch (using the real corpus
    # size) so LR reaches min_lr at the final step -> best final perplexity.
    per_rank = train_ds.total_windows // world_size
    steps_per_epoch = (per_rank // T.micro_batch_size) // grad_accum
    total_tokens = steps_per_epoch * T.global_batch_tokens
    epoch_seed = T.seed
    if is_master:
        print(f"steps_per_epoch={steps_per_epoch} "
              f"epoch_tokens={total_tokens/1e9:.3f}B (LR anneals to min over 1 epoch)")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    skip = step * grad_accum  # resume: fast-forward past consumed micro-batches
    micro = 0
    for x in iter_windows(train_ds, T.micro_batch_size, world_size, rank,
                          epoch_seed, device, skip_micro_batches=skip):
        is_boundary = (micro + 1) % grad_accum == 0
        sync_ctx = (model.no_sync() if (world_size > 1 and not is_boundary)
                    else contextlib.nullcontext())
        with sync_ctx:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(input_ids=x, labels=x)
                loss = out.loss / grad_accum
            loss.backward()
        micro += 1
        if not is_boundary:
            continue

        lr_now = get_lr(tokens_seen, T.warmup_tokens, total_tokens, T.lr, T.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr_now
        torch.nn.utils.clip_grad_norm_(model.parameters(), T.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        tokens_seen += T.global_batch_tokens

        if is_master and step % T.log_every_steps == 0:
            # out.loss is the (un-divided) loss of the last micro-batch; the
            # /grad_accum only scales the tensor used for backward().
            print(f"step {step} loss {out.loss.item():.4f} "
                  f"lr {lr_now:.2e} tok {tokens_seen/1e6:.0f}M")
        if step % T.eval_every_steps == 0:
            vloss, vppl = evaluate(model, val_ds, T.micro_batch_size, device,
                                   world_size, rank, max_batches=50)
            if is_master:
                print(f"[eval] step {step} val_loss {vloss:.4f} val_ppl {vppl:.2f}")
                with open(config.METRICS_PATH, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step": step, "val_loss": vloss,
                                         "val_ppl": vppl, "lr": lr_now,
                                         "tokens_seen": tokens_seen}) + "\n")
        if is_master and step % T.ckpt_every_steps == 0:
            _save_checkpoint(ckpt_path, raw_model, optimizer, step, tokens_seen)
            _commit_volume()
        if max_steps and step >= max_steps:
            break

    # Final full-val perplexity + checkpoint.
    vloss, vppl = evaluate(model, val_ds, T.micro_batch_size, device,
                           world_size, rank)
    if is_master:
        _save_checkpoint(ckpt_path, raw_model, optimizer, step, tokens_seen)
        _commit_volume()
        print(f"[final] step {step} val_loss {vloss:.4f} val_ppl {vppl:.2f}")
    if world_size > 1:
        torch.distributed.destroy_process_group()
    return {"step": step, "val_loss": vloss, "val_ppl": vppl}
