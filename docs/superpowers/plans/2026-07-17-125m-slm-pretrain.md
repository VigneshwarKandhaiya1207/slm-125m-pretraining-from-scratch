# 125M SLM: Data Pipeline + Pretraining Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the ~2.19B-token legal/financial corpus (Phases 0–4, verbatim from `REPLICATION_GUIDE.md`) and pretrain a 125M-param Llama SLM for 1 epoch on 2× H100, reporting validation perplexity.

**Architecture:** Everything runs on Modal against one persistent Volume (`slm-125m` at `/data`). Phases 0–4 are CPU functions copied verbatim from the guide. Phase 5 is a new GPU function (`gpu="H100:2"`) running a custom nanoGPT-style DDP loop over the packed uint16 `.bin` windows. Pure/deterministic code (config, cleaning, dedup, LR schedule, data loader) is unit-tested locally; the training loop is gated by a cheap GPU overfit test before the full paid run.

**Tech Stack:** Modal, `transformers` (LlamaForCausalLM), PyTorch (DDP + torch.compile + bf16), NumPy (memmap), `tokenizers`, `datasets`, pytest.

**Source spec:** `docs/superpowers/specs/2026-07-17-125m-slm-pretrain-design.md`

---

## File structure

| File | Responsibility | Source |
|------|----------------|--------|
| `config.py` | Single source of truth (model, mix, budgets, paths, thresholds) | Verbatim, guide §5.1 |
| `cleaning.py` | Deterministic 6-step cleaning chain (pure functions) | Verbatim, guide §5.2 |
| `dedup.py` | Dedup + decontamination helpers (pure functions) | Verbatim, guide §5.3 |
| `modal_app.py` | Modal app: CPU functions (Phases 0–4) **+ new GPU functions (Phase 5/6)** | §5.4 + new |
| `train.py` | nanoGPT-style loop: dataset, LR schedule, optimizer, eval, worker | New |
| `tests/test_config.py` | Param-count assertion | New |
| `tests/test_cleaning.py` | Keep/drop-reason unit tests | New |
| `tests/test_dedup.py` | Hash/n-gram/shingle unit tests | New |
| `tests/test_train.py` | LR schedule + WindowDataset unit tests (no torch needed) | New |

**Prerequisites:** Modal account authenticated (`modal token new` or `modal token set`), `.env.local` present (see guide §3.3). These are manual, one-time, and assumed done before Task 5.

---

### Task 1: Project setup & `config.py`

**Files:**
- Modify: `pyproject.toml`
- Modify: `.gitignore`
- Create: `config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Add dependencies**

Edit `pyproject.toml` `dependencies` to include `numpy`, and add a dev group:

```toml
[project]
name = "vignesh-slm-pretrain"
version = "0.1.0"
description = "125M legal/financial SLM: data pipeline + pretraining"
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
    "modal>=1.5.2",
    "pip>=26.1.2",
    "numpy>=2.0",
]

[dependency-groups]
dev = [
    "pytest>=8.0",
]
```

Then run: `uv sync --group dev`
Expected: resolves and installs numpy + pytest.

- [ ] **Step 2: Ignore secrets and artifacts**

Append to `.gitignore`:

```
# Secrets & local artifacts
.env.local
*.bin
index.json
```

- [ ] **Step 3: Create `config.py` verbatim**

Copy the entire Python code block from `REPLICATION_GUIDE.md` §5.1 (lines 166–333) into `config.py` exactly as written. Do not modify any value.

- [ ] **Step 4: Write the failing param-count test**

Create `tests/test_config.py`:

```python
from config import MODEL, PROJECT


def test_project_name():
    assert PROJECT == "slm-125m"


def test_param_count_is_125_8m():
    # Locked target from the guide's expected output line.
    assert MODEL.approx_params() == 125_847_552


def test_vocab_and_shape():
    assert MODEL.vocab_size == 16_384
    assert MODEL.num_hidden_layers == 12
    assert MODEL.hidden_size == 768
    assert MODEL.num_attention_heads == 12
    assert MODEL.num_key_value_heads == 12
```

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS (config.py already defines everything).

- [ ] **Step 6: Verify the CLI output**

Run: `uv run python config.py`
Expected first two lines:
```
slm-125m
model: 125,847,552 params (~125.8M) | vocab 16384 | 12L/768d/12h kv=12
```

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml uv.lock .gitignore config.py tests/test_config.py
git commit -m "feat: project setup + config.py (125.8M param model, verified)"
```

---

### Task 2: `cleaning.py` + unit tests

**Files:**
- Create: `cleaning.py`
- Create: `tests/test_cleaning.py`

- [ ] **Step 1: Create `cleaning.py` verbatim**

Copy the entire Python code block from `REPLICATION_GUIDE.md` §5.2 (lines 337–486) into `cleaning.py` exactly as written.

- [ ] **Step 2: Write the failing tests**

Create `tests/test_cleaning.py`. These exercise the public `clean_document` result reasons and the helpers. The dictionary file (`/usr/share/dict/words`) is absent on Windows, so `nonword_ratio` returns `0.0` and the OCR gate never fires locally — tests below do not depend on it.

```python
from cleaning import (
    clean_document,
    filter_lines,
    is_repetitive,
    _nonalnum_ratio,
)


def _para(sentence: str, n: int) -> str:
    # Build a long, clean English document above min_doc_chars (600).
    return "\n".join(f"{sentence} number {i} in this record." for i in range(n))


def test_keeps_clean_english_document():
    text = _para("The plaintiff shall bear the burden of proof by a preponderance", 40)
    r = clean_document(text)
    assert r.kept is True
    assert r.reason == "kept"
    assert r.clean_chars > 600


def test_drops_too_short():
    r = clean_document("Short line that is over forty characters long here.")
    assert r.kept is False
    assert r.reason == "too_short"


def test_drops_repetitive():
    text = "\n".join("the quick brown fox the quick brown fox the quick" for _ in range(60))
    r = clean_document(text)
    assert r.kept is False
    assert r.reason in {"repetitive", "too_short"}  # repetition gate should trigger


def test_repetition_detector_direct():
    words = "alpha beta gamma delta " * 50
    assert is_repetitive(words) is True


def test_filter_lines_drops_short_and_symbol_lines():
    text = "ok\n" + ("=" * 80) + "\n" + "This is a sufficiently long clean english line here."
    out = filter_lines(text)
    assert "sufficiently long clean english line" in out
    assert "=" * 80 not in out


def test_nonalnum_ratio_bounds():
    assert _nonalnum_ratio("") == 1.0
    assert _nonalnum_ratio("abcd") == 0.0
    assert 0.0 < _nonalnum_ratio("ab!!") <= 1.0
```

- [ ] **Step 3: Run the tests**

Run: `uv run pytest tests/test_cleaning.py -v`
Expected: PASS. If `test_drops_repetitive` returns `too_short` instead, that is acceptable per the assertion (both are valid drops); the direct `test_repetition_detector_direct` guarantees the repetition gate itself works.

- [ ] **Step 4: Commit**

```bash
git add cleaning.py tests/test_cleaning.py
git commit -m "feat: cleaning.py (verbatim) + unit tests"
```

---

### Task 3: `dedup.py` + unit tests

**Files:**
- Create: `dedup.py`
- Create: `tests/test_dedup.py`

- [ ] **Step 1: Create `dedup.py` verbatim**

Copy the entire Python code block from `REPLICATION_GUIDE.md` §5.3 (lines 490–525) into `dedup.py` exactly as written.

- [ ] **Step 2: Write the failing tests**

Create `tests/test_dedup.py`:

```python
from dedup import normalize, words, exact_hash, word_ngrams, shingles


def test_normalize_collapses_whitespace_and_lowercases():
    assert normalize("  Hello   WORLD \n") == "hello world"


def test_words_extracts_alnum_tokens():
    assert words("Hello, world! 123") == ["hello", "world", "123"]


def test_exact_hash_is_stable_and_normalization_invariant():
    a = exact_hash("The Quick Brown Fox")
    b = exact_hash("the   quick brown   fox")
    assert a == b
    assert isinstance(a, str) and len(a) == 32  # blake2b digest_size=16 -> 32 hex


def test_exact_hash_differs_for_different_text():
    assert exact_hash("alpha beta") != exact_hash("alpha gamma")


def test_word_ngrams_count():
    toks = ["a", "b", "c", "d"]
    grams = word_ngrams(toks, 2)  # (a,b),(b,c),(c,d)
    assert len(grams) == 3


def test_word_ngrams_too_few_tokens_is_empty():
    assert word_ngrams(["a"], 2) == set()


def test_shingles_count_and_type():
    toks = ["a", "b", "c", "d"]
    sh = shingles(toks, 3)  # "a b c", "b c d"
    assert len(sh) == 2
    assert all(isinstance(s, bytes) for s in sh)
```

- [ ] **Step 3: Run the tests**

Run: `uv run pytest tests/test_dedup.py -v`
Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add dedup.py tests/test_dedup.py
git commit -m "feat: dedup.py (verbatim) + unit tests"
```

---

### Task 4: `modal_app.py` (Phases 0–4, verbatim)

**Files:**
- Create: `modal_app.py`

- [ ] **Step 1: Create `modal_app.py` verbatim**

Copy the entire Python code block from `REPLICATION_GUIDE.md` §5.4 (lines 529–1090) into `modal_app.py` exactly as written. This defines the CPU image, Volume, and every Phase 0–4 function and local entrypoint (`smoke_test`, `measure_sources`, `clean_shard`/`clean`, `dedup`, `train_tokenizer`/`tokenizer`, `tokenize_shard`/`tokenize`, `ocr`, etc.). Phase 5 GPU code is added later in Task 14 — do not add it yet.

- [ ] **Step 2: Verify it imports cleanly (no Modal run)**

Run: `uv run python -c "import modal_app; print('ok', modal_app.app.name)"`
Expected: `ok slm-125m`

- [ ] **Step 3: Commit**

```bash
git add modal_app.py
git commit -m "feat: modal_app.py Phases 0-4 (verbatim data pipeline)"
```

---

### Task 5: Phase 0 — smoke test + measure

**Files:** none (remote run only). Prereq: `.env.local` present and Modal authenticated.

- [ ] **Step 1: Load credentials**

Run (bash): `source .env.local && export MODAL_TOKEN_ID MODAL_TOKEN_SECRET`
(PowerShell equivalent if needed: set the three env vars from `.env.local`.)

- [ ] **Step 2: Run the smoke test**

Run: `uv run modal run modal_app.py`
Expected: a `SMOKE TEST SUMMARY` keeping ~9–10 of 10 docs per source.

- [ ] **Step 3: Run the yield measurement**

Run: `uv run modal run modal_app.py::measure`
Expected (approx): `case-law ~0.8B`, `sec ~1.1B`, `fineweb ~11B` available — confirming the legal-first mix.

- [ ] **Step 4: Record cost (informational)**

Run: `uv run modal billing report --json` (or the dated form in guide §7).
Note the near-zero spend. No commit (no file changes).

---

### Task 6: Phase 1 — clean

**Files:** none (remote run only).

- [ ] **Step 1: Run cleaning fan-out**

Run: `uv run modal run modal_app.py::clean --fineweb-shards 5`
Expected: ~16 workers; `PHASE 1 DROP REPORT` with ~718k streamed, ~698k kept (~97%), ~2.68B proxy tokens.

- [ ] **Step 2: Verify output on the Volume**

Run: `uv run modal volume ls slm-125m /clean`
Expected: `case-law/  sec/  fineweb-edu/  phase1_report.json`. No commit.

---

### Task 7: Phase 2 — dedup + decontaminate

**Files:** none (remote run only).

- [ ] **Step 1: Run dedup**

Run: `uv run modal run modal_app.py::dedup`
Expected: MinHash → LSH near-dup → per-shard writer; ~24k CaseHOLD-contaminated removed, corpus ~670k docs, ~2.40B proxy tokens.

- [ ] **Step 2: Verify corpus**

Run: `uv run modal volume ls slm-125m /corpus`
Expected: per-source dirs + `phase2_report.json`. No commit.

---

### Task 8: Phase 3 — train tokenizer

**Files:** none (remote run only).

- [ ] **Step 1: Run tokenizer training**

Run: `uv run modal run modal_app.py::tokenizer`
Expected: `vocab_size=16384` and two `roundtrip=True` lines.

- [ ] **Step 2: Verify tokenizer artifacts**

Run: `uv run modal volume ls slm-125m /tokenizer`
Expected: `tokenizer.json` + config files. No commit.

---

### Task 9: Phase 4 — tokenize + pack + split 99/1

**Files:** none (remote run only).

- [ ] **Step 1: Run tokenization**

Run: `uv run modal run modal_app.py::tokenize`
Expected: `index: train=2.19B tok (~2.14M win), val=22.1M tok (~21.6K win)`.

- [ ] **Step 2: Verify tokens + pull the index**

Run:
```bash
uv run modal volume ls slm-125m /tokens
uv run modal volume get slm-125m /tokens/index.json ./index.json
```
Expected: `train/ val/ index.json`; local `index.json` shows `train_tokens ≈ 2.19e9`, `seq_len: 1024`, `dtype: "uint16"`.

- [ ] **Step 3: Commit the pulled index for the record**

```bash
git add index.json
git commit -m "chore: record Phase 4 token index (2.19B train tokens)"
```
(Note: `.gitignore` ignores `*.bin` and a bare `index.json`; force-add this one copy with `git add -f index.json` if needed.)

---

### Task 10: `train.py` — WindowDataset + batch iterator

**Files:**
- Create: `train.py`
- Modify: `tests/test_train.py` (create)

- [ ] **Step 1: Write the failing dataset test**

Create `tests/test_train.py`. It builds a tiny synthetic `.bin` and checks window reads. Only NumPy is needed (no torch), so it runs locally.

```python
import numpy as np
from pathlib import Path

from train import WindowDataset


def _write_bin(path: Path, n_windows: int, seq_len: int, start: int = 0):
    data = np.arange(start, start + n_windows * seq_len, dtype=np.uint16)
    data.tofile(path)


def test_window_dataset_reads_across_two_files(tmp_path):
    seq_len = 4
    _write_bin(tmp_path / "a.bin", n_windows=3, seq_len=seq_len, start=0)
    _write_bin(tmp_path / "b.bin", n_windows=2, seq_len=seq_len, start=100)
    ds = WindowDataset(str(tmp_path), seq_len)

    assert ds.total_windows == 5
    # First window of file a: [0,1,2,3]
    assert list(ds.get_window(0)) == [0, 1, 2, 3]
    # Last window of file a: [8,9,10,11]
    assert list(ds.get_window(2)) == [8, 9, 10, 11]
    # First window of file b (global index 3): [100,101,102,103]
    assert list(ds.get_window(3)) == [100, 101, 102, 103]


def test_window_dataset_ignores_trailing_partial_window(tmp_path):
    # 9 tokens with seq_len 4 -> 2 full windows, 1 leftover token dropped.
    (np.arange(9, dtype=np.uint16)).tofile(tmp_path / "a.bin")
    ds = WindowDataset(str(tmp_path), 4)
    assert ds.total_windows == 2
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_train.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'train'` (or `WindowDataset` undefined).

- [ ] **Step 3: Write `train.py` with the dataset + iterator**

Create `train.py`. `WindowDataset` and `iter_windows` are the only additions in this task; torch is imported lazily inside `iter_windows` so the pure-NumPy tests do not require torch.

```python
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
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_train.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add train.py tests/test_train.py
git commit -m "feat: train.py WindowDataset + epoch batch iterator (+tests)"
```

---

### Task 11: `train.py` — LR schedule + optimizer groups

**Files:**
- Modify: `train.py`
- Modify: `tests/test_train.py`

- [ ] **Step 1: Write the failing LR schedule tests**

Append to `tests/test_train.py`:

```python
from train import get_lr


def test_lr_warmup_start_is_near_zero():
    assert get_lr(0, 200, 4000, 6e-4, 6e-5) == 0.0


def test_lr_peaks_at_end_of_warmup():
    assert abs(get_lr(200, 200, 4000, 6e-4, 6e-5) - 6e-4) < 1e-12


def test_lr_floor_after_total():
    assert get_lr(5000, 200, 4000, 6e-4, 6e-5) == 6e-5


def test_lr_is_monotonically_decreasing_in_cosine_phase():
    xs = [get_lr(t, 200, 4000, 6e-4, 6e-5) for t in range(200, 4000, 200)]
    assert all(a >= b for a, b in zip(xs, xs[1:]))
    assert xs[0] > xs[-1]
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_train.py -k lr -v`
Expected: FAIL with `get_lr` undefined.

- [ ] **Step 3: Add `get_lr` and `configure_optimizer` to `train.py`**

Append to `train.py`:

```python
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
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_train.py -v`
Expected: PASS (all dataset + LR tests). `configure_optimizer` needs torch and is covered by the GPU overfit test (Task 15), not locally.

- [ ] **Step 5: Commit**

```bash
git add train.py tests/test_train.py
git commit -m "feat: LR schedule + selective-decay optimizer (+schedule tests)"
```

---

### Task 12: `train.py` — model builder + perplexity eval

**Files:**
- Modify: `train.py`

- [ ] **Step 1: Add `build_model` and `evaluate` to `train.py`**

Append to `train.py`. No local test (both require torch + GPU); correctness is exercised by the overfit test (Task 15) and the mid-run guardrail (Task 16).

```python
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
```

- [ ] **Step 2: Sanity import (no run)**

Run: `uv run python -c "import ast; ast.parse(open('train.py').read()); print('train.py parses')"`
Expected: `train.py parses`. (Full import needs torch, which is remote-only — do not import here.)

- [ ] **Step 3: Commit**

```bash
git add train.py
git commit -m "feat: model builder + val-perplexity evaluate()"
```

---

### Task 13: `train.py` — checkpoint helpers + training worker

**Files:**
- Modify: `train.py`

- [ ] **Step 1: Add checkpoint helpers + `train_worker` to `train.py`**

Append to `train.py`. This is the DDP worker launched via `mp.spawn` in Task 14. `overfit=True` trains on a single fixed batch (the Task 15 gate); otherwise it runs one real epoch.

```python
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

    # ---- Overfit gate: one fixed batch, repeated ----
    if overfit:
        x0 = next(iter_windows(train_ds, T.micro_batch_size, 1, 0, 0, device))
        model.train()
        losses = []
        steps = max_steps or 100
        for i in range(steps):
            lr_now = T.lr
            for g in optimizer.param_groups:
                g["lr"] = lr_now
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(input_ids=x0, labels=x0)
            optimizer.zero_grad(set_to_none=True)
            out.loss.backward()
            optimizer.step()
            losses.append(out.loss.item())
            if is_master and i % 10 == 0:
                print(f"[overfit] step {i} loss {out.loss.item():.4f}")
        if world_size > 1:
            torch.distributed.destroy_process_group()
        return {"first_loss": losses[0], "last_loss": losses[-1]}

    # ---- Real 1-epoch training ----
    total_tokens = config.TARGET_TOKENS  # schedule horizon (config target)
    epoch_seed = T.seed
    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro = 0
    for x in iter_windows(train_ds, T.micro_batch_size, world_size, rank,
                          epoch_seed, device):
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
            print(f"step {step} loss {out.loss.item()*grad_accum:.4f} "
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
        if max_steps and step >= max_steps:
            break

    # Final full-val perplexity + checkpoint.
    vloss, vppl = evaluate(model, val_ds, T.micro_batch_size, device,
                           world_size, rank)
    if is_master:
        _save_checkpoint(ckpt_path, raw_model, optimizer, step, tokens_seen)
        print(f"[final] step {step} val_loss {vloss:.4f} val_ppl {vppl:.2f}")
    if world_size > 1:
        torch.distributed.destroy_process_group()
    return {"step": step, "val_loss": vloss, "val_ppl": vppl}
```

- [ ] **Step 2: Sanity parse**

Run: `uv run python -c "import ast; ast.parse(open('train.py').read()); print('ok')"`
Expected: `ok`.

- [ ] **Step 3: Commit**

```bash
git add train.py
git commit -m "feat: DDP training worker + resumable checkpoints + overfit path"
```

---

### Task 14: `modal_app.py` — GPU image + Phase 5/6 functions

**Files:**
- Modify: `modal_app.py`

- [ ] **Step 1: Append the GPU image and functions to `modal_app.py`**

Add at the end of `modal_app.py` (after the existing Phase 0–4 code). `train.py` is added to the image via `add_local_python_source`, so extend the image build accordingly.

```python
# ---- Phase 5/6: GPU pretraining (NEW) ----
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "numpy==2.1.3",
    )
    .add_local_python_source("config", "cleaning", "dedup", "train")
)

PRETRAIN_TIMEOUT = 60 * 90


@app.function(image=gpu_image, gpu="H100:1", volumes=VOLUMES, timeout=60 * 20)
def overfit_test(steps: int = 100) -> dict:
    """Gate before the paid run: loss on a single fixed batch must collapse."""
    import train

    result = train.train_worker(0, 1, resume=False, max_steps=steps, overfit=True)
    print(f"[overfit] first={result['first_loss']:.4f} last={result['last_loss']:.4f}")
    assert result["last_loss"] < 0.5, (
        f"overfit failed: last loss {result['last_loss']:.4f} >= 0.5 "
        "-> training loop is wired incorrectly")
    print("OVERFIT GATE PASSED")
    return result


@app.function(image=gpu_image, gpu="H100:2", volumes=VOLUMES,
              timeout=PRETRAIN_TIMEOUT)
def pretrain(resume: bool = True, max_steps: int = 0) -> dict:
    import torch.multiprocessing as mp

    import train  # module (not the local entrypoint below)

    world_size = 2
    mp.spawn(train.train_worker,
             args=(world_size, resume, max_steps, False),
             nprocs=world_size, join=True)
    volume.commit()
    return {"status": "done"}


@app.function(image=gpu_image, gpu="H100:1", volumes=VOLUMES, timeout=60 * 20)
def final_eval() -> dict:
    """Full val-set perplexity from the saved checkpoint + sample generations."""
    import torch
    from transformers import AutoTokenizer

    import train

    device = "cuda:0"
    model = train.build_model().to(device)
    ckpt = torch.load(config.RESUME_CKPT_PATH, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    val_ds = train.WindowDataset(config.VAL_TOKENS_DIR, config.SEQ_LEN)
    vloss, vppl = train.evaluate(model, val_ds, config.TRAIN.micro_batch_size,
                                 device, 1, 0)
    print(f"[final_eval] full val_loss={vloss:.4f} val_ppl={vppl:.2f} "
          f"(step {ckpt['step']}, {ckpt['tokens_seen']/1e9:.2f}B tokens)")

    tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
    model.eval()
    prompts = [
        "The plaintiff shall bear the burden of",
        "Pursuant to the terms of this Agreement, the Company",
        "The Securities and Exchange Commission requires that",
    ]
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=40, do_sample=False)
        print(f"\nPROMPT: {p}\n-> {tok.decode(out[0], skip_special_tokens=True)}")

    # Export final model + tokenizer for reuse.
    import os
    os.makedirs(config.BASE_CKPT_DIR, exist_ok=True)
    model.save_pretrained(config.BASE_CKPT_DIR)
    tok.save_pretrained(config.BASE_CKPT_DIR)
    volume.commit()
    return {"val_loss": vloss, "val_ppl": vppl, "step": int(ckpt["step"])}


@app.local_entrypoint()
def overfit(steps: int = 100):
    overfit_test.remote(steps)


@app.local_entrypoint()
def run_train(resume: bool = True, max_steps: int = 0):
    pretrain.remote(resume, max_steps)


@app.local_entrypoint()
def evaluate():
    final_eval.remote()
```

Note: the local entrypoint is deliberately named `run_train` (not `train`) so it never shadows the imported `train` module. Each remote function that needs the module imports it locally (`import train`), keeping module resolution unambiguous regardless of entrypoint names.

- [ ] **Step 2: Verify it still imports**

Run: `uv run python -c "import modal_app; print('ok')"`
Expected: `ok` (torch is not imported at module load — only inside functions).

- [ ] **Step 3: Commit**

```bash
git add modal_app.py
git commit -m "feat: Phase 5/6 GPU functions (overfit gate, 2xH100 pretrain, final eval)"
```

---

### Task 15: Overfit smoke test (THE GATE)

**Files:** none (remote run only). Prereq: Tasks 5–9 complete (tokens exist on Volume).

- [ ] **Step 1: Run the overfit gate**

Run: `uv run modal run modal_app.py::overfit`
Expected: `[overfit] step 0 loss ~9-11` decreasing to `< 0.5`, then `OVERFIT GATE PASSED`.

- [ ] **Step 2: If it fails, stop and debug**

A last loss `>= 0.5` means the loop is mis-wired (loss shift, optimizer groups, dtype). Do NOT launch Task 16. Fix `train.py` and re-run this task. No commit unless code changes were made.

---

### Task 16: Full Phase 5 pretraining run (2× H100, 1 epoch)

**Files:** none (remote run only). Prereq: Task 15 passed.

- [ ] **Step 1: (Optional) short dry-run to confirm multi-GPU wiring**

Run: `uv run modal run modal_app.py::run_train --max-steps 50`
Expected: `grad_accum=8`, step logs every 20, one `[eval]` skipped (eval at 1000), a checkpoint saved. Confirms 2× H100 DDP works before the full run.

- [ ] **Step 2: Launch the full 1-epoch run**

Run: `uv run modal run modal_app.py::run_train`
Expected: ~4,177 steps; periodic `[eval] val_ppl` **decreasing**; checkpoints every 500 steps; `[final] val_ppl` printed. Wall-clock ~35–40 min.

- [ ] **Step 3: Mid-run guardrail check**

At the first `[eval]` (step 1000): val loss must be finite and `val_ppl` well below the initialization value (~vocab-size-order, i.e. thousands). If NaN or flat, cancel (`Ctrl-C`), inspect, and restart — the run resumes from the last checkpoint automatically.

- [ ] **Step 4: Record cost**

Run the `modal billing report` command from guide §7. Expected incremental spend ~$5–6. No commit (remote artifacts only).

---

### Task 17: Phase 6 — final validation, report, and results doc

**Files:**
- Create: `docs/superpowers/results/2026-07-17-pretrain-results.md`

- [ ] **Step 1: Run the final evaluation**

Run: `uv run modal run modal_app.py::evaluate`
Expected: `[final_eval] full val_ppl=<X>` plus 3 greedy generations that are grammatical legal/financial text, and the model exported to `/data/checkpoints/base/`.

- [ ] **Step 2: Pull the metrics log**

Run: `uv run modal volume get slm-125m /checkpoints/metrics.jsonl ./metrics.jsonl`
Expected: one JSON line per eval showing `val_ppl` trending down.

- [ ] **Step 3: Write the results doc**

Create `docs/superpowers/results/2026-07-17-pretrain-results.md` filling in the actual numbers from Steps 1–2:

```markdown
# 125M SLM Pretraining — Results (2026-07-17)

- **Corpus:** 2.19B train tokens / 22.1M val tokens (case-law ~40% / sec ~40% / web ~20%)
- **Model:** 125,847,552 params (Llama, 12L/768d/12h, ctx 1024, vocab 16384)
- **Run:** 1 epoch, 2× H100, ~<STEPS> steps, ~<MINUTES> min wall-clock
- **Final validation perplexity:** <X.XX>  (val_loss <Y.YYYY>)
- **Cost:** data ~$0.18 + pretrain ~$<Z>  = ~$<TOTAL>  (cap $40)
- **val_ppl curve:** see `metrics.jsonl` — <one line on the trend>
- **Sample generations:** <paste 1-2 of the greedy completions>

## Notes
<Anything notable: MFU observed, whether torch.compile engaged, any preemption/resume.>
```

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/results/2026-07-17-pretrain-results.md
git commit -m "docs: record final pretraining results (val perplexity + cost)"
```

---

## Self-review notes

- **Spec coverage:** Phases 0–4 (Tasks 4–9), Phase 5 pretrain design §4 (Tasks 10–14, 16), correctness levers §4.4 (selective decay Task 11, no_sync/loss-shift/seed Task 13, val-ppl Task 12), checkpointing §4.5 (Task 13), Phase 6 §5 (Task 17), validation strategy §6 (local tests Tasks 1–3/10–11, overfit gate Task 15, mid-run guardrail Task 16, post-run Task 17). Cost/time plan §3 recorded in Tasks 5/16/17.
- **Grad-accum consistency:** `global_batch_tokens 524288 / (micro_batch 32 × seq_len 1024 × world_size 2) = 8`, asserted at runtime in Task 13 and expected in Task 16 Step 1.
- **Name consistency:** `WindowDataset`, `iter_windows`, `get_lr`, `configure_optimizer`, `build_model`, `evaluate`, `train_worker` are defined once (Tasks 10–13) and referenced with identical signatures in `modal_app.py` (Task 14).
- **Deferred/known trade-off:** schedule horizon uses `config.TARGET_TOKENS` (2.5B) as the cosine denominator while 1 epoch covers ~2.19B, so LR lands slightly above `min_lr` at the end — intentional (matches the config's stated target-token schedule); noted here so it is not "fixed" by mistake.
```
