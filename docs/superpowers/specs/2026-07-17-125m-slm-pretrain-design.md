# 125M SLM: Data Pipeline + Pretraining — Design Spec

**Date**: 2026-07-17
**Status**: Approved for planning
**Scope**: Reproduce the 125M legal/financial SLM training corpus (Phases 0–4, from
`REPLICATION_GUIDE.md`) **and** add GPU pretraining (Phase 5) + validation (Phase 6),
which the guide leaves out.

---

## 1. Goals & constraints

1. **Correctness first**: reach the lowest achievable validation perplexity for a
   compute-optimal 125M model by getting the training loop right — not by adding
   compute or changing the fixed data mix.
2. **Minimize total wall-clock** of dataset creation + pretraining.
3. **Plan and cap total cost**. Budget ceiling `BUDGET_CAP_USD = 40`; realistic
   spend ~$6.
4. **Train exactly 1 epoch** over the ~2.19B-token corpus.

### Fixed decisions (already made)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Phases 0–4 code | **Verbatim** from `REPLICATION_GUIDE.md` §5 | Thresholds/mix are measured & fixed; do not re-derive. |
| Pretrain hardware | **2× H100** (Modal) | High MFU, minimal comm overhead for a 125M model; ~35–40 min, ~$5–6. |
| Training stack | **Custom nanoGPT-style loop** | `TrainConfig` is token-based & the corpus is packed uint16 `.bin` windows — a natural 1:1 fit. |
| App layout | **One `modal_app.py`** | Phase-5 GPU function added to the existing app, not a separate file. |
| GPU-run gate | **Overfit smoke test** | Prove the loop before the full paid run. |

---

## 2. Architecture

Everything runs on **Modal**. A single persistent Volume `slm-125m` (mounted at
`/data`) holds every durable artifact. One `modal_app.py` defines all functions;
Phases 0–4 use a CPU image, Phase 5 uses a GPU image.

### On-Volume layout

```
/data/clean/<source>/shard-XX.txt      Phase 1: cleaned text, one doc per line
/data/corpus/<source>/shard-XX.txt     Phase 2: deduped + decontaminated corpus
/data/tokenizer/                       Phase 3: 16K byte-level BPE tokenizer
/data/tokens/train/*.bin               Phase 4: 99% packed uint16 windows
/data/tokens/val/*.bin                 Phase 4: 1% packed uint16 windows
/data/tokens/index.json                Phase 4: counts + dtype + seq_len
/data/checkpoints/ckpt.pt              Phase 5: resumable checkpoint (NEW)
/data/checkpoints/base/                Phase 5: final model + tokenizer (NEW)
/data/checkpoints/metrics.jsonl        Phase 5: step/loss/ppl/lr/MFU log (NEW)
```

### Local files

- `config.py` — single source of truth (verbatim from guide §5.1).
- `cleaning.py` — deterministic 6-step cleaning chain (verbatim §5.2).
- `dedup.py` — dedup + decontamination helpers (verbatim §5.3).
- `modal_app.py` — Modal app: CPU functions verbatim (§5.4) **plus** a new GPU
  training function and image (Phase 5).
- `train.py` — nanoGPT-style training loop, imported by the Phase-5 Modal function (NEW).
- `tests/` — local pytest unit tests for `cleaning.py`, `dedup.py`, `config.py` (NEW).

---

## 3. Phase breakdown, time & cost

| Phase | Name | Compute | Produces | Est. time | Est. cost |
|-------|------|---------|----------|-----------|-----------|
| A | Setup + write 4 files | local | source files, `.env.local`, Volume | ~10 min (dev) | $0 |
| 0 | Smoke + measure | CPU | yield confirmation | ~3 min | ~$0 |
| 1 | Clean | CPU ×16 | `/data/clean/*` | ~5 min | ~$0.05 |
| 2 | Dedup + decontam | CPU fan-out | `/data/corpus/*` | ~6 min | ~$0.05 |
| 3 | Train tokenizer | CPU (8-core) | `/data/tokenizer/` | ~4 min | ~$0.03 |
| 4 | Tokenize + pack | CPU ×14 | `/data/tokens/*` | ~10 min | ~$0.05 |
| 5 | **Pretrain (NEW)** | **2× H100** | `/data/checkpoints/*` | ~35–40 min | ~$5–6 |
| 6 | **Validate + report (NEW)** | 1× H100 (short) | perplexity, samples | ~5 min | ~$0.5 |

**Total: ~1.5–2 hr wall-clock (mostly unattended), ~$6.** Well under the $40 cap.

### Wall-clock minimization strategy

- Data phases are already fanned out one-worker-per-shard; run them back-to-back.
- **Dev-time overlap**: write and unit-test `train.py` + the overfit gate *while* the
  data phases run. Phase 5 compute cannot start until tokens exist, but the code can
  be ready and validated by then.
- Pre-build the GPU image once (Modal caches layers) so the first GPU boot is fast.
- `torch.compile` first-step cost (~1–2 min) is amortized across ~4,177 steps.

### Cost accounting

Phases 0–4 CPU spend is ~$0.18 total (per the guide). Phase 5 dominates at ~$5–6.
Check actual spend after each GPU phase with `modal billing report`.

---

## 4. Phase 5 — Pretraining design (NEW)

### 4.1 Model & data

- **Model**: `transformers.LlamaForCausalLM` built from `config.MODEL.to_llama_kwargs()`
  (125,847,552 params, tied embeddings, vocab 16384, 12L/768d/12h, ctx 1024).
- **Data loading**: `np.memmap` (dtype uint16) over all `/data/tokens/train/*.bin`.
  Each file is a flat array of length `n_windows * 1024`. A batch samples window
  indices and reads 1024-token windows. Each window is fed as
  `input_ids = labels = window`; `LlamaForCausalLM` shifts internally → loss on 1023
  positions. Validation uses all `/data/tokens/val/*.bin`.
- Multiple `.bin` files per split are handled as a list of memmaps with a global
  window index `(file_idx, window_idx)`.

### 4.2 Distributed & precision

- **2× H100** with raw **torch DDP** (data parallel). No FSDP/tensor-parallel — the
  model is small.
- **bf16 autocast** for forward/backward; fp32 AdamW master optimizer state.
- **`torch.compile`** on the model.
- DDP `no_sync()` on all but the last grad-accum micro-step (avoids redundant
  all-reduce; no correctness cost).

### 4.3 Schedule (maps 1:1 to `config.TrainConfig`)

| Quantity | Value | Derivation |
|----------|-------|------------|
| `global_batch_tokens` | 524,288 | fixed in config |
| micro-batch / GPU | 32 windows × 1024 = 32,768 tok | `micro_batch_size` |
| tokens / micro-step (2 GPUs) | 65,536 | 32,768 × 2 |
| **grad-accum steps** | **8** | 524,288 / 65,536 |
| **steps for 1 epoch** | **~4,177** | 2.19e9 / 524,288 |
| warmup steps | ~381 | `warmup_tokens` 200M / 524,288 |
| LR schedule | linear warmup → cosine `6e-4 → 6e-5` | `lr` / `min_lr` |
| optimizer | AdamW, betas (0.9, 0.95), wd 0.1, grad-clip 1.0 | config |
| checkpoint / log / eval | every 500 / 20 / 1000 steps | config |
| seed | 1337 | config |

### 4.4 Correctness levers ("validate the code" → lowest achievable perplexity)

These prevent leaving perplexity on the table; none change the data or model size.

1. **Selective weight decay**: apply `weight_decay=0.1` only to 2D matmul params;
   exclude norms, biases, and embeddings (nanoGPT convention).
2. **fp32 optimizer state** with betas (0.9, 0.95), grad-clip 1.0.
3. **Correct loss shift**: rely on `LlamaForCausalLM`'s internal shift; never
   double-shift. Verified by the overfit test (§6.2).
4. **Deterministic, seeded** data order per step (seed 1337) for reproducibility.
5. **Val perplexity** = `exp(mean cross-entropy over all val windows)`, computed under
   `model.eval()` + `torch.no_grad()`, gathered across ranks.
6. **LR schedule fidelity**: token-based warmup/decay, not step-approximated, so the
   effective schedule matches the config exactly.

### 4.5 Checkpointing & resumption

- Save `/data/checkpoints/ckpt.pt` (model + optimizer + step + RNG state) every 500
  steps and `volume.commit()`. **Resumable** — survives Modal preemption; restart
  continues from the last checkpoint rather than from zero.
- On completion, export the final model + tokenizer to `/data/checkpoints/base/`.
- Append per-step metrics (step, loss, val_ppl, lr, MFU, tokens_seen) to
  `metrics.jsonl`.

### 4.6 Expected outcome

1 epoch ≈ 2.19B tokens ≈ 17.5 tok/param (near compute-optimal for 125M). Realistic
val perplexity on this legal-heavy corpus is expected in the **~16–27** range; the
**actual measured number is reported**, not promised. Success = a monotonically
decreasing val loss reaching a stable floor, with the correctness levers above in
place.

---

## 5. Phase 6 — Validation & reporting (NEW)

1. **Final val-set perplexity**: one full pass over `/data/tokens/val/*.bin` with the
   final checkpoint; report `exp(mean CE)`.
2. **Sample generations**: 3–5 legal/financial prompts decoded with the trained
   tokenizer to sanity-check coherence.
3. Write a short results summary (final ppl, tokens seen, wall-clock, cost) alongside
   `metrics.jsonl`.

---

## 6. Validation strategy (before the paid GPU run)

Ordered cheapest-first so bugs are caught before spend.

### 6.1 Local unit tests (pytest, CPU, free)

- `python config.py` prints exactly `125,847,552 params (~125.8M)`.
- `cleaning.clean_document`: keep/drop reasons for crafted inputs (too_short,
  repetitive, non_english, ocr, kept).
- `dedup.exact_hash` stability & normalization; `word_ngrams` / `shingles` sizes and
  determinism.

### 6.2 Overfit smoke test (GPU, ~2 min, ~$0.15) — the gate

Train on a single small batch for ~100 steps and assert **loss drops toward ~0**.
This proves forward/backward, loss-shift, and optimizer wiring before the full run.
**Do not launch the full Phase-5 run until this passes.**

### 6.3 Mid-run guardrail

At the first eval (step ~1000): assert loss is finite (not NaN) and val ppl is
below its initialization value. If flat or NaN, stop early rather than waste the run.

### 6.4 Post-run

Full val perplexity (§5.1) + sample generations (§5.2).

---

## 7. Out of scope

- Instruction tuning / RLHF / chat fine-tuning.
- HuggingFace Hub model push (Phase 6 of the original guide, `HF_REPO`) — deferred.
- Changing the data mix, cleaning thresholds, or model architecture.
- Multi-epoch training (this spec is 1 epoch by requirement).

---

## 8. Open risks & mitigations

| Risk | Mitigation |
|------|------------|
| Modal preempts a long GPU run | Resumable checkpoints every 500 steps (§4.5). |
| `casehold/casehold` parquet won't resolve | LexGLUE `case_hold` config covers the same benchmark (guide gotcha #7). |
| Token count drifts from ~2.19B | Phase-4 `index.json` is the source of truth; step count is derived from it, not hard-coded. |
| Low MFU inflates time/cost | `torch.compile` + bf16 + selective DDP sync; verify MFU in `metrics.jsonl` early. |
| Overfit test passes but full run diverges | Mid-run guardrail (§6.3) stops early on NaN/flat loss. |
