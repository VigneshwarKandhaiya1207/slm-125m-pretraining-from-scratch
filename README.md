# legal-slm-125m — a 125M legal/financial LM, trained from scratch

Build a **125.8M-parameter Llama language model from zero** — data pipeline, tokenizer,
1-epoch pretraining, evaluation, a public HuggingFace model, and a live web demo — all on
free tiers for roughly **$8** of compute.

| | |
|---|---|
| **Model** | 125,847,552 params · Llama · 12L / 768d / 12h · ctx 1024 · vocab 16,384 |
| **Corpus** | 1.97B train tokens (case-law 36% / SEC 40% / web 24%), 19.9M val |
| **Result** | **validation perplexity 10.67** (1 epoch, ~15.7 tokens/param) |
| **Compute** | data on CPU (~$0.18) + 2× H100 pretraining (~$6–7) on Modal |
| **Live demo** | static site on Vercel → Modal `/generate` endpoint (scales to zero) |
| **Weights** | https://huggingface.co/VigneshwarKandhaiya/legal-slm-125m-base |

Design, plan, and results write-ups live in [`docs/superpowers/`](docs/superpowers/).

---

## Table of contents

1. [How it works](#how-it-works)
2. [Repository layout](#repository-layout)
3. [Prerequisites](#prerequisites)
4. [One-time setup](#one-time-setup)
5. [Replication — phase by phase](#replication--phase-by-phase)
6. [Deploy the live demo](#deploy-the-live-demo)
7. [Results](#results)
8. [Cost & wall-clock](#cost--wall-clock)
9. [Gotchas & lessons](#gotchas--lessons)
10. [Future work](#future-work)

---

## How it works

Everything runs on **Modal** against one persistent Volume (`slm-125m`, mounted at `/data`).
The build is split into phases, each a Modal function fanned out one worker per shard:

```
Phase 0  smoke + measure      confirm datasets & per-source token yields
Phase 1  clean                stream + 6-step deterministic cleaning      -> /data/clean
Phase 2  dedup + decontam     MinHash/LSH + exact-hash + 13-gram strip     -> /data/corpus
Phase 3  tokenizer            train 16K byte-level BPE on the corpus       -> /data/tokenizer
Phase 4  tokenize + pack      encode to uint16 1024-token windows, 99/1    -> /data/tokens
Phase 5  pretrain             1 epoch, 2× H100, DDP + bf16 + torch.compile -> /data/checkpoints
Phase 6  evaluate + publish   val perplexity, samples, export, push to HF
Phase 6b demo                 Modal inference endpoint + static Vercel site
```

The core source files are the single source of truth:

- `config.py` — model, data mix, budgets, paths, and all thresholds. **Everything imports from here.**
- `cleaning.py` — deterministic 6-step cleaning chain (pure functions).
- `dedup.py` — dedup + decontamination helpers (pure functions).
- `modal_app.py` — the Modal app: images, Volume, and one function per phase.
- `train.py` — nanoGPT-style training loop (dataset, LR schedule, optimizer, eval, DDP worker).

---

## Repository layout

```
config.py              single source of truth
cleaning.py            cleaning pipeline
dedup.py               dedup + decontamination helpers
modal_app.py           Modal app: data pipeline + GPU training + inference endpoint
train.py               training loop (imported by the Modal GPU functions)
tests/                 local pytest (config, cleaning, dedup, LR schedule, dataset)
site/index.html        static demo site (deployed to Vercel)
docs/superpowers/
  specs/    ...-design.md    the approved design
  plans/    ...-plan.md      the task-by-task implementation plan
  results/  ...-results.md   final metrics + notes
REPLICATION_GUIDE.md   the original Phases 0-4 brief (verbatim source for the 4 files)
web/                   (superseded) earlier Next.js attempt — safe to delete
```

On-Volume artifacts the runs produce:

```
/data/clean/<source>/shard-XX.txt      Phase 1
/data/corpus/<source>/shard-XX.txt     Phase 2
/data/tokenizer/                       Phase 3
/data/tokens/{train,val}/*.bin         Phase 4
/data/tokens/index.json                Phase 4  (counts + dtype + seq_len)
/data/checkpoints/ckpt.pt              Phase 5  (resumable checkpoint)
/data/checkpoints/metrics.jsonl        Phase 5  (per-eval loss/ppl/lr)
/data/checkpoints/base/                Phase 6  (final model + tokenizer, HF format)
```

---

## Prerequisites

- **Python 3.12** and [**uv**](https://docs.astral.sh/uv/) (`pip install uv`).
- A **Modal account** (free tier includes monthly credits — the whole project fits inside them).
- A **HuggingFace account** + a **write token** (only needed to publish the model in Phase 6).
- **Node.js** + the Vercel CLI (`npx vercel`) — only for the demo site.
- No GPU needed locally; all GPU work runs on Modal.

---

## One-time setup

```bash
# 1. install deps (runtime + dev/test)
uv sync --group dev

# 2. authenticate Modal (opens a browser)
uv run modal token new
#    ...or non-interactively:
# uv run modal token set --token-id ak-XXXX --token-secret as-XXXX

# 3. (optional) create the Volume explicitly; the app also creates it on first use
uv run modal volume create slm-125m

# 4. sanity-check config locally — must print exactly 125,847,552 params
uv run python config.py
#   slm-125m
#   model: 125,847,552 params (~125.8M) | vocab 16384 | 12L/768d/12h kv=12

# 5. run the local unit tests (pure functions, no Modal/GPU)
uv run pytest tests/ -v          # expect 22 passed
```

> **Secrets:** never commit tokens. `.gitignore` already excludes `.env.local`, `*.bin`, and
> `index.json`. For Phase 6 you'll add a Modal secret (below) rather than a file.

---

## Replication — phase by phase

Run one phase at a time and check the result before continuing. All commands are CPU/near-free
except Phase 5.

> **Path note (important):** `modal volume ls/get` take paths **relative to the Volume root** —
> use `tokens/index.json`, **not** `/tokens/index.json`. A leading slash errors with
> "No such file or directory".

### Phase 0 — smoke + measure (~3 min, ~$0)

```bash
uv run modal run modal_app.py             # smoke: 10 docs/source through cleaning
uv run modal run modal_app.py::measure    # project true token yield per source
```

Expect ~9–10/10 docs kept per source, and yields of roughly **case-law ~0.8B, SEC ~1.1B,
fineweb ~11B**. The two legal sources cap at ~2B tokens combined — which is why the mix is
"legal-first" (~40/40/20), not 70/20/10.

### Phase 1 — clean (~5 min, ~$0.05)

```bash
uv run modal run modal_app.py::clean --fineweb-shards 5
```

Fans out ~20 workers (case-law 10 + SEC 5 + fineweb 5). Writes `/data/clean/<source>/shard-XX.txt`.
Expect ~698k docs kept (~97%). Verify:

```bash
uv run modal volume ls slm-125m clean/case-law     # 10 shards
uv run modal volume ls slm-125m clean/sec          # 5 shards
uv run modal volume ls slm-125m clean/fineweb-edu  # 5 shards
```

### Phase 2 — dedup + decontaminate (~6 min, ~$0.05)

```bash
uv run modal run modal_app.py::dedup
```

Three stages: MinHash signatures → LSH near-dup set → per-shard writer (near-dup + exact-dup +
13-gram decontamination vs CaseHOLD/LexGLUE). Expect ~24,000 case-law docs removed as
eval-contaminated. Writes `/data/corpus/...`.

### Phase 3 — train the tokenizer (~4 min, ~$0.03)

```bash
uv run modal run modal_app.py::tokenizer
```

Trains a 16,384 byte-level BPE on the corpus. Expect `vocab_size=16384` and two
`roundtrip=True` lines. Writes `/data/tokenizer/`.

### Phase 4 — tokenize + pack + split (~10 min, ~$0.05)

```bash
uv run modal run modal_app.py::tokenize
```

14 workers encode, append `<|eos|>` per doc, pack into 1024-token uint16 windows, route every
100th window to val. Expect `index: train≈1.97B tok, val≈19.9M tok`. Verify + record:

```bash
uv run modal volume ls slm-125m tokens
uv run modal volume get slm-125m tokens/index.json ./index.json
```

> Token counts in Phases 1–2 are a chars/4 **proxy**; Phase 4 is the real tokenizer count
> (~8% lower). The training step count is derived from `index.json`, not hard-coded.

### Phase 5 — pretraining (2× H100, ~40 min, ~$6–7)

**Always run the overfit gate first** — it proves the training loop for ~$0.15 before the paid run:

```bash
uv run modal run modal_app.py::overfit
#   loss must collapse from ~9.7 toward ~0  ->  "OVERFIT GATE PASSED"
```

Optional 2-GPU dry-run to confirm the distributed path (`grad_accum=8`):

```bash
uv run modal run --detach modal_app.py::run_train --max-steps 50
```

Full 1-epoch run (use `--detach` so a local disconnect can't abort it):

```bash
uv run modal run --detach modal_app.py::run_train
```

Expect ~3,753 steps, `[eval] val_ppl` decreasing (16 → ~10.7), and a `[final]` line. Checkpoints
every 500 steps make it **resumable**; on preemption, `retries=3` auto-restarts and continues.

- Watch a detached run: `uv run modal app logs <app-id>` (printed at launch).
- **Starting a fresh run when a stale checkpoint exists?** Delete it first so it doesn't resume:
  `uv run modal volume rm slm-125m checkpoints/ckpt.pt`

### Phase 6 — evaluate + publish

```bash
# full val perplexity + sample generations + export model to /data/checkpoints/base/
uv run modal run modal_app.py::evaluate
```

Publish to your own HuggingFace namespace:

```bash
# 1. point config.HF_REPO at your namespace, e.g. "your-user/legal-slm-125m-base"
#    (edit HF_REPO in config.py)

# 2. store a HF WRITE token as a Modal secret named exactly "huggingface-token"
uv run modal secret create huggingface-token HF_TOKEN=hf_XXXXXXXXXXXX

# 3. push (private by default; add --no-private to publish publicly)
uv run modal run modal_app.py::push --no-private
```

---

## Deploy the live demo

The demo is a **single static `index.html`** (fast load) that calls a **Modal CPU inference
endpoint** (scales to zero when idle). No 130 MB in-browser download, no always-on server.

```bash
# 1. deploy the inference endpoint (persistent web URL)
uv run modal deploy modal_app.py
#    -> prints:  Created web => https://<workspace>--slm-125m-web.modal.run

# 2. put that URL into site/index.html
#    edit the line:  const API = "https://<workspace>--slm-125m-web.modal.run";

# 3. deploy the static site to Vercel
cd site
npx vercel --prod
#    accept defaults: framework "Other", no build command, directory "./"
```

Sanity-check the endpoint directly (first call cold-starts the model, ~10–20s):

```bash
curl -s -X POST "https://<workspace>--slm-125m-web.modal.run/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"The plaintiff shall bear the burden of","max_new_tokens":40}'
```

To take the demo down later: `uv run modal app stop slm-125m`.

---

## Results

| Step | Tokens | Val perplexity | LR |
|------|--------|----------------|-----|
| 1,000 | 0.52B | 16.14 | 5.74e-4 |
| 2,000 | 1.05B | 12.31 | 3.47e-4 |
| 3,000 | 1.57B | 10.97 | 1.24e-4 |
| **3,753** | **1.97B** | **10.67** | **6.0e-5** |

Realized corpus mix: case-law 714.6M (36%) · SEC 789.7M (40%) · fineweb-edu 463.8M (24%).
Sample greedy completions (from `checkpoints/base/`) produce fluent, on-domain legal/financial
text — including an accurate SEC "Regulation 14A / 120-day proxy" reference. Full write-up:
[`docs/superpowers/results/`](docs/superpowers/results/).

---

## Cost & wall-clock

| Stage | Compute | Time | Cost |
|-------|---------|------|------|
| Phases 0–4 (data) | CPU, fanned out | ~40 min | ~$0.18 |
| Phase 5 (pretrain) | 2× H100 | ~40 min | ~$6–7 |
| Phase 6 (eval/export) | 1× H100 (short) | ~5 min | ~$0.5 |
| **Total** | | ~1.5–2 hr | **~$7–8** |

Well under Modal's free monthly credits. The inference endpoint scales to zero, so the live
demo costs ~nothing at rest.

---

## Gotchas & lessons

Things worth not re-learning (all encountered during this build):

- **`modal volume` paths are relative** to the Volume root — `tokens/index.json`, not
  `/tokens/index.json`.
- **Native worker crashes** (`PyGILState_Release ... SIGABRT` in pyarrow/datasets at shutdown)
  are intermittent and **do not lose data** — each worker commits before it prints. If a run
  aborts, check the Volume (`modal volume ls`) and re-run only the missing shards/source.
- **Modal preempts multi-GPU containers.** Explicit `volume.commit()` after each checkpoint +
  `retries=3` + seeded mid-epoch resume make the run survive it. Delete a stale `ckpt.pt` before
  starting a genuinely fresh run.
- **The overfit gate must be decisive** — a small fixed batch + higher LR drives loss to ~1e-4;
  a large batch at the training LR won't cross the threshold in a short budget even when correct.
- **Don't log `loss × grad_accum`.** `out.loss` is already the (undivided) micro-batch loss; only
  the tensor used for `backward()` is scaled. Logging the product inflates the shown loss 8×.
- **Anneal the LR over the *real* epoch length** (derive `total_tokens` from `index.json`), so the
  cosine schedule reaches `min_lr` at the final step — this drove the 12.31 → 10.67 improvement.
- **HuggingFace free serverless inference will not host a custom model** — you get
  `400: Model not supported by provider hf-inference`. Options for a live demo: a Modal endpoint
  (what we use) or in-browser transformers.js (needs an ONNX export + a ~130 MB browser download).
- **The demo is fast because it's static + server-side inference.** A Next.js/in-browser build
  fights `onnxruntime-web` bundling and ships a large download; a plain `index.html` + Modal
  endpoint loads instantly.
- **Windows:** commands use `uv run ...`; git may warn `LF will be replaced by CRLF` — harmless.

---

## Future work

- **Fine-tuning**, then **serving the fine-tuned model with vLLM** (an OpenAI-compatible GPU
  endpoint) to replace the current CPU inference endpoint for higher throughput.
- Instruction tuning / chat formatting (the special chat tokens already exist in the tokenizer).

---

*Built with Claude Code. Model and data are derived from public datasets; this is a base model —
fluent domain-styled text, not reliable facts or legal/financial advice.*
