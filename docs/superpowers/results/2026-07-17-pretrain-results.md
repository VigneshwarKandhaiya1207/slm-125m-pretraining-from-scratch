# 125M SLM Pretraining — Results (2026-07-17)

End-to-end build of a 125M-parameter legal/financial small language model:
from-scratch data pipeline (Phases 0–4) + 1-epoch pretraining on 2× H100
(Phase 5) + evaluation (Phase 6). All on Modal.

## Corpus
- **1.97B train tokens** / **19.9M val tokens** (clean 1.0% split), 1024-token windows.
- Realized mix: **case-law ~36%** (714.6M) · **sec ~40%** (789.7M) · **fineweb-edu ~24%** (463.8M) → ~76% legal.
- Pipeline: stream → 6-step clean (OCR gate on case-law) → MinHash near-dup + exact-dup + 13-gram decontamination vs CaseHOLD/LexGLUE → 16,384 byte-level BPE → packed uint16 windows.
- **24,002 case-law docs removed as eval-contaminated** — validation perplexity is honest.

## Model
- **125,847,552 params** — Llama arch, 12 layers / 768 hidden / 12 heads, ctx 1024, vocab 16,384, tied embeddings, SwiGLU (SiLU), RoPE.

## Training run
- **1 epoch = 3,753 optimizer steps**, global batch 524,288 tokens (micro-batch 32 × 1024 × 2 GPUs × grad-accum 8).
- 2× H100, DDP + bf16 + `torch.compile`; AdamW (betas 0.9/0.95, wd 0.1 on 2D params only), grad-clip 1.0.
- LR: linear warmup to 6e-4 over 200M tokens, cosine decay to 6e-5 **annealed over exactly 1 epoch** (horizon = real corpus size, so LR hits min_lr at the final step).
- Resumable: checkpoints + `volume.commit()` every 500 steps; `retries=3`. The run was preempted once at step ~1440 and **cleanly resumed from step 1000** to completion.

## Final result
- **Validation perplexity: 10.67** (val_loss 2.3674) at step 3753 / 1.97B tokens (~15.7 tokens/param, ~Chinchilla-optimal).

| Step | Tokens | val_ppl | LR |
|------|--------|---------|------|
| 1000 | 0.52B | 16.14 | 5.74e-4 |
| 2000 | 1.05B | 12.31 | 3.47e-4 |
| 3000 | 1.57B | 10.97 | 1.24e-4 |
| **3753** | **1.97B** | **10.67** | **6.0e-5** |

The step-2000→3753 drop (12.31 → 10.67) is the cosine LR anneal paying off — the reason for fixing the schedule horizon to the true epoch length.

## Sample generations (greedy)
> **The plaintiff shall bear the burden of** proving that the defendant's conduct was a proximate cause of the plaintiff's injury. The burden of proving that the defendant's conduct was a proximate cause of the plaintiff's injury is on the plaintiff.

> **Pursuant to the terms of this Agreement, the Company** shall pay to the Agent for the account of the Agent, an amount equal to the amount of the Agent's actual expenses incurred in connection with the performance of its duties under this Agreement, including, without [limitation]

> **The Securities and Exchange Commission requires that** the Company file with the SEC a definitive proxy statement pursuant to Regulation 14A. The Company intends to file such proxy statement within 120 days after the end of its fiscal year. ITEM 14. EXHIBITS,

Coherent, on-domain legal/financial text — including an accurate Regulation 14A / 120-day proxy reference.

## Cost & wall-clock
- **Data (Phases 0–4, CPU):** ~$0.18, ~40 min useful compute.
- **GPU (overfit gate + dry-run + preempted run + resume + final eval):** ~50 min of 2× H100 + ~10 min of 1× H100 ≈ **~$7** at Modal H100 rates.
- **Total: ~$7–8** — well under the $40 budget cap.
- Exact spend: `modal billing report --start 2026-07-17 --json`.

## Artifacts on Volume `slm-125m`
- `tokens/{train,val}/*.bin`, `tokens/index.json` — training data.
- `tokenizer/` — 16K BPE tokenizer.
- `checkpoints/ckpt.pt` — final training checkpoint (model+optimizer+step).
- `checkpoints/base/` — final model + tokenizer in HuggingFace format.
- `checkpoints/metrics.jsonl` — per-eval val loss/ppl/lr.

## Notes / lessons
- **torch.compile + DDP** emits benign `_broadcast_coalesced` graph-break warnings; training is unaffected.
- **Modal preemptions** of multi-GPU containers are real; explicit mid-run commits + `retries` + seeded mid-epoch resume made the run robust.
- A **logging bug** (printed loss × grad_accum) was caught by the dry-run before the full run — the val path (correct) exposed it.
- The overfit gate (loss → ~1e-4 on a fixed batch) was the key cheap check that de-risked the paid run.
