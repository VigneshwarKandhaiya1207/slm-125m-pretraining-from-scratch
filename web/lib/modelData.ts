// Single source of truth for everything the dashboard displays.
// Numbers come straight from the training run (metrics.jsonl + results doc).

export const MODEL_REPO = "VigneshwarKandhaiya/legal-slm-125m-base";
export const HF_URL = `https://huggingface.co/${MODEL_REPO}`;

export const HERO_STATS = [
  { label: "Parameters", value: "125.8M", sub: "125,847,552" },
  { label: "Val perplexity", value: "10.67", sub: "val loss 2.367" },
  { label: "Training tokens", value: "1.97B", sub: "1 epoch" },
  { label: "Total cost", value: "~$8", sub: "data + 2×H100" },
];

export const ARCHITECTURE = [
  { k: "Architecture", v: "Llama (decoder-only)" },
  { k: "Layers", v: "12" },
  { k: "Hidden size", v: "768" },
  { k: "Attention heads", v: "12 (head dim 64)" },
  { k: "KV heads", v: "12 (MHA)" },
  { k: "Context length", v: "1,024 tokens" },
  { k: "Vocabulary", v: "16,384 (custom BPE)" },
  { k: "Activation", v: "SwiGLU (SiLU)" },
  { k: "Positional", v: "RoPE (θ=10,000)" },
  { k: "Norm", v: "RMSNorm (ε=1e-5)" },
  { k: "Embeddings", v: "Tied input/output" },
  { k: "Precision", v: "bf16" },
];

export const DATA_MIX = [
  { name: "case-law", desc: "US court opinions (HFforLegal/case-law)", tokens: 714.6, pct: 36, color: "#8b5cf6" },
  { name: "sec", desc: "SEC filings, 10-K etc. (PleIAs/SEC)", tokens: 789.7, pct: 40, color: "#6366f1" },
  { name: "fineweb-edu", desc: "Educational web text (HuggingFaceFW/fineweb-edu)", tokens: 463.8, pct: 24, color: "#38bdf8" },
];

export const PIPELINE = [
  { step: "Stream", detail: "3 public datasets streamed from HuggingFace (never fully downloaded), capped per source by token budget." },
  { step: "Clean", detail: "6-step deterministic filter: line/boilerplate stripping, repetition & language checks, OCR gate on scanned case-law." },
  { step: "Deduplicate", detail: "MinHash + LSH near-duplicate removal (case-law) plus exact-hash dedup across all sources." },
  { step: "Decontaminate", detail: "13-gram overlap check vs CaseHOLD / LexGLUE — 24,002 docs removed so validation perplexity is honest." },
  { step: "Tokenize", detail: "Custom 16,384 byte-level BPE trained on the corpus itself; packed into 1,024-token uint16 windows." },
  { step: "Split", detail: "Every 100th window routed to validation — a clean 99 / 1 train/val split." },
];

export const PPL_CURVE = [
  { step: 1000, tokens: 0.52, ppl: 16.14, lr: "5.74e-4" },
  { step: 2000, tokens: 1.05, ppl: 12.31, lr: "3.47e-4" },
  { step: 3000, tokens: 1.57, ppl: 10.97, lr: "1.24e-4" },
  { step: 3753, tokens: 1.97, ppl: 10.67, lr: "6.0e-5" },
];

export const RECIPE = [
  { k: "Epochs", v: "1 (3,753 steps)" },
  { k: "Global batch", v: "524,288 tokens" },
  { k: "Micro-batch", v: "32 × 1024 × 2 GPU × grad-accum 8" },
  { k: "Optimizer", v: "AdamW (β 0.9/0.95, wd 0.1 on 2D only)" },
  { k: "LR schedule", v: "warmup→6e-4, cosine→6e-5 over 1 epoch" },
  { k: "Grad clip", v: "1.0" },
  { k: "Hardware", v: "2× H100 (DDP, torch.compile, bf16)" },
  { k: "Framework", v: "PyTorch + Transformers on Modal" },
];

export const SAMPLES = [
  {
    prompt: "The plaintiff shall bear the burden of",
    output: "proving that the defendant's conduct was a proximate cause of the plaintiff's injury. The burden of proving that the defendant's conduct was a proximate cause of the plaintiff's injury is on the plaintiff.",
  },
  {
    prompt: "Pursuant to the terms of this Agreement, the Company",
    output: "shall pay to the Agent for the account of the Agent, an amount equal to the amount of the Agent's actual expenses incurred in connection with the performance of its duties under this Agreement, including, without limitation",
  },
  {
    prompt: "The Securities and Exchange Commission requires that",
    output: "the Company file with the SEC a definitive proxy statement pursuant to Regulation 14A. The Company intends to file such proxy statement within 120 days after the end of its fiscal year. ITEM 14. EXHIBITS,",
  },
];

export const SAMPLE_PROMPTS = [
  "The plaintiff shall bear the burden of",
  "Pursuant to the terms of this Agreement, the Company",
  "The Securities and Exchange Commission requires that",
  "In consideration of the mutual covenants set forth herein,",
  "The court finds that the defendant",
];
