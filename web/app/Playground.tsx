"use client";

import { useRef, useState } from "react";
import { MODEL_REPO, SAMPLE_PROMPTS } from "@/lib/modelData";

type Status = "idle" | "loading" | "generating";

export default function Playground() {
  const [prompt, setPrompt] = useState(SAMPLE_PROMPTS[0]);
  const [maxTokens, setMaxTokens] = useState(60);
  const [temperature, setTemperature] = useState(0.7);
  const [status, setStatus] = useState<Status>("idle");
  const [progress, setProgress] = useState(0);
  const [device, setDevice] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{ seed: string; fresh: string } | null>(null);
  const genRef = useRef<any>(null);

  async function ensurePipeline() {
    if (genRef.current) return genRef.current;
    setStatus("loading");
    setProgress(0);
    // Load transformers.js straight from the CDN at runtime (webpackIgnore keeps
    // the bundler from touching onnxruntime-web) — the simple path that avoids
    // all the Next.js/webpack build friction.
    const cdn = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";
    const { pipeline } = await import(/* webpackIgnore: true */ cdn);
    const dev =
      typeof navigator !== "undefined" && (navigator as any).gpu ? "webgpu" : "wasm";
    setDevice(dev);
    const gen = await pipeline("text-generation", MODEL_REPO, {
      dtype: "q8",
      device: dev as any,
      progress_callback: (p: any) => {
        if (p?.status === "progress" && p?.total) {
          setProgress(Math.round((p.loaded / p.total) * 100));
        }
      },
    });
    genRef.current = gen;
    return gen;
  }

  async function generate() {
    if (!prompt.trim() || status !== "idle") return;
    setError(null);
    setResult(null);
    try {
      const gen = await ensurePipeline();
      setStatus("generating");
      const out: any = await gen(prompt, {
        max_new_tokens: maxTokens,
        temperature,
        do_sample: temperature > 0.01,
        top_p: 0.95,
        repetition_penalty: 1.3,
      });
      const full: string = out?.[0]?.generated_text ?? "";
      const fresh = full.startsWith(prompt) ? full.slice(prompt.length) : full;
      const seed = full.startsWith(prompt) ? prompt : "";
      setResult({ seed, fresh });
    } catch (e: any) {
      setError(e?.message ?? "Generation failed in the browser.");
    } finally {
      setStatus("idle");
    }
  }

  const busy = status !== "idle";

  return (
    <div className="pg">
      <div className="chips">
        {SAMPLE_PROMPTS.map((p) => (
          <button key={p} className="chip" onClick={() => setPrompt(p)} disabled={busy}>
            {p.length > 42 ? p.slice(0, 42) + "…" : p}
          </button>
        ))}
      </div>

      <textarea
        rows={3}
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        placeholder="Enter a legal or financial prompt…"
        disabled={busy}
      />

      <div className="controls">
        <div className="control">
          <label>
            <span>Max new tokens</span>
            <span>{maxTokens}</span>
          </label>
          <input
            type="range"
            min={10}
            max={200}
            step={10}
            value={maxTokens}
            onChange={(e) => setMaxTokens(Number(e.target.value))}
            disabled={busy}
          />
        </div>
        <div className="control">
          <label>
            <span>Temperature</span>
            <span>{temperature.toFixed(2)}</span>
          </label>
          <input
            type="range"
            min={0}
            max={1.5}
            step={0.05}
            value={temperature}
            onChange={(e) => setTemperature(Number(e.target.value))}
            disabled={busy}
          />
        </div>
        <div className="rowflex">
          <button className="gen" onClick={generate} disabled={busy}>
            {status === "loading" ? (
              <>
                <span className="spinner" /> Loading model {progress}%
              </>
            ) : status === "generating" ? (
              <>
                <span className="spinner" /> Generating…
              </>
            ) : (
              "Generate ✨"
            )}
          </button>
        </div>
      </div>

      {status === "loading" && (
        <p className="hint">
          First run downloads the ~130&nbsp;MB int8 model into your browser (cached afterward) and
          runs on <strong>{device || "wasm"}</strong>. No server involved — inference happens on your
          device.
        </p>
      )}

      <div className="output">
        {error ? (
          <span className="err">⚠ {error}</span>
        ) : result ? (
          <>
            <span className="seed">{result.seed}</span>
            <span className="fresh">{result.fresh}</span>
          </>
        ) : (
          <span className="hint">
            Output appears here. Runs fully in-browser via transformers.js (weights streamed from
            HuggingFace). Sampling with repetition penalty 1.3.
          </span>
        )}
      </div>
    </div>
  );
}
