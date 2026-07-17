"use client";

import { useState } from "react";
import { SAMPLE_PROMPTS } from "@/lib/modelData";

export default function Playground() {
  const [prompt, setPrompt] = useState(SAMPLE_PROMPTS[0]);
  const [maxTokens, setMaxTokens] = useState(60);
  const [temperature, setTemperature] = useState(0.7);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{ seed: string; fresh: string } | null>(null);

  async function generate() {
    if (!prompt.trim() || loading) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, max_new_tokens: maxTokens, temperature }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data?.error ?? `Request failed (${res.status}).`);
      } else {
        const full: string = data.generated ?? "";
        // Split the echoed prompt from the newly generated tail for styling.
        const fresh = full.startsWith(prompt) ? full.slice(prompt.length) : full;
        const seed = full.startsWith(prompt) ? prompt : "";
        setResult({ seed, fresh });
      }
    } catch (e: any) {
      setError(e?.message ?? "Network error.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="pg">
      <div className="chips">
        {SAMPLE_PROMPTS.map((p) => (
          <button key={p} className="chip" onClick={() => setPrompt(p)}>
            {p.length > 42 ? p.slice(0, 42) + "…" : p}
          </button>
        ))}
      </div>

      <textarea
        rows={3}
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        placeholder="Enter a legal or financial prompt…"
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
          />
        </div>
        <div className="rowflex">
          <button className="gen" onClick={generate} disabled={loading}>
            {loading ? (
              <>
                <span className="spinner" /> Generating…
              </>
            ) : (
              "Generate ✨"
            )}
          </button>
        </div>
      </div>

      {loading && (
        <p className="hint">
          First request may take 20–60s while HuggingFace loads the model into memory (it scales to
          zero when idle). Later requests are fast.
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
          <span className="hint">Output appears here. Greedy-ish decoding with repetition penalty 1.3.</span>
        )}
      </div>
    </div>
  );
}
