import { NextRequest, NextResponse } from "next/server";
import { MODEL_REPO } from "@/lib/modelData";

// Run on the Node runtime; allow up to 60s so a cold HF model can load.
export const runtime = "nodejs";
export const maxDuration = 60;

// HuggingFace Inference API. The router endpoint is the current path for the
// hf-inference provider; api-inference is the legacy alias. We try the router
// first and fall back to the legacy host if the router 404s.
const ENDPOINTS = [
  `https://router.huggingface.co/hf-inference/models/${MODEL_REPO}`,
  `https://api-inference.huggingface.co/models/${MODEL_REPO}`,
];

export async function POST(req: NextRequest) {
  const token = process.env.HF_TOKEN;
  if (!token) {
    return NextResponse.json(
      { error: "Server is missing HF_TOKEN. Set it in .env.local (dev) or Vercel env vars." },
      { status: 500 },
    );
  }

  let body: any;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const prompt = String(body?.prompt ?? "").trim();
  if (!prompt) {
    return NextResponse.json({ error: "Prompt is empty." }, { status: 400 });
  }

  const temperature = clamp(Number(body?.temperature ?? 0.7), 0.0, 2.0);
  const payload = {
    inputs: prompt,
    parameters: {
      max_new_tokens: Math.round(clamp(Number(body?.max_new_tokens ?? 60), 1, 200)),
      temperature: Math.max(temperature, 0.01),
      top_p: 0.95,
      do_sample: temperature > 0.01,
      repetition_penalty: 1.3, // this small model loops without it
      return_full_text: true,
    },
    options: { wait_for_model: true, use_cache: false },
  };

  let lastErr = "unknown error";
  for (const url of ENDPOINTS) {
    // Retry a few times to ride out a cold-start 503 ("model is loading").
    for (let attempt = 0; attempt < 3; attempt++) {
      let hfRes: Response;
      try {
        hfRes = await fetch(url, {
          method: "POST",
          headers: {
            Authorization: `Bearer ${token}`,
            "Content-Type": "application/json",
            "x-wait-for-model": "true",
          },
          body: JSON.stringify(payload),
        });
      } catch (e: any) {
        lastErr = `Network error reaching ${host(url)}: ${e?.message ?? e}`;
        console.error("[generate]", lastErr);
        break; // try next endpoint
      }

      const raw = await hfRes.text();

      if (hfRes.ok) {
        let data: any;
        try {
          data = JSON.parse(raw);
        } catch {
          lastErr = "HuggingFace returned a non-JSON response.";
          console.error("[generate]", lastErr, raw.slice(0, 300));
          break;
        }
        const generated: string = Array.isArray(data)
          ? data[0]?.generated_text ?? ""
          : data?.generated_text ?? "";
        return NextResponse.json({ generated });
      }

      // Not OK — decide whether to retry, switch endpoint, or give up.
      let msg = raw;
      try {
        msg = JSON.parse(raw)?.error ?? raw;
      } catch {}
      lastErr = `HuggingFace ${hfRes.status} @ ${host(url)}: ${String(msg).slice(0, 300)}`;
      console.error("[generate]", lastErr);

      if (hfRes.status === 503) {
        // Model loading — wait and retry the same endpoint.
        await sleep(4000);
        continue;
      }
      // 404/400/etc. — try the next endpoint instead.
      break;
    }
  }

  return NextResponse.json({ error: lastErr }, { status: 502 });
}

function host(url: string): string {
  try {
    return new URL(url).host;
  } catch {
    return url;
  }
}
function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms));
}
function clamp(n: number, lo: number, hi: number): number {
  if (Number.isNaN(n)) return lo;
  return Math.min(Math.max(n, lo), hi);
}
