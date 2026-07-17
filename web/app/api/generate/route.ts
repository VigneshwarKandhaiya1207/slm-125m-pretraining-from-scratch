import { NextRequest, NextResponse } from "next/server";
import { MODEL_REPO } from "@/lib/modelData";

// Run on the Node runtime; allow up to 60s so a cold HF model can load.
export const runtime = "nodejs";
export const maxDuration = 60;

const HF_URL = `https://api-inference.huggingface.co/models/${MODEL_REPO}`;

export async function POST(req: NextRequest) {
  const token = process.env.HF_TOKEN;
  if (!token) {
    return NextResponse.json(
      { error: "Server is missing HF_TOKEN. Set it in the Vercel project env vars." },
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
  const parameters = {
    max_new_tokens: Math.round(clamp(Number(body?.max_new_tokens ?? 60), 1, 200)),
    temperature: Math.max(temperature, 0.01),
    top_p: 0.95,
    do_sample: temperature > 0.01,
    repetition_penalty: 1.3, // this small model loops without it
    return_full_text: true,
  };

  let hfRes: Response;
  try {
    hfRes = await fetch(HF_URL, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        inputs: prompt,
        parameters,
        // wait_for_model blocks (instead of 503) while a cold model loads.
        options: { wait_for_model: true, use_cache: false },
      }),
    });
  } catch (e: any) {
    return NextResponse.json({ error: `Network error reaching HuggingFace: ${e?.message ?? e}` }, { status: 502 });
  }

  const raw = await hfRes.text();
  if (!hfRes.ok) {
    // Surface HF's message (model loading, rate limit, not-supported, etc.).
    let msg = raw;
    try {
      msg = JSON.parse(raw)?.error ?? raw;
    } catch {}
    return NextResponse.json(
      { error: `HuggingFace ${hfRes.status}: ${String(msg).slice(0, 400)}` },
      { status: 502 },
    );
  }

  let data: any;
  try {
    data = JSON.parse(raw);
  } catch {
    return NextResponse.json({ error: "HuggingFace returned a non-JSON response." }, { status: 502 });
  }

  const generated: string = Array.isArray(data)
    ? data[0]?.generated_text ?? ""
    : data?.generated_text ?? "";

  return NextResponse.json({ generated, parameters });
}

function clamp(n: number, lo: number, hi: number): number {
  if (Number.isNaN(n)) return lo;
  return Math.min(Math.max(n, lo), hi);
}
