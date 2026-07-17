import Playground from "./Playground";
import {
  ARCHITECTURE,
  DATA_MIX,
  HERO_STATS,
  HF_URL,
  MODEL_REPO,
  PIPELINE,
  PPL_CURVE,
  RECIPE,
  SAMPLES,
} from "@/lib/modelData";

export default function Home() {
  return (
    <>
      {/* HERO */}
      <header className="hero">
        <div className="wrap">
          <span className="badge">
            <span className="dot" /> Live · pretrained from scratch on Modal
          </span>
          <h1>legal-slm-125m-base</h1>
          <p className="tagline">
            A 125M-parameter Llama language model trained from zero on ~2 billion tokens of US
            case-law, SEC filings, and educational web text — reaching a validation perplexity of{" "}
            <strong>10.67</strong> in a single epoch.
          </p>
          <div className="hero-links">
            <a className="btn primary" href="#playground">
              Try it live ↓
            </a>
            <a className="btn" href={HF_URL} target="_blank" rel="noreferrer">
              🤗 HuggingFace
            </a>
          </div>

          <div className="stats">
            {HERO_STATS.map((s) => (
              <div className="stat" key={s.label}>
                <div className="v">{s.value}</div>
                <div className="l">{s.label}</div>
                <div className="s">{s.sub}</div>
              </div>
            ))}
          </div>
        </div>
      </header>

      {/* PLAYGROUND */}
      <section id="playground">
        <div className="wrap">
          <span className="eyebrow">Interactive</span>
          <h2>Try the model</h2>
          <p className="lead">
            Runs <strong>entirely in your browser</strong> via transformers.js — the ONNX weights
            stream from HuggingFace and generation happens on your device (WebGPU or WASM), no server.
            It&apos;s a <em>base</em> model (no instruction tuning), so it continues text in
            legal/financial style — expect fluent domain prose, not reliable facts or chat.
          </p>
          <div className="card">
            <Playground />
          </div>
        </div>
      </section>

      {/* TRAINING DYNAMICS */}
      <section>
        <div className="wrap">
          <span className="eyebrow">Results</span>
          <h2>Training dynamics</h2>
          <p className="lead">
            Validation perplexity fell monotonically across the single epoch. The steep drop in the
            back half is the cosine learning-rate anneal — the schedule horizon was set to the exact
            epoch length so the LR reaches its floor (6e-5) at the final step.
          </p>
          <div className="card chartcard">
            <PplChart />
            <table className="legendtbl">
              <thead>
                <tr>
                  <th>Step</th>
                  <th>Tokens</th>
                  <th>Val ppl</th>
                  <th>LR</th>
                </tr>
              </thead>
              <tbody>
                {PPL_CURVE.map((p) => (
                  <tr key={p.step}>
                    <td>{p.step.toLocaleString()}</td>
                    <td>{p.tokens.toFixed(2)}B</td>
                    <td>{p.ppl.toFixed(2)}</td>
                    <td>{p.lr}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* ARCHITECTURE + RECIPE */}
      <section>
        <div className="wrap">
          <span className="eyebrow">Under the hood</span>
          <h2>Architecture &amp; training recipe</h2>
          <p className="lead">Every hyperparameter that produced the model, nothing hidden.</p>
          <div className="grid" style={{ gridTemplateColumns: "1fr 1fr", gap: 14 }}>
            <div className="card">
              <h3 style={{ marginBottom: 12 }}>Model</h3>
              <div className="spec" style={{ gridTemplateColumns: "1fr" }}>
                {ARCHITECTURE.map((r) => (
                  <div className="row" key={r.k}>
                    <span className="k">{r.k}</span>
                    <span className="val">{r.v}</span>
                  </div>
                ))}
              </div>
            </div>
            <div className="card">
              <h3 style={{ marginBottom: 12 }}>Training</h3>
              <div className="spec" style={{ gridTemplateColumns: "1fr" }}>
                {RECIPE.map((r) => (
                  <div className="row" key={r.k}>
                    <span className="k">{r.k}</span>
                    <span className="val">{r.v}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* DATA MIX */}
      <section>
        <div className="wrap">
          <span className="eyebrow">Corpus · ~76% legal</span>
          <h2>Training data mix</h2>
          <p className="lead">
            The legal sources are small (~2B tokens combined), so the mix is &quot;legal-first&quot;:
            take all of them and add a small web slice for fluency — a realized ~40/40/20 split, not
            the classic 70/20/10.
          </p>
          <div className="card mix">
            {DATA_MIX.map((d) => (
              <div className="mixrow" key={d.name}>
                <div className="top">
                  <div>
                    <span className="name">{d.name}</span>{" "}
                    <span className="desc">— {d.desc}</span>
                  </div>
                  <span className="num">
                    {d.tokens.toFixed(1)}M tok · {d.pct}%
                  </span>
                </div>
                <div className="bar">
                  <span style={{ width: `${d.pct}%`, background: d.color }} />
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* PIPELINE */}
      <section>
        <div className="wrap">
          <span className="eyebrow">Data pipeline</span>
          <h2>From raw stream to clean tokens</h2>
          <p className="lead">
            A six-stage CPU pipeline turns messy public datasets into a decontaminated, tokenized
            corpus — for pennies, before any GPU is touched.
          </p>
          <div className="card pipe">
            {PIPELINE.map((p, i) => (
              <div className="item" key={p.step}>
                <div className="n">{i + 1}</div>
                <div>
                  <div className="st">{p.step}</div>
                  <div className="dt">{p.detail}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* SAMPLES */}
      <section>
        <div className="wrap">
          <span className="eyebrow">Greedy completions</span>
          <h2>Sample generations</h2>
          <p className="lead">
            Captured from the trained checkpoint. Note the accurate SEC reference (Regulation 14A,
            120-day proxy deadline) — the domain focus paid off.
          </p>
          <div className="card samples">
            {SAMPLES.map((s) => (
              <div className="sample" key={s.prompt}>
                <div className="p">{s.prompt}</div>
                <div className="o">{s.output}</div>
              </div>
            ))}
          </div>
        </div>
      </section>

      <footer>
        <div className="wrap foot">
          <div>
            Built with a from-scratch data pipeline + 2× H100 pretraining on Modal · Next.js on
            Vercel · inference via 🤗 HuggingFace.
          </div>
          <div>
            <a href={HF_URL} target="_blank" rel="noreferrer">
              {MODEL_REPO}
            </a>
          </div>
        </div>
      </footer>
    </>
  );
}

/* Inline SVG perplexity chart — no chart library needed. */
function PplChart() {
  const W = 520;
  const H = 300;
  const pad = { l: 44, r: 16, t: 20, b: 34 };
  const pts = PPL_CURVE;
  const xs = pts.map((p) => p.tokens);
  const ys = pts.map((p) => p.ppl);
  const xMin = 0;
  const xMax = 2.0;
  const yMin = 9;
  const yMax = 17;
  const xScale = (x: number) => pad.l + ((x - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
  const yScale = (y: number) => pad.t + (1 - (y - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);

  const line = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xScale(p.tokens)} ${yScale(p.ppl)}`).join(" ");
  const area =
    `M ${xScale(xs[0])} ${yScale(ys[0])} ` +
    pts.map((p) => `L ${xScale(p.tokens)} ${yScale(p.ppl)}`).join(" ") +
    ` L ${xScale(xs[xs.length - 1])} ${H - pad.b} L ${xScale(xs[0])} ${H - pad.b} Z`;

  const yTicks = [9, 11, 13, 15, 17];
  const xTicks = [0, 0.5, 1.0, 1.5, 2.0];

  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Validation perplexity vs tokens">
      <defs>
        <linearGradient id="fill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#3b82f6" stopOpacity="0.28" />
          <stop offset="100%" stopColor="#3b82f6" stopOpacity="0" />
        </linearGradient>
      </defs>
      {yTicks.map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={W - pad.r} y1={yScale(t)} y2={yScale(t)} stroke="#e2e8f0" strokeWidth={1} />
          <text x={pad.l - 8} y={yScale(t) + 4} fill="#8497b3" fontSize={11} textAnchor="end">
            {t}
          </text>
        </g>
      ))}
      {xTicks.map((t) => (
        <text key={t} x={xScale(t)} y={H - pad.b + 20} fill="#8497b3" fontSize={11} textAnchor="middle">
          {t.toFixed(1)}B
        </text>
      ))}
      <path d={area} fill="url(#fill)" />
      <path d={line} fill="none" stroke="#2563eb" strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" />
      {pts.map((p) => (
        <g key={p.step}>
          <circle cx={xScale(p.tokens)} cy={yScale(p.ppl)} r={4.5} fill="#ffffff" stroke="#2563eb" strokeWidth={2.5} />
          <text x={xScale(p.tokens)} y={yScale(p.ppl) - 12} fill="#0f1e33" fontSize={11.5} textAnchor="middle" fontWeight={700}>
            {p.ppl.toFixed(1)}
          </text>
        </g>
      ))}
      <text x={pad.l} y={H - 4} fill="#8497b3" fontSize={11}>
        tokens seen →
      </text>
    </svg>
  );
}
