# legal-slm-125m-base — demo site

Next.js dashboard + live playground for the 125M legal/financial SLM. Inference runs on
HuggingFace serverless; the HF token stays server-side in a Vercel env var.

## Local dev

```bash
cd web
npm install
cp .env.local.example .env.local   # then paste a HuggingFace READ token
npm run dev                        # http://localhost:3000
```

## Deploy to Vercel

```bash
npm i -g vercel            # or use: npx vercel
vercel login
vercel                     # first run: link/create the project (accept defaults)
vercel env add HF_TOKEN    # paste your HF READ token, select Production (+ Preview/Dev)
vercel --prod              # deploy to production
```

The app reads `HF_TOKEN` from the environment and proxies requests to
`https://api-inference.huggingface.co/models/VigneshwarKandhaiya/legal-slm-125m-base`
with `wait_for_model: true`, so the first request after idle may take 20–60s while the
model loads.
