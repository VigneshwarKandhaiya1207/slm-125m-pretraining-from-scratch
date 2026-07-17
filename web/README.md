# legal-slm-125m-base — demo site

Next.js dashboard + live playground for the 125M legal/financial SLM. Inference runs
**entirely in the browser** via [transformers.js](https://github.com/huggingface/transformers.js):
the ONNX weights stream from the HuggingFace Hub and generation happens on the visitor's
device (WebGPU or WASM). No backend, no API keys, nothing to keep warm.

## Local dev

```bash
cd web
npm install
npm run dev          # http://localhost:3000
```

First time you click **Generate**, the browser downloads the ~130 MB int8 model (cached
afterward). WebGPU (Chrome/Edge) is much faster than the WASM fallback.

## Deploy to Vercel

No environment variables required.

```bash
npm i -g vercel      # or use: npx vercel
vercel login
vercel               # first run: link/create the project (accept defaults)
vercel --prod        # deploy to production
```

## Requirements

The HF repo `VigneshwarKandhaiya/legal-slm-125m-base` must contain ONNX weights under
`onnx/` (`model.onnx`, `model_quantized.onnx`) plus the tokenizer/config at the repo root.
Those are produced by `modal run modal_app.py::onnx_export` in the parent project.
