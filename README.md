# Traceform

Traceform is an interactive LLM interpretability workbench. Enter a prompt, zoom out, and travel left to right through words, tokenizer output, embeddings, every transformer layer, final normalization, the LM head, sampling, and generated tokens.

The first frontend slice ships with a deterministic, clearly labelled mock trace so the interface can be developed without keeping a model in memory. The FastAPI service includes a real Qwen adapter that inspects `Qwen/Qwen2.5-0.5B-Instruct` at runtime and captures tensors with targeted PyTorch hooks.

## What is implemented

- A white, horizontal React Flow inference canvas with ELK layout, pan, zoom, fit, minimap, semantic edges, collapsed layers, and layer expansion.
- An expanded Qwen-style block showing RMSNorm, grouped-query Q/K/V projections, RoPE on Q/K, score scaling, causal masking, softmax, weighted values, output projection, both residual paths, and the SwiGLU gate/up/down path.
- Contextual node inspection, tensor summaries, a D3-colored tensor slice, an attention matrix with masked cells, and calculation provenance.
- Sampling replay for Temperature, Top-K, and Top-P without recomputing transformer layers.
- An autoregressive token timeline and per-step selection controls.
- Typed mock/real run contracts, REST endpoints, replayable WebSocket events, an in-memory lazy tensor store, device selection, and a Qwen model-adapter boundary.
- Deterministic frontend and backend tests for sampling and trace storage.

## Architecture

```text
Browser
  ├─ React Flow + ELK graph
  ├─ D3 tensor/matrix views
  ├─ Zustand visual state
  └─ TanStack Query API boundary
             │ REST + WebSocket
             ▼
FastAPI
  ├─ run orchestration
  ├─ graph serialization
  ├─ sampling replay
  └─ ModelAdapter
       └─ QwenAdapter
           ├─ runtime Hugging Face config/tokenizer
           ├─ eager attention for inspection
           ├─ targeted PyTorch hooks
           └─ in-memory lazy tensor store
```

The frontend is kept at the repository root to preserve the Sites-compatible Next.js/Vinext deployment surface. The Python service lives in `apps/api`. Model execution, trace extraction, graph serialization, and rendering are separate modules.

See [docs/architecture.md](docs/architecture.md) for the data flow and extension points.

## Run the frontend

Requirements: Node.js 22.13 or newer.

```bash
npm install
npm run dev
```

Open the local URL printed by the development server. The default experience is the deterministic mock trace.

Validation commands:

```bash
npm run typecheck
npm run lint
npm test
npm run build
```

## Run the API

Use a separate Python 3.11+ environment. Installing the full requirements includes PyTorch and Transformers.

```bash
cd apps/api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

For lightweight API tests without downloading PyTorch or a model:

```bash
cd apps/api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

## Environment

Copy `.env.example` to `.env.local` for frontend development.

| Variable | Default | Purpose |
| --- | --- | --- |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | FastAPI origin |
| `TRACEFORM_MODEL_ID` | `Qwen/Qwen2.5-0.5B-Instruct` | Default real-trace model |
| `HF_HOME` | Hugging Face default | Optional model cache location |

The model adapter selects CUDA when available, then MPS, then CPU. Interpretability runs request eager attention because optimized attention implementations may not expose attention weights.

## API overview

```text
POST /api/runs
GET  /api/runs/{run_id}
GET  /api/runs/{run_id}/graph
GET  /api/runs/{run_id}/tensors/{tensor_id}
GET  /api/runs/{run_id}/tensors/{tensor_id}/slice
POST /api/sampling/replay
WS   /ws/runs/{run_id}
```

Create a mock run:

```bash
curl -X POST http://localhost:8000/api/runs \
  -H 'content-type: application/json' \
  -d '{"prompt":"The capital of Germany is","mode":"mock"}'
```

Use `"mode":"real"` to load the actual configured Qwen model. Real runs never import the mock fixture module.

## Scientific boundaries

- Mock values are deterministic fixtures and are labelled `mock` or `fixture` everywhere they appear.
- Real-mode values are captured from the loaded model or explicitly marked as derived summaries.
- “Trace prediction” is an exploration view, not a causal attribution claim.
- Attention weights do not by themselves establish feature importance or causality.
- Full activation patching, interventions, UMAP/t-SNE computation, persistent tensor storage, multi-model adapters, and dense-canvas rendering are future phases.
- The in-memory tensor store is intended for local development; restarting the API clears traces.

## Adding another model later

Implement `ModelAdapter` in `apps/api/app/adapters`, map the architecture’s true operations and module names, then register the adapter in the run service. The frontend consumes architecture-neutral graph nodes, semantic edges, tensor references, provenance, and model metadata; it does not import Qwen modules.
