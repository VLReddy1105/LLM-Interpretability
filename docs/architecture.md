# Traceform architecture

## Data flow

1. `POST /api/runs` validates the prompt and generation settings.
2. Mock mode returns a deterministic contract. Real mode asks the selected adapter to inspect its runtime configuration and tokenizer.
3. A real Qwen run switches attention to an interpretable eager implementation and executes under `torch.inference_mode()`.
4. Targeted hooks detach captured tensors, convert them to CPU values, and place payloads in the tensor store.
5. The top-level run contains only tensor references and summaries. Tensor payloads are fetched by ID and slice.
6. WebSocket events reveal tokenization, layers, logits, selection, and completion progressively.
7. The client renders the graph with React Flow, calculates positions with ELK, and keeps visual state in Zustand.

## Separation of concerns

| Concern | Location |
| --- | --- |
| Model execution | `apps/api/app/adapters` |
| Interpretability extraction | `apps/api/app/tracing` |
| Graph serialization | `apps/api/app/services/graph.py` |
| API and streaming | `apps/api/app/main.py`, `services/events.py` |
| Graph rendering | `features/graph` |
| Specialist matrices | `features/attention`, `features/inspector` |
| Sampling replay | `features/sampling`, `services/sampling.py` |
| Client interaction state | `stores/use-visualizer-store.ts` |

## Provenance

Every tensor summary and inspectable number carries one of four sources:

- `captured`: emitted by the actual runtime model or hook.
- `derived`: mathematically computed from captured data.
- `summary`: reduced statistics such as norms or means.
- `fixture`: deterministic development data, never imported by real mode.

## Memory policy

The initial response sends graph structure, tensor metadata, summaries, and generation events. Large tensors stay server-side. UI requests identify a run, generation step, layer, component, tensor, and slice. Future persistent stores can implement the same interface without changing the graph contract.
