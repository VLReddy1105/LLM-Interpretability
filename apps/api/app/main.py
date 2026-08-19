from __future__ import annotations

from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.schemas.trace import CreateRunRequest, GraphTrace, RunSummary, SamplingCandidate, SamplingReplayRequest
from app.services.events import event_broker
from app.services.graph import serialize_overview_graph
from app.services.runs import RunService
from app.services.sampling import replay_sampling
from app.tracing.tensor_store import tensor_store

app = FastAPI(title="Traceform API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
runs = RunService(tensor_store, event_broker)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/runs", response_model=RunSummary, status_code=201)
async def create_run(request: CreateRunRequest) -> RunSummary:
    return await runs.create(request)


@app.get("/api/runs/{run_id}", response_model=RunSummary)
def get_run(run_id: UUID) -> RunSummary:
    run = runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    run.tensor_references = tensor_store.for_run(run_id)
    return run


@app.get("/api/runs/{run_id}/graph", response_model=GraphTrace)
def get_graph(run_id: UUID) -> GraphTrace:
    run = runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return serialize_overview_graph(run.model)


@app.get("/api/runs/{run_id}/tensors/{tensor_id}")
def get_tensor_metadata(run_id: UUID, tensor_id: UUID):
    stored = tensor_store.get(tensor_id, run_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Tensor not found")
    return stored.reference


@app.get("/api/runs/{run_id}/tensors/{tensor_id}/slice")
def get_tensor_slice(
    run_id: UUID,
    tensor_id: UUID,
    start: int = Query(default=0, ge=0),
    limit: int = Query(default=256, ge=1, le=4096),
):
    stored = tensor_store.get(tensor_id, run_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Tensor not found")
    payload = stored.payload
    flat = payload.reshape(-1) if hasattr(payload, "reshape") else payload
    values = flat[start : start + limit]
    if hasattr(values, "tolist"):
        values = values.tolist()
    return {"tensor": stored.reference, "start": start, "count": len(values), "values": values}


@app.post("/api/sampling/replay", response_model=list[SamplingCandidate])
def sampling_replay(request: SamplingReplayRequest) -> list[SamplingCandidate]:
    return replay_sampling(request.logits, request.token_ids, request.temperature, request.top_k, request.top_p)


@app.websocket("/ws/runs/{run_id}")
async def run_events(websocket: WebSocket, run_id: UUID) -> None:
    await websocket.accept()
    queue, history = event_broker.subscribe(run_id)
    try:
        for event in history:
            await websocket.send_json(event.model_dump(mode="json"))
        while True:
            event = await queue.get()
            await websocket.send_json(event.model_dump(mode="json"))
    except WebSocketDisconnect:
        pass
    finally:
        event_broker.unsubscribe(run_id, queue)
