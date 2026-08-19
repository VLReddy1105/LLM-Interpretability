from __future__ import annotations

import asyncio
from threading import RLock
from uuid import UUID

from app.adapters.qwen import QwenAdapter
from app.schemas.trace import (
    CreateRunRequest,
    ModelMetadata,
    RunMode,
    RunSummary,
    TokenTrace,
)
from app.services.events import EventBroker
from app.tracing.tensor_store import InMemoryTensorStore


MOCK_METADATA = ModelMetadata(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    architecture="Qwen2ForCausalLM",
    layers=24,
    hidden_size=896,
    attention_heads=14,
    kv_heads=2,
    head_dimension=64,
    intermediate_size=4864,
    vocabulary_size=151936,
    rope_theta=1_000_000.0,
    rms_norm_epsilon=1e-6,
    attention_implementation="fixture",
)

MOCK_TOKENS = [
    TokenTrace(text="The", decoded="The", token_id=785, position=0, word_index=0),
    TokenTrace(text="Ġcapital", decoded=" capital", token_id=6722, position=1, word_index=1),
    TokenTrace(text="Ġof", decoded=" of", token_id=315, position=2, word_index=2),
    TokenTrace(text="ĠGermany", decoded=" Germany", token_id=5543, position=3, word_index=3),
    TokenTrace(text="Ġis", decoded=" is", token_id=374, position=4, word_index=4),
]


class RunService:
    def __init__(self, tensors: InMemoryTensorStore, events: EventBroker) -> None:
        self._runs: dict[UUID, RunSummary] = {}
        self._tensors = tensors
        self._events = events
        self._lock = RLock()

    async def create(self, request: CreateRunRequest) -> RunSummary:
        if request.mode is RunMode.MOCK:
            run = RunSummary(
                status="complete",
                mode=request.mode,
                prompt=request.prompt,
                output=f"{request.prompt} Berlin",
                model=MOCK_METADATA,
                tokens=MOCK_TOKENS,
                generation=request.generation,
            )
            with self._lock:
                self._runs[run.run_id] = run
            for event, payload in (
                ("run.started", {}),
                ("tokenization.completed", {"token_count": len(run.tokens)}),
                ("embedding.completed", {"shape": [len(run.tokens), run.model.hidden_size]}),
                ("generation.step.completed", {"step": 0, "token": "Berlin", "provenance": "fixture"}),
                ("run.completed", {"output": run.output}),
            ):
                self._events.publish(run.run_id, event, payload)
            return run

        adapter = QwenAdapter(request.model_id, self._tensors)
        metadata = await asyncio.to_thread(adapter.inspect_metadata)
        tokens = await asyncio.to_thread(adapter.tokenize, request.prompt)
        run = RunSummary(
            status="running",
            mode=request.mode,
            prompt=request.prompt,
            model=metadata,
            tokens=tokens,
            generation=request.generation,
        )
        with self._lock:
            self._runs[run.run_id] = run
        self._events.publish(run.run_id, "run.started", {"device": "auto"})
        self._events.publish(run.run_id, "tokenization.completed", {"token_count": len(tokens)})
        asyncio.create_task(self._execute_real(run.run_id, adapter))
        return run

    async def _execute_real(self, run_id: UUID, adapter: QwenAdapter) -> None:
        run = self._runs[run_id]

        def progress(event: str, payload: dict) -> None:
            self._events.publish(run_id, event, payload)

        try:
            token_id, token, references = await asyncio.to_thread(
                adapter.trace_next_token,
                run.prompt,
                str(run_id),
                0,
                progress,
            )
            run.output = run.prompt + token
            run.tensor_references = references
            run.status = "complete"
            self._events.publish(run_id, "token.selected", {"token_id": token_id, "token": token})
            self._events.publish(run_id, "generation.step.completed", {"step": 0, "token": token})
            self._events.publish(run_id, "run.completed", {"output": run.output})
        except Exception as exc:  # surfaced through typed run state and websocket
            run.status = "error"
            run.error = str(exc)
            self._events.publish(run_id, "run.error", {"message": str(exc)})

    def get(self, run_id: UUID) -> RunSummary | None:
        with self._lock:
            return self._runs.get(run_id)
