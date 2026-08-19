from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, model_validator


class Provenance(str, Enum):
    CAPTURED = "captured"
    DERIVED = "derived"
    SUMMARY = "summary"
    FIXTURE = "fixture"


class RunMode(str, Enum):
    REAL = "real"
    MOCK = "mock"


class GenerationSettings(BaseModel):
    temperature: float = Field(default=0.7, gt=0, le=5)
    top_k: int = Field(default=40, ge=1, le=500)
    top_p: float = Field(default=0.9, gt=0, le=1)
    max_new_tokens: int = Field(default=8, ge=1, le=64)


class CreateRunRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4096)
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    mode: RunMode = RunMode.MOCK
    generation: GenerationSettings = Field(default_factory=GenerationSettings)

    @model_validator(mode="after")
    def strip_prompt(self) -> "CreateRunRequest":
        self.prompt = self.prompt.strip()
        if not self.prompt:
            raise ValueError("prompt cannot be blank")
        return self


class ModelMetadata(BaseModel):
    model_id: str
    architecture: str
    layers: int
    hidden_size: int
    attention_heads: int
    kv_heads: int
    head_dimension: int
    intermediate_size: int
    vocabulary_size: int
    rope_theta: float | None = None
    rms_norm_epsilon: float | None = None
    attention_implementation: str | None = None


class TokenTrace(BaseModel):
    text: str
    decoded: str
    token_id: int
    position: int
    special: bool = False
    word_index: int | None = None


class TensorSummary(BaseModel):
    shape: list[int]
    dtype: str
    device: str
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    norm: float | None = None
    provenance: Provenance


class TensorReference(BaseModel):
    tensor_id: UUID
    run_id: UUID
    generation_step: int
    layer: int | None = None
    component: str
    name: str
    summary: TensorSummary


class GraphNode(BaseModel):
    id: str
    kind: str
    label: str
    layer: int | None = None
    expandable: bool = False
    tensor_ids: list[UUID] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    relation: Literal["data-flow", "residual", "attention", "projection", "multiplication", "sampling"]
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphTrace(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    direction: Literal["RIGHT"] = "RIGHT"


class RunSummary(BaseModel):
    run_id: UUID = Field(default_factory=uuid4)
    status: Literal["queued", "running", "complete", "error"] = "queued"
    mode: RunMode
    prompt: str
    output: str = ""
    model: ModelMetadata
    tokens: list[TokenTrace] = Field(default_factory=list)
    tensor_references: list[TensorReference] = Field(default_factory=list)
    generation: GenerationSettings
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    error: str | None = None


class SamplingReplayRequest(BaseModel):
    logits: list[float]
    token_ids: list[int]
    temperature: float = Field(gt=0, le=5)
    top_k: int = Field(ge=1)
    top_p: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def equal_lengths(self) -> "SamplingReplayRequest":
        if len(self.logits) != len(self.token_ids):
            raise ValueError("logits and token_ids must have equal length")
        if not self.logits:
            raise ValueError("at least one logit is required")
        return self


class SamplingCandidate(BaseModel):
    token_id: int
    logit: float
    probability: float
    cumulative_probability: float
    eligible: bool


class WebSocketEvent(BaseModel):
    event: str
    run_id: UUID
    sequence: int
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
