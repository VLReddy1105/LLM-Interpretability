from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from app.schemas.trace import ModelMetadata, TensorReference, TokenTrace

ProgressCallback = Callable[[str, dict[str, Any]], None]


class ModelAdapter(ABC):
    """Architecture boundary between model execution and trace serialization."""

    model_id: str

    @abstractmethod
    def inspect_metadata(self) -> ModelMetadata:
        """Read the runtime model configuration without inventing architecture values."""

    @abstractmethod
    def tokenize(self, prompt: str) -> list[TokenTrace]:
        """Return tokens emitted by the model's real tokenizer."""

    @abstractmethod
    def trace_next_token(
        self,
        prompt: str,
        run_id: str,
        generation_step: int,
        progress: ProgressCallback,
    ) -> tuple[int, str, list[TensorReference]]:
        """Execute one interpretable forward pass and persist lazily fetched tensors."""
