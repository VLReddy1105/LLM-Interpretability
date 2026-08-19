from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any
from uuid import UUID, uuid4

from app.schemas.trace import Provenance, TensorReference, TensorSummary


@dataclass(slots=True)
class StoredTensor:
    reference: TensorReference
    payload: Any


class InMemoryTensorStore:
    """Development tensor store. Payloads never enter the top-level run response."""

    def __init__(self) -> None:
        self._items: dict[UUID, StoredTensor] = {}
        self._lock = RLock()

    def put(
        self,
        *,
        run_id: UUID,
        generation_step: int,
        component: str,
        name: str,
        payload: Any,
        summary: TensorSummary,
        layer: int | None = None,
    ) -> TensorReference:
        tensor_id = uuid4()
        reference = TensorReference(
            tensor_id=tensor_id,
            run_id=run_id,
            generation_step=generation_step,
            layer=layer,
            component=component,
            name=name,
            summary=summary,
        )
        with self._lock:
            self._items[tensor_id] = StoredTensor(reference=reference, payload=payload)
        return reference

    def get(self, tensor_id: UUID, run_id: UUID | None = None) -> StoredTensor | None:
        with self._lock:
            stored = self._items.get(tensor_id)
        if stored is None or (run_id is not None and stored.reference.run_id != run_id):
            return None
        return stored

    def for_run(self, run_id: UUID) -> list[TensorReference]:
        with self._lock:
            return [item.reference for item in self._items.values() if item.reference.run_id == run_id]

    def delete_run(self, run_id: UUID) -> int:
        with self._lock:
            targets = [key for key, item in self._items.items() if item.reference.run_id == run_id]
            for key in targets:
                del self._items[key]
        return len(targets)


def summarize_tensor(tensor: Any, provenance: Provenance) -> TensorSummary:
    detached = tensor.detach().float().cpu() if hasattr(tensor, "detach") else tensor
    return TensorSummary(
        shape=list(tensor.shape),
        dtype=str(tensor.dtype).replace("torch.", ""),
        device=str(tensor.device),
        minimum=float(detached.min().item()),
        maximum=float(detached.max().item()),
        mean=float(detached.mean().item()),
        norm=float(detached.norm().item()),
        provenance=provenance,
    )


tensor_store = InMemoryTensorStore()
