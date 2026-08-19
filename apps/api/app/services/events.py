from __future__ import annotations

import asyncio
from collections import defaultdict
from uuid import UUID

from app.schemas.trace import WebSocketEvent


class EventBroker:
    def __init__(self) -> None:
        self._history: dict[UUID, list[WebSocketEvent]] = defaultdict(list)
        self._subscribers: dict[UUID, set[asyncio.Queue[WebSocketEvent]]] = defaultdict(set)

    def publish(self, run_id: UUID, event: str, payload: dict | None = None) -> WebSocketEvent:
        item = WebSocketEvent(
            event=event,
            run_id=run_id,
            sequence=len(self._history[run_id]),
            payload=payload or {},
        )
        self._history[run_id].append(item)
        for queue in tuple(self._subscribers[run_id]):
            queue.put_nowait(item)
        return item

    def subscribe(self, run_id: UUID) -> tuple[asyncio.Queue[WebSocketEvent], list[WebSocketEvent]]:
        queue: asyncio.Queue[WebSocketEvent] = asyncio.Queue()
        self._subscribers[run_id].add(queue)
        return queue, list(self._history.get(run_id, ()))

    def unsubscribe(self, run_id: UUID, queue: asyncio.Queue[WebSocketEvent]) -> None:
        self._subscribers[run_id].discard(queue)


event_broker = EventBroker()
