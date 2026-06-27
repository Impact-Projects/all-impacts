import logging
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

EventHandler = Callable[["Event"], None]


@dataclass
class Event:
    type: str
    data: Any = None
    sender: Optional[str] = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __repr__(self) -> str:
        return (
            f"Event(type={self.type!r}, sender={self.sender!r}, "
            f"id={self.id!r})"
        )


class EventBus:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[EventHandler]] = {}
        self._history: list[Event] = []
        self._history_limit: int = 1000
        self._wildcard_subscribers: list[EventHandler] = []
        self._async_handlers: dict[str, list[EventHandler]] = {}
        self._wildcard_async_handlers: list[EventHandler] = []

    def subscribe(
        self,
        event_type: str,
        handler: EventHandler,
        async_: bool = False,
    ) -> None:
        with self._lock:
            if async_:
                target = self._async_handlers
                wildcard_target = self._wildcard_async_handlers
            else:
                target = self._subscribers
                wildcard_target = self._wildcard_subscribers
            if event_type == "*":
                wildcard_target.append(handler)
            else:
                target.setdefault(event_type, []).append(handler)

    def unsubscribe(
        self,
        event_type: str,
        handler: EventHandler,
        async_: bool = False,
    ) -> None:
        with self._lock:
            if async_:
                target = self._async_handlers
                wildcard_target = self._wildcard_async_handlers
            else:
                target = self._subscribers
                wildcard_target = self._wildcard_subscribers
            if event_type == "*":
                if handler in wildcard_target:
                    wildcard_target.remove(handler)
            else:
                handlers = target.get(event_type)
                if handlers and handler in handlers:
                    handlers.remove(handler)

    def publish(self, event: Event, sender: Optional[str] = None) -> None:
        if sender is not None:
            event.sender = sender
        with self._lock:
            self._history.append(event)
            if len(self._history) > self._history_limit:
                self._history.pop(0)
            sync_handlers = list(
                self._subscribers.get(event.type, [])
            )
            wildcard = list(self._wildcard_subscribers)
            async_handlers = list(
                self._async_handlers.get(event.type, [])
            )

        for handler in sync_handlers:
            try:
                handler(event)
            except Exception as exc:
                logger.error(
                    "Event handler %s failed for event %s: %s",
                    handler, event.type, exc,
                )

        for handler in wildcard:
            try:
                handler(event)
            except Exception as exc:
                logger.error(
                    "Wildcard handler %s failed for event %s: %s",
                    handler, event.type, exc,
                )

        for handler in async_handlers:
            t = threading.Thread(
                target=self._run_async_handler,
                args=(handler, event),
                daemon=True,
            )
            t.start()

    def publish_sync(self, event_type: str, data: Any = None, sender: Optional[str] = None) -> Event:
        event = Event(type=event_type, data=data, sender=sender)
        self.publish(event, sender=sender)
        return event

    def subscribe_all(self, handler: EventHandler, async_: bool = False) -> None:
        self.subscribe("*", handler, async_=async_)

    def clear(self) -> None:
        with self._lock:
            self._subscribers.clear()
            self._wildcard_subscribers.clear()
            self._async_handlers.clear()
            self._wildcard_async_handlers.clear()
            self._history.clear()

    def get_history(
        self,
        event_type: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[Event]:
        with self._lock:
            events = self._history
            if event_type is not None:
                events = [e for e in events if e.type == event_type]
            if limit is not None:
                events = events[-limit:]
            return list(events)

    def set_history_limit(self, limit: int) -> None:
        with self._lock:
            self._history_limit = limit
            while len(self._history) > limit:
                self._history.pop(0)

    def subscriber_count(self, event_type: Optional[str] = None) -> int:
        with self._lock:
            if event_type is None:
                total = len(self._wildcard_subscribers)
                for handlers in self._subscribers.values():
                    total += len(handlers)
                return total
            if event_type == "*":
                return len(self._wildcard_subscribers)
            return len(self._subscribers.get(event_type, []))

    def _run_async_handler(self, handler: EventHandler, event: Event) -> None:
        try:
            handler(event)
        except Exception as exc:
            logger.error(
                "Async handler %s failed for event %s: %s",
                handler, event.type, exc,
            )
