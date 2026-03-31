"""Event bus for model lifecycle events."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, ClassVar, Dict, List, Type, TypeVar

T = TypeVar('T', bound='ModelEvent')


@dataclass(frozen=True)
class ModelEvent:
    """Base model lifecycle event."""
    model: Any
    timestamp: datetime


@dataclass(frozen=True)
class ModelFittedEvent(ModelEvent):
    formula: str
    aic: float
    n_obs: int


@dataclass(frozen=True)
class ModelPredictionEvent(ModelEvent):
    n_predictions: int


@dataclass(frozen=True)
class ModelSavedEvent(ModelEvent):
    name: str
    tag: str


class EventBus:
    """Simple pub/sub event bus."""
    _subscribers: ClassVar[Dict[Type[ModelEvent], List[Callable[[ModelEvent], None]]]] = {}

    @classmethod
    def subscribe(cls, event_type: Type[T], callback: Callable[[T], None]) -> None:
        if event_type not in cls._subscribers:
            cls._subscribers[event_type] = []
        cls._subscribers[event_type].append(callback)

    @classmethod
    def publish(cls, event: ModelEvent) -> None:
        callbacks = cls._subscribers.get(type(event), [])
        for fn in callbacks:
            fn(event)

    @classmethod
    def clear(cls) -> None:
        cls._subscribers.clear()
