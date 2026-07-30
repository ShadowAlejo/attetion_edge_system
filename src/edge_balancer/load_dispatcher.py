"""Dispatcher central con colas de prioridad adaptativas y backpressure."""
import heapq
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ProcessingDestination(Enum):
    LOCAL_EDGE = "local_edge"
    FOG_OFFLOAD = "fog_offload"
    DROP = "drop"


@dataclass(order=True)
class PriorityItem:
    priority: float
    timestamp: float = field(compare=False)
    payload: Any = field(compare=False)


class LoadDispatcher:
    def __init__(self, queue_max_size: int = 64, backpressure_watermark: float = 0.85,
                 complexity_threshold_offload: float = 0.75,
                 complexity_threshold_local: float = 0.35):
        self.queue_max_size = queue_max_size
        self.backpressure_watermark = backpressure_watermark
        self.complexity_threshold_offload = complexity_threshold_offload
        self.complexity_threshold_local = complexity_threshold_local
        self._heap = []
        self._lock = threading.Lock()
        self._dropped_count = 0

    def decide_destination(self, c_vis: float) -> ProcessingDestination:
        """Decide si el ROI se procesa local, se envía al Fog, o se descarta por saturación."""
        with self._lock:
            occupancy = len(self._heap) / self.queue_max_size

        if occupancy >= self.backpressure_watermark:
            return ProcessingDestination.DROP

        if c_vis >= self.complexity_threshold_offload:
            return ProcessingDestination.FOG_OFFLOAD
        return ProcessingDestination.LOCAL_EDGE

    def enqueue(self, payload: Any, priority: float) -> bool:
        """Prioridad más alta = mayor urgencia (se invierte para heapq min-based)."""
        with self._lock:
            if len(self._heap) >= self.queue_max_size:
                self._dropped_count += 1
                return False
            item = PriorityItem(priority=-priority, timestamp=time.time(), payload=payload)
            heapq.heappush(self._heap, item)
            return True

    def dequeue(self) -> Optional[Any]:
        with self._lock:
            if not self._heap:
                return None
            item = heapq.heappop(self._heap)
            return item.payload

    def queue_occupancy(self) -> float:
        with self._lock:
            return len(self._heap) / self.queue_max_size

    def dropped_count(self) -> int:
        return self._dropped_count