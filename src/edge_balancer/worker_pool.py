"""Pool de hilos/procesos para Workers Micro-Edge locales."""
import concurrent.futures
from typing import Callable, Any, List


class WorkerPool:
    def __init__(self, pool_size: int = 4, use_processes: bool = False):
        executor_cls = (concurrent.futures.ProcessPoolExecutor if use_processes
                         else concurrent.futures.ThreadPoolExecutor)
        self.executor = executor_cls(max_workers=pool_size)
        self._futures: List[concurrent.futures.Future] = []

    def submit(self, fn: Callable, *args, **kwargs) -> concurrent.futures.Future:
        future = self.executor.submit(fn, *args, **kwargs)
        self._futures.append(future)
        return future

    def collect_completed(self) -> List[Any]:
        """Recolecta resultados de futures ya completados sin bloquear."""
        done, pending = [], []
        results = []
        for f in self._futures:
            if f.done():
                try:
                    results.append(f.result())
                except Exception as e:
                    results.append({"error": str(e)})
            else:
                pending.append(f)
        self._futures = pending
        return results

    def shutdown(self, wait: bool = True):
        self.executor.shutdown(wait=wait)