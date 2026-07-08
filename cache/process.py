"""In-process vs. disaggregated cache manager.

Traditional KV-cache libraries run inside the inference engine's own
process: every cache store/load call executes on the same thread(s) doing
the actual attention/matmul compute, so heavy cache I/O and heavy
inference compute contend for the same resources and can't overlap.

A disaggregated cache manager runs as its own process/service. The
"inference engine" only ever sends it tiny control messages ("give me
block X", "here is block Y to store") over a queue; the bulk KV-tensor
movement happens inside the cache process, off the inference engine's
critical path, so the two can genuinely run concurrently.

This module simulates both modes with Python threads standing in for
separate processes (a thread's GIL release during ``time.sleep`` is
enough to demonstrate the overlap/contention difference without needing
real multiprocessing or a GPU).
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass

COMPUTE_TIME_S = 0.02          # simulated per-token attention/matmul work
CACHE_IO_TIME_S = 0.02         # simulated per-block cache store/load work


@dataclass
class RunResult:
    mode: str
    wall_time_s: float


def run_in_process(n_requests: int = 8) -> RunResult:
    """Cache I/O and inference compute share one thread: they execute
    strictly back-to-back for every request, so total time is the sum of
    both, every time."""
    start = time.monotonic()
    for _ in range(n_requests):
        time.sleep(CACHE_IO_TIME_S)   # cache store/load blocks the engine
        time.sleep(COMPUTE_TIME_S)    # ... before compute can even start
    return RunResult(mode="in-process", wall_time_s=time.monotonic() - start)


def run_disaggregated(n_requests: int = 8) -> RunResult:
    """Cache I/O happens in a separate worker thread ("process"); the
    inference engine only exchanges small control messages with it and
    keeps computing for the *next* request while the cache process
    handles I/O for a previous one -- so wall time approaches
    ``max(total_compute, total_cache_io)`` instead of their sum."""
    control_q: "queue.Queue[int]" = queue.Queue()
    done_q: "queue.Queue[int]" = queue.Queue()

    def cache_process():
        while True:
            item = control_q.get()
            if item is None:
                return
            time.sleep(CACHE_IO_TIME_S)  # heavy KV tensor movement, off-engine
            done_q.put(item)

    worker = threading.Thread(target=cache_process, daemon=True)
    worker.start()

    start = time.monotonic()
    for i in range(n_requests):
        control_q.put(i)          # tiny control message: "here's block i"
        time.sleep(COMPUTE_TIME_S)  # engine keeps computing concurrently
    for _ in range(n_requests):
        done_q.get()               # make sure all cache ops finished
    control_q.put(None)
    worker.join()
    return RunResult(mode="disaggregated", wall_time_s=time.monotonic() - start)
