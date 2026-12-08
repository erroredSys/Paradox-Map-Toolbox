"""Run per-pixel numpy work in row chunks on several threads ("render buckets"). numpy releases
the GIL inside its loops, so noise over a big grid gets close to one core per chunk.

Safety rules this module relies on (and keeps):
- The work is pure: each chunk reads its own slice of the inputs and returns a new array; nothing
  shared is written. So results are exactly the same as running it in one go, on any number of
  cores, and the same seed always gives the same map.
- No nesting: code already running inside a pool worker runs serially (a worker waiting for
  tasks queued behind it could deadlock the pool).
- Cancellation: a background job registers its cancelled() check for its thread (set_cancel);
  every chunk checks it before it starts, so a stale render stops within one chunk instead of
  holding the pool while a newer one waits.
- Errors in a chunk (including Cancelled) are raised in the calling thread, where the Cooker
  reports them to the console as usual.
- shutdown() on exit cancels queued chunks and stops new ones (callers fall back to serial).
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import CancelledError as FutureCancelled
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .types import Cancelled

WORKERS = max(1, min(8, (os.cpu_count() or 1)))
MIN_SIZE = 200_000  # smaller arrays aren't worth splitting
CHUNKS_PER_WORKER = 2  # smaller chunks: cancellation is noticed sooner
_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()
_closed = False
_local = threading.local()  # .inside: running in a pool worker; .cancel: the job's cancelled()


def set_cancel(cancelled) -> None:
    """Register the current thread's job cancellation check (None clears it)."""
    _local.cancel = cancelled


def _get_pool() -> ThreadPoolExecutor | None:
    global _pool
    with _pool_lock:
        if _pool is None and not _closed:
            _pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="noise")
        return _pool


def shutdown() -> None:
    """On exit: drop queued chunks, refuse new ones (callers then run serially)."""
    global _pool, _closed
    with _pool_lock:
        _closed = True
        pool, _pool = _pool, None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def by_rows(fn, x: np.ndarray, y: np.ndarray, *args):
    """fn(x, y, *args) -> array shaped like x, computed in row chunks in parallel when x is big."""
    cancel = getattr(_local, "cancel", None)
    if cancel is not None and cancel():
        raise Cancelled()
    if (WORKERS < 2 or getattr(_local, "inside", False) or not isinstance(x, np.ndarray)
            or not isinstance(y, np.ndarray) or x.shape != y.shape or x.ndim == 0
            or x.size < MIN_SIZE or x.shape[0] < WORKERS * CHUNKS_PER_WORKER):
        return fn(x, y, *args)
    pool = _get_pool()
    if pool is None:
        return fn(x, y, *args)
    n = WORKERS * CHUNKS_PER_WORKER
    bounds = np.linspace(0, x.shape[0], n + 1).astype(int)

    def run(i):
        if cancel is not None and cancel():
            raise Cancelled()
        _local.inside = True
        try:
            a, b = bounds[i], bounds[i + 1]
            return fn(x[a:b], y[a:b], *args)
        finally:
            _local.inside = False

    try:
        futures = [pool.submit(run, i) for i in range(n)]
    except RuntimeError:  # the pool was shut down (program closing)
        return fn(x, y, *args)
    try:
        parts = [f.result() for f in futures]
    except FutureCancelled:  # shut down while this ran (program closing)
        raise Cancelled() from None
    except BaseException:
        for f in futures:
            f.cancel()  # don't leave this job's queued chunks to slow down the next one
        raise
    return np.concatenate(parts, axis=0)
