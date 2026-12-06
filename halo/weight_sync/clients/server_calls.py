"""A blocking server call run on a background thread, joined later, and the wait over several at once."""

import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import requests

logger = logging.getLogger(__name__)

_TIMEOUTS = (TimeoutError, requests.exceptions.Timeout)

_pool_lock = threading.Lock()
_idle_workers: list[queue.SimpleQueue[Callable[[], None]]] = []


def _worker_loop(work_queue: queue.SimpleQueue[Callable[[], None]]) -> None:
    while True:
        task = work_queue.get()
        try:
            task()
        finally:
            with _pool_lock:
                _idle_workers.append(work_queue)


def _submit_daemon_call(task: Callable[[], None]) -> None:
    """Run ``task`` on an idle cached daemon worker, or spawn an unbounded daemon worker when all are busy."""
    with _pool_lock:
        work_queue = _idle_workers.pop() if _idle_workers else None
    if work_queue is not None:
        work_queue.put(task)
        return
    work_queue = queue.SimpleQueue()
    work_queue.put(task)
    threading.Thread(target=_worker_loop, args=(work_queue,), daemon=True).start()


def map_concurrently(fn: Callable[..., Any], *iterables: Any, max_workers: int | None = None) -> list[Any]:
    """``fn`` over ``iterables`` (as :func:`map`), one thread per item up to ``max_workers``, in input
    order and stopping at the shortest iterable; the first failure raises once all finish."""
    items = list(zip(*iterables, strict=False))
    if not items:
        return []
    workers = len(items) if max_workers is None else min(len(items), max_workers)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(lambda args: fn(*args), items))


@contextmanager
def announced_wait(server: str, what: str, bound_s: float) -> Iterator[None]:
    """Say which server a bounded wait is on, for what and for how long, once at its start, and once more if the
    block ends in a timeout; a wait that ends early says nothing further. The timeout is re-raised."""
    logger.info(f"Waiting on {server} for {what}, for at most {bound_s:.0f}s")
    try:
        yield
    except _TIMEOUTS:
        logger.warning(f"Gave up waiting on {server} for {what} after {bound_s:.0f}s")
        raise


def wait_announced(call: "AsyncCall", server: str, what: str, bound_s: float) -> None:
    """Join ``call`` for at most ``bound_s`` under :func:`announced_wait`. A call still running after the join or
    ended in a timeout has expired and is logged once; it is left running, and no error is raised."""
    try:
        with announced_wait(server, what, bound_s):
            call.join(bound_s)
            if call.is_alive():
                raise TimeoutError(what)
            if isinstance(call.error, _TIMEOUTS):
                raise call.error
    except _TIMEOUTS:
        pass


class AsyncCall:
    def __init__(self, fn, name: str = "server call"):
        self.error: Exception | None = None
        self.result = None
        self.name = name
        self._done = threading.Event()
        self._waiters_lock = threading.Lock()
        self._waiters: list[threading.Condition] = []
        self._launch(fn)

    def _launch(self, fn: Callable[[], Any]) -> None:
        threading.Thread(target=self._run, args=(fn,), daemon=True).start()

    def _run(self, fn):
        try:
            self.result = fn()
        except Exception as e:
            self.error = e
        finally:
            self._done.set()
            with self._waiters_lock:
                waiters = list(self._waiters)
                self._waiters.clear()
            for cond in waiters:
                with cond:
                    cond.notify_all()

    def _notify_on_done(self, cond: threading.Condition) -> None:
        with self._waiters_lock:
            if not self._done.is_set():
                self._waiters.append(cond)
                return
        with cond:
            cond.notify_all()

    def is_alive(self) -> bool:
        return not self._done.is_set()

    def wait(self, timeout: float):
        """Join within ``timeout`` seconds, re-raising the call's error; a call still running raises TimeoutError."""
        if not self._done.wait(timeout=timeout):
            raise TimeoutError(f"{self.name} still blocked after {timeout:.0f}s — server wedged?")
        if self.error:
            raise self.error

    def join(self, grace: float) -> "AsyncCall":
        """Wait up to ``grace`` seconds for a call still in flight once the local side failed, which may yet
        record the server's own rejection or hand back a resource only this handle holds."""
        self._done.wait(timeout=grace)
        return self


class PooledAsyncCall(AsyncCall):
    """An :class:`AsyncCall` executed on an unbounded daemon worker pool instead of spawning a fresh OS thread."""

    def _launch(self, fn: Callable[[], Any]) -> None:
        _submit_daemon_call(lambda: self._run(fn))


def wait_for_calls(calls: list[AsyncCall], timeout: float) -> None:
    """Block until every call returned, raising as soon as one fails."""
    if not calls:
        return
    cond = threading.Condition()
    has_poll_only = False
    for call in calls:
        notify = getattr(call, "_notify_on_done", None)
        if notify is not None:
            notify(cond)
        elif call.is_alive():
            has_poll_only = True
    deadline = time.monotonic() + timeout
    with cond:
        while True:
            for call in calls:
                if call.error is not None:
                    raise call.error
            if not any(call.is_alive() for call in calls):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                blocked = ", ".join(call.name for call in calls if call.is_alive())
                raise TimeoutError(f"Weight-transfer setup still blocked after {timeout:.0f}s: {blocked}")
            cond.wait(timeout=min(remaining, 0.01) if has_poll_only else remaining)
