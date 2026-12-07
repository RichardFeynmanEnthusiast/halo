"""One weight update streamed to rollout servers, shared by a single server's client and by a group of servers: the chunk
buffer and the open, send and close of an update, over the engine steps a subclass supplies."""

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable

import torch

from halo.weight_sync.chunking import declared_co_load_groups, split_co_loaded
from halo.weight_sync.clients.server_calls import AsyncCall, PooledAsyncCall
from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S
from halo.weight_sync.transport.packed_broadcast import LARGE_DEVICE_PACKED_NUM_BUFFERS, PACKED_BUFFER_BYTES

logger = logging.getLogger(__name__)

_OPEN_ABORT_GRACE_S = 30.0
_OPEN_JOIN_FLOOR_S = 300.0


def _all_large_ride_solo(items: list[tuple[str, torch.Tensor]], buffer_size_bytes: int = PACKED_BUFFER_BYTES) -> bool:
    """Verify via the packed-buffer state machine that every >buffer_size_bytes contiguous tensor lands in a solo
    wire group."""
    group_len = 0
    size = 0
    has_large = False
    for _, tensor in items:
        nbytes = tensor.nbytes
        is_large = nbytes > buffer_size_bytes and tensor.is_contiguous()
        group_len += 1
        size += nbytes
        if is_large:
            has_large = True
        if size > buffer_size_bytes:
            if has_large and group_len != 1:
                return False
            group_len = 0
            size = 0
            has_large = False
    return not has_large


_FOUR_STREAM_PRIORITY: dict[bool, tuple[int, ...]] = {
    True: (0, 2, 1, 3),
    False: (1, 3, 0, 2),
}


def _order_large_for_wire_streams(
    large: list[tuple[str, torch.Tensor]],
    *,
    has_prefix: bool,
    num_streams: int = LARGE_DEVICE_PACKED_NUM_BUFFERS,
) -> list[tuple[str, torch.Tensor]]:
    """Assign solo >256 MiB tensors in descending blocks per wire stream so no stream fragments small-before-large
    and smaller solo tensors share the prefix stream."""
    count = len(large)
    if count <= 1 or num_streams <= 1:
        return large
    desc = sorted(large, key=lambda item: -item[1].nbytes)
    priority = _FOUR_STREAM_PRIORITY[has_prefix] if num_streams == 4 else tuple(range(num_streams))
    slots: list[list[tuple[str, torch.Tensor]]] = [[] for _ in range(num_streams)]
    cursor = 0
    for offset in priority:
        slot_len = (count + num_streams - 1 - offset) // num_streams
        slots[offset] = desc[cursor : cursor + slot_len]
        cursor += slot_len
    return [slots[idx % num_streams][idx // num_streams] for idx in range(count)]


class UpdateStream(ABC):
    """Snapshots buffered by reference, cut into chunks and sent into an update that opens with the first chunk and
    closes with the tail. A fact declared by annotation alone has no default, so a subclass that leaves one out fails
    by name where it is read. A client declares these on its class; a group, which wraps whichever backend its servers
    run, sets them on the instance."""

    BACKEND_NAME: str
    # Per-module parameter suffixes the engine's loader takes only together, so they ride one chunk.
    CO_LOADED_PARAM_GROUPS: tuple[tuple[str, ...], ...] = ()

    def __init__(self) -> None:
        # Set once an interrupted sync left the engine unservable; every later sync is refused with it.
        self._unusable_reason: str | None = None
        self._close_callbacks: list[Callable[[], None]] = []
        self._reset_buffer_state()

    @abstractmethod
    def _start_engine_update(self) -> None:
        """Quiesce the engine(s) and open their update; a failure leaves nothing paused and the sync replayable."""

    @abstractmethod
    def _broadcast_chunk(self, chunk: list[tuple[str, torch.Tensor]], final: bool) -> None:
        """Declare and broadcast one chunk, returning once the engine(s) have it; ``final`` marks the last."""

    @abstractmethod
    def _finish_engine_update(self, tail: list[tuple[str, torch.Tensor]]) -> None:
        """Send ``tail`` (possibly empty) as the final chunk and end the update's session."""

    @abstractmethod
    def _mark_unusable(self) -> None:
        """Refuse every later sync and leave the engine(s) paused, as they hold neither policy. Idempotent."""

    @abstractmethod
    def resume_engine(self) -> None:
        """Lift the pause after a sync; never raises on a server failure, which must not mask the real error."""

    @abstractmethod
    def require_resumed(self) -> None:
        """Raise when the pause stayed after a good push, as every rollout would then queue."""

    @abstractmethod
    def abort_weight_update(self) -> None:
        """Drop the buffer and close an update the sync cannot finish; never raises. Once a chunk went out the
        engine(s) hold neither policy and stay paused."""

    @abstractmethod
    def close_communicator(self, *, at_exit: bool = False) -> None:
        """Close an interrupted update, lift the pause and release the transport; ``at_exit`` is the exit hook's call."""

    @property
    def buffered_bytes(self) -> int:
        """Bytes buffered for the next chunk, members held for a co-load partner included."""
        return self._buffered_bytes

    @property
    def chunks_flushed(self) -> int:
        """Chunks sent so far in the current open update."""
        return self._chunks_sent

    @property
    def has_co_load_groups(self) -> bool:
        """Whether any co-load parameter group constrains wire ordering."""
        return bool(self._co_load_groups)

    @property
    def can_replay_sync(self) -> bool:
        """False once a chunk is on the wire: the trainer keeps no copy, so a replay would send only the tail."""
        return self._chunks_sent == 0

    def register_close_callback(self, callback: Callable[[], None]) -> None:
        """Register ``callback`` to run once when ``close_communicator`` tears down the sender."""
        if callback not in self._close_callbacks:
            self._close_callbacks.append(callback)

    def _run_close_callbacks(self) -> None:
        callbacks, self._close_callbacks = self._close_callbacks, []
        for callback in callbacks:
            try:
                callback()
            except Exception as e:
                logger.warning(f"Weight-sync close callback failed: {e}")

    def scope_co_load_groups(self, module_names: Iterable[str]) -> None:
        """Narrow the co-load groups to the members the pushed model's modules declare."""
        if isinstance(module_names, tuple) and module_names is self._scoped_module_names:
            return
        resolved = module_names if isinstance(module_names, tuple) else tuple(module_names)
        self._co_load_groups = declared_co_load_groups(self.CO_LOADED_PARAM_GROUPS, resolved)
        self._scoped_module_names = resolved

    def begin_open_update(self) -> None:
        """Start quiescing and opening the engine update on a background thread before the first chunk fills."""
        if self._update_open or self._pending_open is not None or self._unusable_reason is not None:
            return
        self._open_started_at = time.monotonic()
        self._pending_open = PooledAsyncCall(self._start_engine_update, name="open_weight_update")

    def buffer_param(self, name: str, snapshot: torch.Tensor) -> None:
        """Buffer a snapshot by reference for the next chunk; a pool shares it across streams, read-only."""
        self._param_buffer.append((name, snapshot))
        self._buffered_bytes += snapshot.nbytes
        if snapshot.is_cuda:
            stream = torch.cuda.current_stream(snapshot.device)
            self._snapshot_streams[stream.cuda_stream] = stream

    def drain_param_buffer(self) -> list[tuple[str, torch.Tensor]]:
        buffered = self._param_buffer
        self._param_buffer = []
        self._buffered_bytes = 0
        self._snapshot_streams.clear()
        return buffered

    def complete_snapshots(self) -> None:
        """Wait on an explicit host snapshot event or direct buffered streams; chunk flushes fence GPU-side."""
        if self._snapshot_event is not None:
            self._snapshot_event.synchronize()
            return
        if self._chunk_snapshot_event is None and self._snapshot_streams:
            event = self._record_chunk_snapshot_event([])
            if event is not None:
                event.synchronize()

    def flush_chunk(self) -> None:
        """Send what is buffered as one chunk into the open update; an incomplete co-load group stays buffered."""
        chunk, held = split_co_loaded(self._param_buffer, self._co_load_groups)
        if not chunk:
            return
        self._chunk_snapshot_event = self._record_chunk_snapshot_event(held)
        try:
            if not self._update_open:
                self.complete_snapshots()
                self._open_update()
            self._transmit_chunk(chunk)
        finally:
            self._chunk_snapshot_event = None
        # Dropped only once on the wire, as a replayable failed chunk is re-sent by the reconnect path.
        self._param_buffer = held
        self._buffered_bytes = sum(snapshot.nbytes for _, snapshot in held)

    def finish_weight_update(self) -> None:
        """Send the tail chunk, close the update and resume the engine(s); no-op if nothing was buffered."""
        if not self._param_buffer and not self._update_open and self._pending_open is None:
            return
        # A group still incomplete at the tail never completes, and the engine drops a lone half silently.
        _, held = split_co_loaded(self._param_buffer, self._co_load_groups)
        if held:
            raise RuntimeError(
                f"the weight sync ended with co-loaded parameters missing their partners: "
                f"{[name for name, _ in held]}. The {self.BACKEND_NAME} loader discards a half that "
                f"arrives on its own, so this update cannot be closed as complete."
            )
        self._open_update()
        self._close_update(self._param_buffer)
        self.drain_param_buffer()  # only once the tail landed
        self.last_chunks_sent = self._chunks_sent
        # A later failure before the next open concerns an engine this sync finished with.
        self._chunks_sent = 0

    def _reset_buffer_state(self) -> None:
        self._param_buffer: list[tuple[str, torch.Tensor]] = []
        self._buffered_bytes = 0
        self._co_load_groups = self.CO_LOADED_PARAM_GROUPS
        self._scoped_module_names: tuple[str, ...] | None = None
        self._update_open = False
        # Non-zero means the engine is partly rewritten.
        self._chunks_sent = 0
        self.last_chunks_sent = 0
        self.open_overlap_ms = 0.0
        self._open_started_at: float | None = None
        self._pending_open: AsyncCall | None = None
        self._snapshot_event: torch.cuda.Event | None = None
        self._snapshot_streams: dict[int, torch.cuda.Stream] = {}
        self._chunk_snapshot_event: torch.cuda.Event | None = None

    def _join_pending_open(self, *, aborting: bool = False) -> None:
        pending, self._pending_open = self._pending_open, None
        if pending is None:
            return
        if aborting:
            pending.join(_OPEN_ABORT_GRACE_S)
            if not pending.is_alive() and pending.error is None:
                self._update_open = True
            self._open_started_at = None
            return
        elapsed_before_join = (
            (time.monotonic() - self._open_started_at) * 1000.0 if self._open_started_at is not None else 0.0
        )
        pending.wait(timeout=max(CHUNK_SYNC_TIMEOUT_S, _OPEN_JOIN_FLOOR_S))
        if self._open_started_at is not None:
            total_ms = (time.monotonic() - self._open_started_at) * 1000.0
            self.open_overlap_ms = min(elapsed_before_join, total_ms)
            self._open_started_at = None
        self._update_open = True

    def _record_chunk_snapshot_event(self, held: list[tuple[str, torch.Tensor]]) -> torch.cuda.Event | None:
        """Record at most one stream-ordering event covering all buffered CUDA snapshots without blocking the host."""
        event, self._snapshot_event = self._snapshot_event, None
        streams = tuple(self._snapshot_streams.values())
        if not any(tensor.is_cuda for _, tensor in held):
            self._snapshot_streams.clear()
        if event is not None:
            return event
        if not streams:
            return None
        anchor = streams[-1]
        for stream in streams[:-1]:
            join_ev = torch.cuda.Event()
            join_ev.record(stream)
            anchor.wait_event(join_ev)
        chunk_event = torch.cuda.Event()
        chunk_event.record(anchor)
        return chunk_event

    def _open_update(self) -> None:
        if self._update_open:
            self._pending_open = None
            return
        if self._unusable_reason is not None:
            self._pending_open = None
            raise RuntimeError(self._unusable_reason)
        # Before the engine is touched, so a failure to open leaves the sync replayable.
        self._chunks_sent = 0
        if self._pending_open is not None:
            self._join_pending_open(aborting=False)
        else:
            self.open_overlap_ms = 0.0
            self._start_engine_update()
            self._update_open = True

    def _partition_chunk_for_wire(self, chunk: list[tuple[str, torch.Tensor]]) -> list[tuple[str, torch.Tensor]]:
        """Overlap one closed >256 MiB small-tensor prefix slab ahead of solo zero-copy >256 MiB tensors on vLLM."""
        if self._co_load_groups or self.BACKEND_NAME.lower() != "vllm":
            return chunk
        if any(getattr(tensor, "dtype", None) == torch.float8_e4m3fn for _, tensor in chunk):
            return chunk
        large: list[tuple[str, torch.Tensor]] = []
        small_by_module: dict[str, list[tuple[str, torch.Tensor]]] = {}
        for item in chunk:
            name, tensor = item
            if tensor.nbytes > PACKED_BUFFER_BYTES and tensor.is_contiguous():
                large.append(item)
            else:
                module_key = name.rsplit(".", 1)[0] if "." in name else name
                small_by_module.setdefault(module_key, []).append(item)
        if not large:
            return chunk
        small = [item for group in small_by_module.values() for item in group]
        prefix_end = 0
        size = 0
        for idx, (_, tensor) in enumerate(small):
            nbytes = tensor.nbytes
            if nbytes > PACKED_BUFFER_BYTES:
                break
            size += nbytes
            if size > PACKED_BUFFER_BYTES:
                prefix_end = idx + 1
                break
        ordered_large = _order_large_for_wire_streams(large, has_prefix=bool(prefix_end))
        reordered = (
            [*small[:prefix_end], *ordered_large, *small[prefix_end:]] if prefix_end else [*ordered_large, *small]
        )
        if not _all_large_ride_solo(reordered):
            return [*ordered_large, *small]
        return reordered

    def _transmit_chunk(self, chunk: list[tuple[str, torch.Tensor]], final: bool = False) -> None:
        """Put one chunk on the wire, counting it and disowning the engine when it fails mid-update."""
        if not chunk:
            return
        chunk = self._partition_chunk_for_wire(chunk)
        try:
            self._broadcast_chunk(chunk, final)
        except BaseException:
            # Marked before the close's finally would resume the engine.
            if self._chunks_sent:
                self._mark_unusable()
            raise
        self._chunks_sent += 1

    def _close_update(self, tail: list[tuple[str, torch.Tensor]]) -> None:
        """Send the final chunk, close the update and resume, whatever the tail does. ``_chunks_sent`` stays, so a
        failed close still reports the sync unreplayable."""
        snapshot_error: Exception | None = None
        self._chunk_snapshot_event = self._record_chunk_snapshot_event([]) if tail else None
        try:
            try:
                self.complete_snapshots()
            except Exception as e:
                # Only the close can end the open update. The tail goes, as its copies may not have landed.
                logger.error(f"Weight-sync snapshots did not complete: {e}")
                snapshot_error, tail, self._chunk_snapshot_event = e, [], None
                if self._chunks_sent:
                    # Dropping the tail after earlier chunks landed leaves a mixed model, as a failed chunk does.
                    self._mark_unusable()
            self._finish_engine_update(tail)
        except BaseException:
            # A close that failed after chunks landed leaves the reload unfinished: the pause stays, as for a failed
            # chunk, and is marked before the finally would lift it.
            if self._chunks_sent:
                self._mark_unusable()
            raise
        finally:
            self._chunk_snapshot_event = None
            self._update_open = False
            self.resume_engine()
        if snapshot_error is not None:
            raise snapshot_error
        self.require_resumed()
