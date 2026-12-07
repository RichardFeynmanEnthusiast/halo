"""A weight-sync chunk staged once into the buffers a broadcast reads, for every communicator that sends it. Memory
held for staging is one chunk (the largest tensor, when it rides alone), however many servers receive it."""

import threading
import weakref
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext

import torch

from halo.weight_sync.chunking import WEIGHT_SYNC_CHUNK_BYTES, chunk_budget, is_large_sync_device
from halo.weight_sync.transport.packed_broadcast import (
    PACKED_BUFFER_BYTES,
    PACKED_NUM_BUFFERS,
    allocate_send_buffer,
    hold_for_stream,
    pack_tensors,
    split_packed_groups,
)

_DEFAULT_PACK_TENSORS = pack_tensors
# Single-tensor wire groups at or above 64 MiB broadcast directly from their snapshot without a slab copy.
_ZERO_COPY_GROUP_BYTES = 64 * 1024 * 1024
_RECENT_STAGED_LIMIT = 16
LARGE_DEVICE_NUM_SLABS = 3
_LARGE_DEVICE_GROWTH_FLOOR_BYTES = 3 * PACKED_BUFFER_BYTES


def _on(stream: torch.cuda.Stream | None) -> AbstractContextManager:
    return torch.cuda.stream(stream) if stream is not None else nullcontext()


def _record_ready(stream: torch.cuda.Stream | None) -> torch.cuda.Event | None:
    if stream is None:
        return None
    ready = torch.cuda.Event()
    ready.record(stream)
    return ready


class StagedChunk:
    """The tensors one chunk puts on the wire, in order, read-only to every sender. A sender queues its reads after
    :attr:`ready`, holds :attr:`wire` for its stream and reports the event its last read retires on."""

    def __init__(
        self,
        sources: Sequence[torch.Tensor],
        wire: list[torch.Tensor],
        ready: torch.cuda.Event | None,
        *,
        zero_copy_bytes: int = 0,
        copied_bytes: int = 0,
        source_wire_indices: dict[int, list[int]] | None = None,
    ):
        self.wire = wire
        self.ready = ready
        self.zero_copy_bytes = zero_copy_bytes
        self.copied_bytes = copied_bytes
        # Weak, so a staged chunk neither pins its snapshots nor matches a later sync's tensor at a reused address.
        self._sources = [weakref.ref(tensor) for tensor in sources]
        self._source_wire_indices = source_wire_indices
        self._wire_readers: dict[int, list[torch.cuda.Event]] = {}
        self._readers: list[torch.cuda.Event] = []
        self._lock = threading.Lock()

    @property
    def readers(self) -> list[torch.cuda.Event]:
        """The events recorded after each sender's reads of :attr:`wire`."""
        with self._lock:
            return list(self._readers)

    def add_reader(self, event: torch.cuda.Event) -> None:
        with self._lock:
            self._readers.append(event)

    @property
    def tracks_wire_reads(self) -> bool:
        return bool(self._source_wire_indices)

    def add_packed_readers(self, done: Sequence[torch.cuda.Event], wire_events: Sequence[torch.cuda.Event]) -> None:
        """Register one sender's chunk and wire-buffer completion events together."""
        with self._lock:
            self._readers.extend(done)
            if self._source_wire_indices:
                for indices in self._source_wire_indices.values():
                    for index in indices:
                        events = self._wire_readers.setdefault(index, [])
                        events.extend((wire_events[index],) if wire_events else done)

    def stages(self, tensors: Sequence[torch.Tensor]) -> bool:
        """Whether these are the very tensors this was staged from."""
        return len(tensors) == len(self._sources) and all(
            ref() is tensor for ref, tensor in zip(self._sources, tensors, strict=True)
        )

    def readers_of(self, tensor: torch.Tensor) -> list[torch.cuda.Event] | None:
        """Completion events for readers of one source, or None if the source belongs to another chunk."""
        if not any(ref() is tensor for ref in self._sources):
            return None
        staged = [self.ready] if self.ready is not None else []
        with self._lock:
            if self._source_wire_indices is not None:
                indices = self._source_wire_indices.get(id(tensor))
                if indices is None:
                    return staged
                if self._wire_readers:
                    return [event for index in indices for event in self._wire_readers[index]]
            return list(self._readers or staged)


class ChunkStager(ABC):
    """Stages each chunk once and hands the same :class:`StagedChunk` to every caller of it, so concurrent senders
    share one buffer. A new chunk replaces the last, and :meth:`release` ends a sync."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._staged: StagedChunk | None = None
        self._snapshot_event: torch.cuda.Event | None = None
        self._recent_staged: deque[StagedChunk] = deque(maxlen=_RECENT_STAGED_LIMIT)
        self.completed_syncs = 0
        self.zero_copy_bytes = 0
        self.copied_bytes = 0

    @property
    @abstractmethod
    def staged_bytes(self) -> int:
        """Device bytes this stager holds for staging."""

    @abstractmethod
    def _stage(self, tensors: Sequence[torch.Tensor], readers: list[torch.cuda.Event]) -> StagedChunk:
        """Stage ``tensors`` on the current stream. ``readers`` are the events of the senders of the chunk this one
        replaces, which a reused buffer must wait on."""

    @abstractmethod
    def _drop_buffers(self) -> None:
        """Free what is held across chunks."""

    @abstractmethod
    def _retire_active_readers(self, readers: list[torch.cuda.Event]) -> None:
        """Record ``readers`` against any reusable buffer slot before clearing ``_staged``."""

    def recent_staged(self) -> tuple[StagedChunk, ...]:
        """Weak-source snapshots of recently staged chunks for retirement event queries."""
        with self._lock:
            return tuple(self._recent_staged)

    def reset_stats(self) -> None:
        with self._lock:
            self.zero_copy_bytes = 0
            self.copied_bytes = 0

    def stage(
        self,
        chunk: Sequence[tuple[str, torch.Tensor]],
        *,
        snapshot_event: torch.cuda.Event | None = None,
        dependency_event: torch.cuda.Event | None = None,
    ) -> StagedChunk:
        """The staging of ``chunk``, made by whichever caller comes first, ordered after ``snapshot_event``."""
        event = dependency_event if dependency_event is not None else snapshot_event
        tensors = [tensor for _, tensor in chunk]
        with self._lock:
            if self._staged is not None and self._staged.stages(tensors):
                return self._staged
            readers = [] if self._staged is None else self._staged.readers
            self._staged = None
            self._snapshot_event = event
            try:
                self._staged = self._stage(tensors, readers)
            finally:
                self._snapshot_event = None
            self._recent_staged.append(self._staged)
            self.zero_copy_bytes += self._staged.zero_copy_bytes
            self.copied_bytes += self._staged.copied_bytes
            return self._staged

    def end_sync(self, *, keep_buffers: bool = False) -> None:
        """Clear the completed sync's staged references while keeping reusable slabs when ``keep_buffers`` is true."""
        with self._lock:
            readers = [] if self._staged is None else self._staged.readers
            self._retire_active_readers(readers)
            self._staged = None
            self._recent_staged.clear()
            self.completed_syncs += 1
            if not keep_buffers:
                self._drop_buffers()

    def release(self) -> None:
        """Drop the last chunk and every buffer; the senders must have queued their reads (the allocator keeps a block
        another stream still reads)."""
        with self._lock:
            self._staged = None
            self._recent_staged.clear()
            self.completed_syncs += 1
            self._drop_buffers()


class PackedChunkStager(ChunkStager):
    """A chunk packed into a ring of reusable byte slabs on CUDA (three on >= 120 GiB GPUs, two otherwise), so
    chunk k+1 stages without waiting on chunk k's in-flight slab."""

    def __init__(self) -> None:
        super().__init__()
        self._slabs: list[torch.Tensor | None] = [None] * LARGE_DEVICE_NUM_SLABS
        self._slot_readers: list[list[torch.cuda.Event]] = [[] for _ in range(LARGE_DEVICE_NUM_SLABS)]
        self._active_slots: tuple[int, ...] = ()
        self._next_slot = 0
        self._stream: torch.cuda.Stream | None = None

    @property
    def staged_bytes(self) -> int:
        slabs = sum(slab.nbytes for slab in self._slabs if slab is not None)
        wire = 0 if self._staged is None else sum(buffer.nbytes for buffer in self._staged.wire)
        return max(slabs, wire)

    def _retire_active_readers(self, readers: list[torch.cuda.Event]) -> None:
        for slot in self._active_slots:
            self._slot_readers[slot].extend(readers)
        self._active_slots = ()

    def _stage(self, tensors: Sequence[torch.Tensor], readers: list[torch.cuda.Event]) -> StagedChunk:
        self._retire_active_readers(readers)
        if not tensors[0].is_cuda or pack_tensors is not _DEFAULT_PACK_TENSORS:
            stream = torch.cuda.current_stream(tensors[0].device) if tensors[0].is_cuda else None
            if stream is not None:
                if self._snapshot_event is not None:
                    stream.wait_event(self._snapshot_event)
                for tensor in tensors:
                    hold_for_stream(tensor, stream)
            return StagedChunk(tensors, pack_tensors(tensors), _record_ready(stream))

        device = tensors[0].device
        caller = torch.cuda.current_stream(device)
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
        self._stream.wait_stream(caller)
        if self._snapshot_event is not None:
            self._stream.wait_event(self._snapshot_event)
        groups = split_packed_groups(tensors, PACKED_BUFFER_BYTES)
        large_device = is_large_sync_device(device)

        # Pair each packed group with its source tensors so per-group >= 64 MiB tensors bypass the slab zero-copy.
        grouped_sources: list[tuple[list[torch.Tensor], list[torch.Tensor], bool]] = []
        cursor = 0
        zero_copy_bytes = 0
        slab_bytes = 0
        for group in groups:
            count = len(group)
            sources = list(tensors[cursor : cursor + count])
            cursor += count
            zero_copy = count == 1 and group[0].numel() >= _ZERO_COPY_GROUP_BYTES
            if zero_copy:
                zero_copy_bytes += group[0].numel()
            else:
                slab_bytes += sum(flat.numel() for flat in group)
            grouped_sources.append((group, sources, zero_copy))

        slab: torch.Tensor | None = None
        slot = 0
        if slab_bytes > 0:
            num_slabs = LARGE_DEVICE_NUM_SLABS if large_device else PACKED_NUM_BUFFERS
            slot = self._next_slot % num_slabs
            self._next_slot = (slot + 1) % num_slabs
            for reader in self._slot_readers[slot]:
                self._stream.wait_event(reader)
            self._slot_readers[slot].clear()
            slab = self._slabs[slot]
            if slab is None or slab.numel() < slab_bytes:
                min_slab = min(chunk_budget(device, WEIGHT_SYNC_CHUNK_BYTES), 2 * PACKED_BUFFER_BYTES)
                if large_device and slab_bytes > min_slab:
                    min_slab = max(min_slab, _LARGE_DEVICE_GROWTH_FLOOR_BYTES)
                size = max(slab_bytes, min_slab)
                slab = allocate_send_buffer(size, device, pool_stream=caller, send_stream=self._stream)
                self._slabs[slot] = slab

        wire: list[torch.Tensor] = []
        source_wire_indices: dict[int, list[int]] | None = {} if large_device else None
        offset = 0
        for group, sources, zero_copy in grouped_sources:
            if zero_copy:
                buf = group[0]
                hold_for_stream(sources[0], self._stream)
                hold_for_stream(buf, self._stream)
                if source_wire_indices is not None:
                    source_wire_indices.setdefault(id(sources[0]), []).append(len(wire))
                wire.append(buf)
                continue
            assert slab is not None
            group_bytes = sum(flat.numel() for flat in group)
            target = slab[offset : offset + group_bytes]
            with torch.cuda.stream(self._stream):
                torch.cat(group, dim=0, out=target)
            for source in sources:
                hold_for_stream(source, self._stream)
            wire.append(target)
            offset += group_bytes

        self._active_slots = (slot,) if slab_bytes > 0 else ()
        return StagedChunk(
            tensors,
            wire,
            _record_ready(self._stream),
            zero_copy_bytes=zero_copy_bytes,
            copied_bytes=slab_bytes,
            source_wire_indices=source_wire_indices,
        )

    def _drop_buffers(self) -> None:
        self._slabs = [None] * LARGE_DEVICE_NUM_SLABS
        for readers in self._slot_readers:
            readers.clear()
        self._active_slots = ()
        self._next_slot = 0


class ArenaChunkStager(ChunkStager):
    """A chunk copied into one arena that every chunk of a sync reuses, as a block freed mid-chunk carries a pending
    NCCL event the next upload would wait on inside the allocator. The copies run on a stream of their own that waits
    for the previous chunk's senders."""

    def __init__(self) -> None:
        super().__init__()
        self._arena: torch.Tensor | None = None
        self._stream: torch.cuda.Stream | None = None

    @property
    def staged_bytes(self) -> int:
        return 0 if self._arena is None else self._arena.nbytes

    def _stage(self, tensors: Sequence[torch.Tensor], readers: list[torch.cuda.Event]) -> StagedChunk:
        device = tensors[0].device
        offsets: list[int] = []
        total = 0
        for tensor in tensors:
            offsets.append(total)
            # 256-byte aligned, a multiple of every dtype's size, so a uint8 slice views as the tensor.
            total += (tensor.nbytes + 255) // 256 * 256
        caller = None
        if device.type == "cuda":
            caller = torch.cuda.current_stream(device)
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=device)
            # The arena's block may last have been used on the caller's stream (``allocate_send_buffer``), and a
            # reused arena is still being read by the previous chunk's senders.
            self._stream.wait_stream(caller)
            if self._snapshot_event is not None:
                self._stream.wait_event(self._snapshot_event)
            for reader in readers:
                self._stream.wait_event(reader)
        if self._arena is None or self._arena.numel() < total:
            size = max(total, WEIGHT_SYNC_CHUNK_BYTES)
            if caller is None:
                self._arena = torch.empty(size, dtype=torch.uint8, device=device)
            else:
                self._arena = allocate_send_buffer(size, device, pool_stream=caller, send_stream=self._stream)
        views = []
        with _on(self._stream if caller is not None else None):
            for tensor, offset in zip(tensors, offsets, strict=True):
                view = self._arena[offset : offset + tensor.nbytes].view(tensor.dtype).view(tensor.shape)
                view.copy_(tensor, non_blocking=True)
                if caller is not None:
                    hold_for_stream(tensor, self._stream)
                views.append(view)
        return StagedChunk(tensors, views, _record_ready(self._stream if caller is not None else None))

    def _retire_active_readers(self, readers: list[torch.cuda.Event]) -> None:
        del readers

    def _drop_buffers(self) -> None:
        self._arena = None
