"""Pack weights into 256 MiB buffers and broadcast each as one NCCL op, alternating CUDA streams (the wire format
is vendored from vLLM v0.18.0, Apache-2.0), and the send-buffer bookkeeping the staging shares: the caching allocator
reuses a block only for the stream that allocated it and knows another stream's reads only once recorded."""

from collections.abc import Sequence

import torch

from halo.weight_sync.chunking import is_large_sync_device
from halo.weight_sync.transport.pynccl import PyNcclCommunicator

PACKED_BUFFER_BYTES = 256 * 1024 * 1024
PACKED_NUM_BUFFERS = 2
LARGE_DEVICE_PACKED_NUM_BUFFERS = 4
# Well above NCCL's eager threshold, so completion proves the peer entered ncclBroadcast.
FIRST_GATE_MIN_BYTES = 32 * 1024 * 1024


def packed_num_buffers(device: torch.device | None) -> int:
    """Packed wire-buffer ring width on ``device``: 4 on >= 120 GiB CUDA devices, 2 otherwise."""
    return LARGE_DEVICE_PACKED_NUM_BUFFERS if is_large_sync_device(device) else PACKED_NUM_BUFFERS


def allocate_send_buffer(
    nbytes: int,
    device: torch.device | None,
    *,
    pool_stream: torch.cuda.Stream,
    send_stream: torch.cuda.Stream,
) -> torch.Tensor:
    """A ``uint8`` send buffer drawn from ``pool_stream``'s pool and held for ``send_stream``, which must already wait
    on ``pool_stream``. Drawn from the caller's stream, it returns to the pool the next client and the training step
    use instead of stranding one per reconnect."""
    with torch.cuda.stream(pool_stream):
        buffer = torch.empty(nbytes, dtype=torch.uint8, device=device)
    buffer.record_stream(send_stream)
    return buffer


def hold_for_stream(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
    """Keep a CUDA ``tensor`` from reuse until ``stream``'s queued reads retire, as the caller drops a chunk's
    snapshots on the engine's reply, possibly before the send stream read them."""
    if tensor.is_cuda:
        tensor.record_stream(stream)


def split_packed_groups(
    tensors: Sequence[torch.Tensor], buffer_size_bytes: int = PACKED_BUFFER_BYTES
) -> list[list[torch.Tensor]]:
    """Contiguous ``uint8`` 1D views of ``tensors`` grouped into wire buffers that close past ``buffer_size_bytes``."""
    groups: list[list[torch.Tensor]] = [[]]
    size = 0
    for tensor in tensors:
        flat = tensor.contiguous().view(torch.uint8).view(-1)
        groups[-1].append(flat)
        size += flat.numel()
        if size > buffer_size_bytes:
            groups.append([])
            size = 0
    return [group for group in groups if group]


def pack_tensors(tensors: Sequence[torch.Tensor], buffer_size_bytes: int = PACKED_BUFFER_BYTES) -> list[torch.Tensor]:
    """``tensors`` concatenated as bytes on the current stream, into buffers that each close once past
    ``buffer_size_bytes``. ``buffer_size_bytes`` and :data:`PACKED_NUM_BUFFERS` are wire parameters the consumer
    unpacks with."""
    return [torch.cat(group, dim=0) for group in split_packed_groups(tensors, buffer_size_bytes)]


def broadcast_packed(
    buffers: Sequence[torch.Tensor],
    group: PyNcclCommunicator,
    streams: Sequence[torch.cuda.Stream],
    *,
    ready: torch.cuda.Event | None,
    prev_done_events: Sequence[torch.cuda.Event] = (),
    first_op_events: list[torch.cuda.Event] | None = None,
    wire_events: list[torch.cuda.Event] | None = None,
) -> list[torch.cuda.Event]:
    """Enqueue each of ``buffers`` as one NCCL broadcast across ``streams`` without blocking the CPU thread, returning
    one completion CUDA event per active stream. Every stream waits on ``prev_done_events`` first so consecutive chunks
    preserve FIFO order on the shared communicator; ``first_op_events`` records after the first buffer exceeding
    :data:`FIRST_GATE_MIN_BYTES`. When supplied, ``wire_events`` records each buffer's completion."""
    num_streams = len(streams)
    if num_streams < 1:
        raise ValueError("streams must be non-empty")
    if not buffers:
        return []
    if prev_done_events:
        for stream in streams:
            for prev_ev in prev_done_events:
                stream.wait_event(prev_ev)
    waited_ready = [False] * num_streams
    active_count = min(len(buffers), num_streams)
    recorded_first_gate = False
    for index, buffer in enumerate(buffers):
        stream_idx = index % num_streams
        stream = streams[stream_idx]
        with torch.cuda.stream(stream):
            if ready is not None and not waited_ready[stream_idx]:
                stream.wait_event(ready)
                waited_ready[stream_idx] = True
            hold_for_stream(buffer, stream)
            group.broadcast(buffer)
            is_first_gate = (
                first_op_events is not None and not recorded_first_gate and buffer.nbytes > FIRST_GATE_MIN_BYTES
            )
            if wire_events is not None or is_first_gate:
                buffer_done = torch.cuda.Event()
                buffer_done.record(stream)
                if wire_events is not None:
                    wire_events.append(buffer_done)
                if is_first_gate and first_op_events is not None:
                    first_op_events.append(buffer_done)
                    recorded_first_gate = True
    done_events: list[torch.cuda.Event] = []
    for stream_idx in range(active_count):
        done = torch.cuda.Event()
        done.record(streams[stream_idx])
        done_events.append(done)
    return done_events
