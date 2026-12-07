#!/usr/bin/env python
"""Ownership elision, the device-sized chunk budget, stream-ordered snapshot events, and pipelined chunk declarations
in weight sync."""

from __future__ import annotations

import contextlib
import threading
from types import SimpleNamespace

import pytest
import torch

import halo.trainers.grpo.rollout.weight_push as weight_push_module
import halo.weight_sync.chunking as chunking_module
import halo.weight_sync.clients.base as base_module
import halo.weight_sync.transport.packed_broadcast as packed_broadcast_module
from halo.models.moe.expert_layout import interleave_gate_up
from halo.runtime.consensus import DeferredRankFailure
from halo.trainers.grpo.rollout.weight_push import (
    _HubForwarder,
    _partition_interleaved_dense,
    sync_weights_to_client,
)
from halo.weight_sync.clients.base import GroupMembershipLost, ServerFlags
from halo.weight_sync.clients.server_calls import wait_for_calls
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.group import WeightSyncGroup
from halo.weight_sync.pool import WeightSyncPool
from halo.weight_sync.staging import StagedChunk
from halo.weight_sync.transport.packed_broadcast import (
    FIRST_GATE_MIN_BYTES,
    LARGE_DEVICE_PACKED_NUM_BUFFERS,
    PACKED_BUFFER_BYTES,
    broadcast_packed,
    pack_tensors,
    packed_num_buffers,
    split_packed_groups,
)
from halo.weight_sync.update_stream import _all_large_ride_solo
from tests.common.weight_sync import offline_client


class _ToyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="toy")
        self.live = torch.nn.Parameter(torch.arange(8, dtype=torch.bfloat16).reshape(2, 4))
        self.register_buffer("buf", torch.ones(4, dtype=torch.bfloat16))


def test_chunk_budget_rises_on_large_gpus_only(monkeypatch):
    monkeypatch.setattr(chunking_module, "_BUDGET_PINNED", False)
    budget = chunking_module.WEIGHT_SYNC_CHUNK_BYTES
    cuda = torch.device("cuda", 0)
    assert chunking_module.chunk_budget(None, budget) == budget
    assert chunking_module.chunk_budget(torch.device("cpu"), 512) == 512

    monkeypatch.setattr(chunking_module, "_device_memory_bytes", lambda index: 80 << 30)
    assert chunking_module.chunk_budget(cuda, budget) == budget

    monkeypatch.setattr(chunking_module, "_device_memory_bytes", lambda index: 141 << 30)
    assert chunking_module.chunk_budget(cuda, budget) == chunking_module.LARGE_DEVICE_CHUNK_BYTES
    assert chunking_module.chunk_budget(cuda, 8 << 30) == 8 << 30

    monkeypatch.setattr(chunking_module, "_BUDGET_PINNED", True)
    assert chunking_module.chunk_budget(cuda, budget) == budget


def test_hub_forwarder_marks_only_fresh_whole_storage_tensors_owned():
    model = _ToyModel()
    recorded: dict[str, tuple[bool, torch.Tensor]] = {}

    class _Sender:
        def scope_co_load_groups(self, module_names):
            pass

        def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
            recorded[name] = (owned, weights)

        def finish_weight_update(self) -> None:
            pass

        def abort_weight_update(self) -> None:
            pass

    guard = DeferredRankFailure("test")
    forwarder = _HubForwarder(_Sender(), model, {}, None, guard)

    fresh = torch.full((2, 4), 3.0, dtype=torch.bfloat16)
    bank = torch.randn(4, 2, 4, dtype=torch.bfloat16)
    bank_slice = bank[0]
    assert bank_slice.is_contiguous() and bank_slice.untyped_storage().nbytes() > bank_slice.nbytes

    forwarder.send("fresh.weight", fresh)
    forwarder.send("live.weight", model.live.data)
    forwarder.send("buf", model.buf)
    forwarder.send("expert_0.weight", bank_slice)
    guard.reject()

    assert recorded["fresh.weight"][0] is True and recorded["fresh.weight"][1] is fresh
    assert recorded["live.weight"][0] is False
    assert recorded["buf"][0] is False
    assert recorded["expert_0.weight"][0] is False


def test_hub_forwarder_tolerates_two_arg_sender_wrappers():
    model = _ToyModel()
    seen: list[str] = []

    class _LegacyWrapper:
        def update_named_param(self, name: str, weights: torch.Tensor) -> None:
            seen.append(name)

    guard = DeferredRankFailure("test")
    forwarder = _HubForwarder(_LegacyWrapper(), model, {}, None, guard)
    forwarder.send("fresh.weight", torch.zeros(4, dtype=torch.bfloat16))
    guard.reject()
    assert seen == ["fresh.weight"]


def test_split_packed_groups_matches_pack_tensors_boundaries():
    tensors = [
        torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
        torch.arange(10, dtype=torch.bfloat16),
        torch.arange(21, dtype=torch.bfloat16),
        torch.arange(4, dtype=torch.bfloat16),
    ]
    budget = 40
    groups = split_packed_groups(tensors, buffer_size_bytes=budget)
    packed = pack_tensors(tensors, buffer_size_bytes=budget)
    assert len(groups) == len(packed) == 3
    for group, expected in zip(groups, packed, strict=True):
        assert torch.equal(torch.cat(group, dim=0), expected)


def test_subsequent_chunks_pass_snapshot_events_to_staging_without_host_sync(monkeypatch):
    monkeypatch.setattr(base_module, "WEIGHT_SYNC_CHUNK_BYTES", 16)
    client = offline_client(VLLMWeightSyncClient)
    host_syncs = 0
    staged_events: list[object] = []

    class _FakeCudaEvent:
        def record(self, stream=None) -> None:
            pass

        def synchronize(self) -> None:
            nonlocal host_syncs
            host_syncs += 1

    client._start_engine_update = lambda: None
    client._end_update_session = lambda: None
    client._lift_pause = lambda timeout, context: None
    client._broadcast_chunk = lambda chunk, final: staged_events.append(client._chunk_snapshot_event)

    for index in range(4):
        client.buffer_param(f"w{index}", torch.zeros(4, dtype=torch.bfloat16))
        client._snapshot_event = _FakeCudaEvent()
        if index < 3:
            client.flush_chunk()
    client.finish_weight_update()

    # Every chunk (0, middle, and final tail) hands its snapshot event to staging with zero host blocks.
    assert host_syncs == 0
    assert len(staged_events) == 4
    assert all(isinstance(ev, _FakeCudaEvent) for ev in staged_events)
    assert len({id(ev) for ev in staged_events}) == 4


def test_pipelined_declare_leaves_gather_producer_free_until_two_chunks_are_in_flight():
    client = offline_client(VLLMWeightSyncClient)
    events: list[str] = []
    seen_prev_done: list[tuple[object, ...]] = []
    completed: set[str] = set()

    class _FakeDoneEvent:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def query(self) -> bool:
            assert self.tag.startswith("first:") or self.tag in completed, f"producer waited for {self.tag}"
            return True

    client.prepare_chunk_send = lambda chunk: None
    client._uses_pipelined_declare = lambda chunk, final: not (final and client._chunks_sent == 0)

    def fake_stage(chunk, *, snapshot_event=None, dependency_event=None):
        events.append(f"stage:{chunk[0][0]}")
        return SimpleNamespace(wire=[chunk[0][1]], ready=None)

    def fake_declare(chunk, final: bool):
        name = chunk[0][0]
        events.append(f"declare:{name}:final={final}")

        def wait(timeout: float) -> None:
            assert name in completed, f"producer waited for the {name} response"
            events.append(f"settled:{name}")

        return SimpleNamespace(error=None, wait=wait)

    def fake_send_staged(staged):
        idx = len(seen_prev_done)
        name = f"c{idx}"
        seen_prev_done.append(tuple(client._consume_prev_chunk_done_events()))
        events.append(f"send:{name}")
        client._pending_broadcast_events = [_FakeDoneEvent(name)]
        client._pending_first_op = _FakeDoneEvent(f"first:{name}")
        if idx == 2:
            completed.update(("c1", "c2"))

    client._stager.stage = fake_stage
    client.declare_chunk = fake_declare
    client.send_staged = fake_send_staged
    client._start_engine_update = lambda: None
    client._end_update_session = lambda: events.append("finish_session")
    client._lift_pause = lambda timeout, context: None

    client._open_update()
    # Chunk 0 pipelines immediately without waiting for c0's HTTP 200.
    client._transmit_chunk([("c0", torch.zeros(2))])
    assert client._pending_declare is not None
    assert "settled:c0" not in events

    client._transmit_chunk([("c1", torch.zeros(2))])
    assert events.index("stage:c1") < events.index("declare:c1:final=False") < events.index("send:c1")
    assert "settled:c0" not in events
    assert "settled:c1" not in events

    # The producer can gather chunk 2 while c0 is still streaming, then retire c0 before declaring c2.
    completed.add("c0")
    client._close_update([("c2", torch.zeros(2))])

    assert events.index("stage:c2") < events.index("settled:c0") < events.index("declare:c2:final=True")
    assert events.index("stage:c2") < events.index("declare:c2:final=True") < events.index("send:c2")
    assert events.index("send:c2") < events.index("settled:c1")
    assert events.index("settled:c2") < events.index("finish_session")
    assert len(seen_prev_done[0]) == 0
    assert [e.tag for e in seen_prev_done[1]] == ["c0"]
    assert [e.tag for e in seen_prev_done[2]] == ["c1"]
    assert client._pending_declare is None
    assert client._retiring_chunk is None


def test_ep_source_readers_retire_at_each_wire_buffer_across_senders():
    copied = torch.zeros(2)
    direct = torch.ones(2)
    ready, first_read, second_read, reread, first_done, second_done = (object() for _ in range(6))
    staged = StagedChunk([copied, direct, direct], [direct] * 3, ready, source_wire_indices={id(direct): [0, 2]})
    staged.add_packed_readers([first_done], [first_read, ready, reread])
    staged.add_packed_readers([second_done], [second_read, ready, second_read])

    assert staged.readers_of(copied) == [ready]
    assert staged.readers_of(direct) == [first_read, second_read, reread, second_read]
    assert staged.readers_of(torch.ones(2)) is None
    assert staged.readers == [first_done, second_done]


def test_group_abort_releases_leader_staging():
    leader = offline_client(VLLMWeightSyncClient)
    leader._stager.stage([("w", torch.ones(4, dtype=torch.bfloat16))])
    assert leader._stager.staged_bytes > 0

    group = WeightSyncGroup([leader], nodes=["n0"], group_port=0, group_host=None)
    group.abort_weight_update()
    assert leader._stager.staged_bytes == 0


def test_interleave_gate_up_out_matches_functional():
    gate = torch.arange(2 * 3 * 4, dtype=torch.bfloat16).reshape(2, 3, 4)
    up = gate + 100
    expected = torch.empty((2, 3, 8), dtype=torch.bfloat16)
    expected[..., 0::2] = gate
    expected[..., 1::2] = up
    out = torch.empty_like(expected)
    assert torch.equal(interleave_gate_up(gate, up), expected)
    assert interleave_gate_up(gate, up, out=out) is out
    assert torch.equal(out, expected)

    bias_g = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    bias_u = bias_g + 50
    out_bias = torch.empty((2, 8), dtype=torch.bfloat16)
    assert torch.equal(interleave_gate_up(bias_g, bias_u, out=out_bias), interleave_gate_up(bias_g, bias_u))


def test_chunk_budget_gates_on_large_device_and_chunk_index(monkeypatch):
    assert PACKED_BUFFER_BYTES == 256 * 1024 * 1024
    monkeypatch.setattr(chunking_module, "_BUDGET_PINNED", False)
    cuda_dev = torch.device("cuda", 0)

    monkeypatch.setattr(chunking_module, "_device_memory_bytes", lambda _idx: 80 * 1024**3)
    assert packed_num_buffers(cuda_dev) == 2
    assert chunking_module.chunk_budget(cuda_dev, chunks_flushed=0) == chunking_module.DEFAULT_CHUNK_BYTES
    assert chunking_module.chunk_budget(cuda_dev, chunks_flushed=1) == chunking_module.DEFAULT_CHUNK_BYTES

    monkeypatch.setattr(chunking_module, "_device_memory_bytes", lambda _idx: 141 * 1024**3)
    assert packed_num_buffers(cuda_dev) == 4
    assert chunking_module.LARGE_DEVICE_FIRST_CHUNK_BYTES == 12 << 30
    assert chunking_module.LARGE_DEVICE_STEADY_CHUNK_BYTES == 10 << 30
    assert chunking_module.chunk_budget(cuda_dev, chunks_flushed=0) == chunking_module.LARGE_DEVICE_FIRST_CHUNK_BYTES
    assert chunking_module.chunk_budget(cuda_dev, chunks_flushed=1) == chunking_module.LARGE_DEVICE_STEADY_CHUNK_BYTES
    assert chunking_module.chunk_budget(cuda_dev, chunks_flushed=None) == chunking_module.LARGE_DEVICE_CHUNK_BYTES

    monkeypatch.setattr(chunking_module, "_BUDGET_PINNED", True)
    assert chunking_module.chunk_budget(cuda_dev, 512 << 20, chunks_flushed=1) == 512 << 20


def test_partition_chunk_for_wire_large_first_preserves_co_load_and_sglang():
    class _FakeTensor:
        def __init__(self, nbytes: int, contiguous: bool = True) -> None:
            self.nbytes = nbytes
            self._contiguous = contiguous

        def is_contiguous(self) -> bool:
            return self._contiguous

    small_a = ("a", _FakeTensor(64 << 20))
    large_1 = ("gate_up", _FakeTensor(PACKED_BUFFER_BYTES + 4))
    small_b = ("b", _FakeTensor(1 << 20))
    noncontig_large = ("nc", _FakeTensor(PACKED_BUFFER_BYTES + 4, contiguous=False))
    chunk = [small_a, large_1, small_b, noncontig_large]

    vllm = offline_client(VLLMWeightSyncClient)
    assert [n for n, _ in vllm._partition_chunk_for_wire(chunk)] == ["gate_up", "a", "b", "nc"]

    vllm._co_load_groups = {"group0": ["a", "gate_up"]}
    assert [n for n, _ in vllm._partition_chunk_for_wire(chunk)] == ["a", "gate_up", "b", "nc"]

    sglang = offline_client(SGLangWeightSyncClient)
    assert [n for n, _ in sglang._partition_chunk_for_wire(chunk)] == ["a", "gate_up", "b", "nc"]


def test_no_retry_session_and_begin_open_update_abort():
    client = offline_client(VLLMWeightSyncClient)
    adapter = client._no_retry_session.get_adapter("http://127.0.0.1")
    assert adapter.max_retries.total == 0
    assert adapter.max_retries.read == 0

    closed = []
    client._session.close = lambda: closed.append("retry")
    client._no_retry_session.close = lambda: closed.append("no_retry")
    client.close_http_session()
    assert closed == ["retry", "no_retry"]

    overlap_client = offline_client(VLLMWeightSyncClient)
    entered = threading.Event()
    release = threading.Event()

    def _failing_open():
        entered.set()
        release.wait(timeout=2)
        raise RuntimeError("open failed")

    overlap_client._start_engine_update = _failing_open
    overlap_client.begin_open_update()
    assert entered.wait(timeout=2)
    release.set()
    overlap_client.abort_weight_update()
    assert overlap_client._pending_open is None
    assert not overlap_client._update_open


def test_wait_for_calls_and_pool_accept_minimal_call_and_client_fakes():
    class _InlineFakeCall:
        def __init__(self, error: Exception | None = None) -> None:
            self.name = "inline"
            self.error = error

        def is_alive(self) -> bool:
            return False

    wait_for_calls([_InlineFakeCall()], timeout=1.0)
    with pytest.raises(RuntimeError, match="boom"):
        wait_for_calls([_InlineFakeCall(RuntimeError("boom"))], timeout=1.0)

    class _MinimalClient:
        def finish_weight_update(self) -> None:
            pass

    pool = object.__new__(WeightSyncPool)
    pool._initialized = True
    pool._clients = [_MinimalClient()]
    pool._topology = "per_server"
    pool._stager = SimpleNamespace(release=lambda: None)
    pool._buffered_bytes = 0
    pool._chunks_flushed = 0
    pool.last_chunks_sent = 0
    pool.server_configs = [{"url": "http://localhost:8000"}]
    pool.begin_open_update()
    pool.finish_weight_update()
    assert pool.last_chunks_sent == 0
    assert pool.open_overlap_ms == 0.0


def test_gpt_oss_20b_exact_411_tensors_four_chunk_zero_copy_schedule():
    class _SizedTensor:
        def __init__(self, nbytes: int, contiguous: bool = True) -> None:
            self.nbytes = nbytes
            self._contiguous = contiguous

        def is_contiguous(self) -> bool:
            return self._contiguous

    dense_items: list[tuple[str, _SizedTensor, bool]] = [
        ("model.embed_tokens.weight", _SizedTensor(201088 * 2880 * 2), True),
    ]
    for layer in range(24):
        prefix = f"model.layers.{layer}"
        dense_items.extend(
            [
                (f"{prefix}.input_layernorm.weight", _SizedTensor(2880 * 2), True),
                (f"{prefix}.self_attn.q_proj.weight", _SizedTensor(4096 * 2880 * 2), True),
                (f"{prefix}.self_attn.q_proj.bias", _SizedTensor(4096 * 2), True),
                (f"{prefix}.self_attn.k_proj.weight", _SizedTensor(512 * 2880 * 2), True),
                (f"{prefix}.self_attn.k_proj.bias", _SizedTensor(512 * 2), True),
                (f"{prefix}.self_attn.v_proj.weight", _SizedTensor(512 * 2880 * 2), True),
                (f"{prefix}.self_attn.v_proj.bias", _SizedTensor(512 * 2), True),
                (f"{prefix}.self_attn.o_proj.weight", _SizedTensor(2880 * 4096 * 2), True),
                (f"{prefix}.self_attn.o_proj.bias", _SizedTensor(2880 * 2), True),
                (f"{prefix}.self_attn.sinks", _SizedTensor(64 * 2), True),
                (f"{prefix}.post_attention_layernorm.weight", _SizedTensor(2880 * 2), True),
                (f"{prefix}.mlp.router.weight", _SizedTensor(32 * 2880 * 2), True),
                (f"{prefix}.mlp.router.bias", _SizedTensor(32 * 2), True),
            ]
        )
    dense_items.append(("model.norm.weight", _SizedTensor(2880 * 2), True))
    dense_items.append(("lm_head.weight", _SizedTensor(201088 * 2880 * 2), True))

    ep_layers = [
        [
            (f"model.layers.{layer}.mlp.experts.gate_up_proj", _SizedTensor(32 * 2880 * 5760 * 2)),
            (f"model.layers.{layer}.mlp.experts.gate_up_proj_bias", _SizedTensor(32 * 5760 * 2)),
            (f"model.layers.{layer}.mlp.experts.down_proj", _SizedTensor(32 * 2880 * 2880 * 2)),
            (f"model.layers.{layer}.mlp.experts.down_proj_bias", _SizedTensor(32 * 2880 * 2)),
        ]
        for layer in range(24)
    ]

    expected_names = {name for name, _, _ in dense_items} | {name for layer in ep_layers for name, _ in layer}
    assert len(expected_names) == 411

    chunk0_large, deferred_large, dense_slabs, trailing_small = _partition_interleaved_dense(dense_items)
    assert [name for name, _, _ in chunk0_large] == ["model.embed_tokens.weight"]
    assert [name for name, _, _ in deferred_large] == ["lm_head.weight"]
    assert len(dense_slabs) == 4
    assert all(sum(t.nbytes for _, t, _ in slab) > PACKED_BUFFER_BYTES for slab in dense_slabs)

    raw_chunks: list[list[tuple[str, _SizedTensor]]] = []
    buf: list[tuple[str, _SizedTensor]] = []
    buf_bytes = 0

    def current_budget() -> int:
        return (
            chunking_module.LARGE_DEVICE_FIRST_CHUNK_BYTES
            if len(raw_chunks) == 0
            else chunking_module.LARGE_DEVICE_STEADY_CHUNK_BYTES
        )

    def flush_buf() -> None:
        nonlocal buf, buf_bytes
        if buf:
            raw_chunks.append(buf)
            buf = []
            buf_bytes = 0

    def push_item(name: str, tensor: _SizedTensor) -> None:
        nonlocal buf_bytes
        budget = current_budget()
        if buf_bytes > 0 and buf_bytes + tensor.nbytes > budget:
            flush_buf()
        buf.append((name, tensor))
        buf_bytes += tensor.nbytes

    for name, tensor, _ in chunk0_large:
        push_item(name, tensor)
    for name, tensor, _ in dense_slabs[0]:
        push_item(name, tensor)
    next_large = 0
    next_slab = 1

    def emit_next_chunk_dense() -> None:
        nonlocal next_large, next_slab
        while next_large < len(deferred_large) and next_large < len(raw_chunks):
            name, tensor, _ = deferred_large[next_large]
            push_item(name, tensor)
            next_large += 1
        while next_slab < len(dense_slabs) and next_slab <= len(raw_chunks):
            for name, tensor, _ in dense_slabs[next_slab]:
                push_item(name, tensor)
            next_slab += 1

    for layer in ep_layers:
        layer_bytes = sum(tensor.nbytes for _, tensor in layer)
        budget = current_budget()
        if buf_bytes > 0 and layer_bytes <= budget and buf_bytes + layer_bytes > budget:
            flush_buf()
            emit_next_chunk_dense()
        for name, tensor in layer:
            push_item(name, tensor)
        emit_next_chunk_dense()
    while next_slab < len(dense_slabs):
        for name, tensor, _ in dense_slabs[next_slab]:
            push_item(name, tensor)
        next_slab += 1
    while next_large < len(deferred_large):
        name, tensor, _ = deferred_large[next_large]
        push_item(name, tensor)
        next_large += 1
    for name, tensor, _ in trailing_small:
        push_item(name, tensor)
    flush_buf()

    chunk_gib = [sum(tensor.nbytes for _, tensor in chunk) / (1 << 30) for chunk in raw_chunks]
    assert chunk_gib == pytest.approx([11.735, 8.748, 9.153, 9.321], abs=0.001)
    assert "model.embed_tokens.weight" in {name for name, _ in raw_chunks[0]}
    assert "lm_head.weight" in {name for name, _ in raw_chunks[1]}
    vllm = offline_client(VLLMWeightSyncClient)
    emitted_names: list[str] = []
    solo_large_count = 0
    max_rolling_bytes = 0
    stream_free: list[list[int]] = [[] for _ in range(LARGE_DEVICE_PACKED_NUM_BUFFERS)]
    stream_reserved = [0] * LARGE_DEVICE_PACKED_NUM_BUFFERS

    for chunk in raw_chunks:
        partitioned = vllm._partition_chunk_for_wire(chunk)
        assert _all_large_ride_solo(partitioned)
        emitted_names.extend(name for name, _ in partitioned)

        # Simulate split_packed_groups byte boundaries across the partitioned chunk.
        wire_groups: list[list[tuple[str, _SizedTensor]]] = [[]]
        size = 0
        for item in partitioned:
            wire_groups[-1].append(item)
            size += item[1].nbytes
            if size > PACKED_BUFFER_BYTES:
                wire_groups.append([])
                size = 0
        wire_groups = [g for g in wire_groups if g]

        # Wire group 0 of every chunk is the closed >256 MiB prefix of small dense tensors.
        assert len(wire_groups[0]) > 1
        assert sum(t.nbytes for _, t in wire_groups[0]) > PACKED_BUFFER_BYTES
        rolling = [0] * LARGE_DEVICE_PACKED_NUM_BUFFERS
        in_use: list[int | None] = [None] * LARGE_DEVICE_PACKED_NUM_BUFFERS
        for group_idx, group in enumerate(wire_groups):
            group_bytes = sum(t.nbytes for _, t in group)
            slot = group_idx % LARGE_DEVICE_PACKED_NUM_BUFFERS
            rolling[slot] = group_bytes
            max_rolling_bytes = max(max_rolling_bytes, sum(rolling))
            prev_seg = in_use[slot]
            if prev_seg is not None:
                stream_free[slot].append(prev_seg)
            req = ((group_bytes + (2 << 20) - 1) // (2 << 20)) * (2 << 20)
            reusable = [seg for seg in stream_free[slot] if seg >= req]
            if reusable:
                chosen = min(reusable)
                stream_free[slot].remove(chosen)
                in_use[slot] = chosen
            else:
                stream_reserved[slot] += req
                in_use[slot] = req
            large_in_group = [item for item in group if item[1].nbytes > PACKED_BUFFER_BYTES]
            if large_in_group:
                assert len(group) == 1, f"large tensor {large_in_group[0][0]} shared a wire group of len {len(group)}"
                solo_large_count += 1
        for slot, seg in enumerate(in_use):
            if seg is not None:
                stream_free[slot].append(seg)

        # Non-empty _co_load_groups must preserve input chunk order unchanged.
        vllm_coload = offline_client(VLLMWeightSyncClient)
        vllm_coload._co_load_groups = (("q_proj.weight", "k_proj.weight"),)
        assert vllm_coload._partition_chunk_for_wire(chunk) == chunk

    assert max_rolling_bytes / (1 << 20) == pytest.approx(3129.6, abs=1.0)
    assert sum(stream_reserved) / (1 << 20) == pytest.approx(3414.0, abs=2.0)
    assert solo_large_count == 50
    assert len(emitted_names) == 411
    assert set(emitted_names) == expected_names


def test_broadcast_packed_records_wire_events_before_stream_retirement(monkeypatch):
    events_log: list[str] = []

    class _FakeEvent:
        _seq = 0

        def __init__(self, label: str | None = None) -> None:
            _FakeEvent._seq += 1
            self.label = label or f"ev{_FakeEvent._seq}"

        def record(self, stream=None) -> None:
            events_log.append(f"record:{self.label}:s{stream.idx}")

    class _FakeStream:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def wait_event(self, ev: _FakeEvent) -> None:
            events_log.append(f"wait:s{self.idx}:{ev.label}")

    @contextlib.contextmanager
    def _fake_stream_ctx(stream):
        yield

    monkeypatch.setattr(packed_broadcast_module.torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(packed_broadcast_module.torch.cuda, "stream", _fake_stream_ctx)

    class _FakeGroup:
        def broadcast(self, buf) -> None:
            events_log.append(f"bcast:{buf.nbytes}")

    class _FakeBuf:
        is_cuda = False

        def __init__(self, nbytes: int) -> None:
            self.nbytes = nbytes

    streams = [_FakeStream(i) for i in range(LARGE_DEVICE_PACKED_NUM_BUFFERS)]
    prev_done = [_FakeEvent("prev0"), _FakeEvent("prev1")]
    ready = _FakeEvent("ready")
    first_ops: list[_FakeEvent] = []
    wire_events: list[_FakeEvent] = []

    # Buffer 0 is <= 32 MiB (no gate), Buffer 1 is > 32 MiB (records first gate on stream 1).
    buffers = [_FakeBuf(FIRST_GATE_MIN_BYTES), _FakeBuf(FIRST_GATE_MIN_BYTES + 4), _FakeBuf(1024)]
    done = broadcast_packed(
        buffers,
        _FakeGroup(),
        streams,
        ready=ready,
        prev_done_events=prev_done,
        first_op_events=first_ops,
        wire_events=wire_events,
    )

    assert len(done) == 3
    assert first_ops == [wire_events[1]]
    # The previous chunk's events fence every new stream before its broadcasts are queued.
    first_bcast_idx = events_log.index(f"bcast:{FIRST_GATE_MIN_BYTES}")
    for s_idx in range(LARGE_DEVICE_PACKED_NUM_BUFFERS):
        for prev in prev_done:
            wait_entry = f"wait:s{s_idx}:{prev.label}"
            assert wait_entry in events_log and events_log.index(wait_entry) < first_bcast_idx
    for slot, (buf, event) in enumerate(zip(buffers, wire_events, strict=True)):
        broadcast = events_log.index(f"bcast:{buf.nbytes}")
        assert events_log[broadcast + 1] == f"record:{event.label}:s{slot}"

    # Tiny chunk with all buffers <= 32 MiB records no first_op_events.
    tiny_first_ops: list[_FakeEvent] = []
    broadcast_packed([_FakeBuf(4096)], _FakeGroup(), streams, ready=None, first_op_events=tiny_first_ops)
    assert tiny_first_ops == []


def test_early_begin_open_update_aborts_on_reshard_error_and_parallel_identity_pause_unwinds(monkeypatch):
    # 1. Early begin_open_update at entry of sync_weights_to_client unwinds via abort_weight_update on trainer raise.
    order: list[str] = []

    class _Sender:
        def begin_open_update(self) -> None:
            order.append("begin_open_update")

        def scope_co_load_groups(self, module_names) -> None:
            order.append("scope_co_load_groups")

        def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
            order.append(f"update:{name}")

        def finish_weight_update(self) -> None:
            order.append("finish")

        def abort_weight_update(self) -> None:
            order.append("abort")

    def _boom_reshard(_model) -> None:
        order.append("reshard")
        raise RuntimeError("reshard exploded")

    monkeypatch.setattr(weight_push_module, "reshard_fsdp2_modules", _boom_reshard)
    with pytest.raises(RuntimeError, match="reshard exploded"):
        sync_weights_to_client(_ToyModel(), _Sender(), is_main=True, is_tp_main=True)
    assert order == ["begin_open_update", "reshard", "abort"]

    # 2. Parallel verify_engine_identity + _quiesce unwinds pause and preserves can_replay_sync on GroupMembershipLost.
    client = offline_client(VLLMWeightSyncClient)
    client._transport = SimpleNamespace(aborted=False)
    client._group_instance = "launch-old"
    both_entered = threading.Barrier(2, timeout=2.0)
    calls: list[str] = []

    def fake_read_server_flags():
        both_entered.wait()
        calls.append("server_info")
        return ServerFlags(toolkit_image=True, instance_id="launch-new")

    def fake_request(method, path, **kwargs):
        if path == VLLMWeightSyncClient.PAUSE_ENDPOINT:
            both_entered.wait()
        calls.append(path)
        return SimpleNamespace(status_code=200, json=lambda: {})

    client.read_server_flags = fake_read_server_flags
    client.request = fake_request

    with pytest.raises(GroupMembershipLost, match="restarted"):
        client._open_update()

    assert VLLMWeightSyncClient.SESSION_OPEN_ENDPOINT not in calls
    assert VLLMWeightSyncClient.PAUSE_ENDPOINT in calls
    assert calls[-1] == VLLMWeightSyncClient.RESUME_ENDPOINT
    assert not client._paused
    assert client.can_replay_sync


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
