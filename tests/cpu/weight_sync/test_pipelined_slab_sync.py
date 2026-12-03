#!/usr/bin/env python
"""Ownership elision, the device-sized chunk budget, stream-ordered snapshot events, and pipelined chunk declarations
in weight sync."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

import halo.weight_sync.chunking as chunking_module
import halo.weight_sync.clients.base as base_module
from halo.runtime.consensus import DeferredRankFailure
from halo.trainers.grpo.rollout.weight_push import _HubForwarder
from halo.weight_sync.clients.server_calls import AsyncCall
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.group import WeightSyncGroup
from halo.weight_sync.transport.packed_broadcast import pack_tensors, split_packed_groups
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

    # Chunk 0 + final _close_update synchronize on the host; middle chunks hand the event to the stager instead.
    assert host_syncs == 2
    assert staged_events[0] is None
    assert isinstance(staged_events[1], _FakeCudaEvent)
    assert isinstance(staged_events[2], _FakeCudaEvent)
    assert staged_events[1] is not staged_events[2]


def test_pipelined_declare_overlaps_middle_chunks_and_settles_before_next_declare():
    client = offline_client(VLLMWeightSyncClient)
    events: list[str] = []
    chunk1_gate = threading.Event()

    client.prepare_chunk_send = lambda chunk: None
    client._uses_pipelined_declare = lambda chunk, final: not final and client._chunks_sent > 0

    def fake_stage(chunk, *, snapshot_event=None):
        events.append(f"stage:{chunk[0][0]}")
        return SimpleNamespace(wire=[chunk[0][1]], ready=None)

    def fake_declare(chunk, final: bool) -> AsyncCall:
        name = chunk[0][0]
        events.append(f"declare:{name}")
        if name == "c1":
            return AsyncCall(lambda: (chunk1_gate.wait(timeout=2.0), events.append("settled:c1")))
        return AsyncCall(lambda: events.append(f"settled:{name}"))

    client._stager.stage = fake_stage
    client.declare_chunk = fake_declare
    client.send_staged = lambda staged: events.append("send")
    client._start_engine_update = lambda: None
    client._end_update_session = lambda: events.append("finish_session")
    client._lift_pause = lambda timeout, context: None

    client._open_update()
    # Chunk 0 settles synchronously so replayability holds.
    client._transmit_chunk([("c0", torch.zeros(2))])
    assert "settled:c0" in events and client._pending_declare is None

    # Chunk 1 returns immediately while its declaration RPC is still blocked on chunk1_gate.
    client._transmit_chunk([("c1", torch.zeros(2))])
    assert client._pending_declare is not None
    assert "settled:c1" not in events

    # Chunk 2 stages first while c1 is still in flight, then settles c1 before declaring c2.
    releaser = threading.Timer(0.02, chunk1_gate.set)
    releaser.start()
    client._close_update([("c2", torch.zeros(2))])
    releaser.join()

    assert events.index("stage:c2") < events.index("settled:c1") < events.index("declare:c2")
    assert events.index("settled:c2") < events.index("finish_session")
    assert client._pending_declare is None


def test_group_abort_releases_leader_staging():
    leader = offline_client(VLLMWeightSyncClient)
    leader._stager.stage([("w", torch.ones(4, dtype=torch.bfloat16))])
    assert leader._stager.staged_bytes > 0

    group = WeightSyncGroup([leader], nodes=["n0"], group_port=0, group_host=None)
    group.abort_weight_update()
    assert leader._stager.staged_bytes == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
