"""The collective half of an EP export: expert tensors gathered across the expert-TP and dispatch-EP groups, to every
rank or to one destination. Each rank calls every gather; ``retain=False`` joins every collective without assembling
the result."""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Callable, Mapping
from typing import ClassVar

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.config import EPConfig
from halo.models.introspection.param_roles import persistent_buffers
from halo.models.moe.expert_layout import (
    ExpertLayout,
    ExpertLayoutKind,
    interleave_gate_up,
    to_hub_expert_tensors,
)
from halo.models.moe.expert_lora_spec import expert_lora_delta
from halo.models.moe.family_specs import MoEFamilySpec
from halo.runtime.collectives import (
    all_gather_cat,
    gather_cat_to_rank,
    group_holds_rank,
    p2p_gather_cat_dict_to_rank,
)
from halo.runtime.dtensor import full_cpu_tensor, materialize_dtensor
from halo.runtime.ranks import get_global_rank, has_process_group

_P2P_MAX_EP_SIZE = 8


def _can_use_p2p_gather(group: object, ep_size: int, expert_tp_size: int, dst: int | None) -> bool:
    return (
        dst is not None
        and 1 < ep_size <= _P2P_MAX_EP_SIZE
        and expert_tp_size == 1
        and has_process_group()
        and dist.get_backend(group) == dist.Backend.NCCL
        and group_holds_rank(group, dst)
    )


def _shape_marker_like(tensor: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Zero-footprint tensor carrying ``shape``, ``dtype`` and ``device`` for a non-retaining drain."""
    return tensor.new_empty(1).expand(shape)


def _reusable_send_buffer(
    send_scratch: dict[str, torch.Tensor] | None,
    key: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor | None:
    if send_scratch is None:
        return None
    buf = send_scratch.get(key)
    if buf is None or tuple(buf.shape) != shape or buf.dtype != dtype or buf.device != device:
        buf = torch.empty(shape, dtype=dtype, device=device)
        send_scratch[key] = buf
    return buf


def _pre_interleave_glu(
    local: dict[str, torch.Tensor],
    *,
    ep_size: int,
    group: object,
    dst: int | None,
    retain: bool,
    p2p: bool,
    alloc_dst: Callable[[str, tuple[int, ...], torch.dtype, torch.device], torch.Tensor] | None,
    send_scratch: dict[str, torch.Tensor] | None,
) -> dict[str, torch.Tensor]:
    """Interleave ``(gate, up)`` (and optional biases) locally on each EP rank before cross-rank gather."""
    gate = next((name for name in ("gate_proj_gmm", "gate_proj") if name in local), None)
    if gate is None:
        return {}
    up = gate.replace("gate", "up", 1)
    if up not in local:
        return {}

    pairs: list[tuple[str, str, str]] = [(gate, up, "gate_up_proj")]
    gate_bias, up_bias = f"{gate}_bias", f"{up}_bias"
    if gate_bias in local and up_bias in local:
        pairs.append((gate_bias, up_bias, "gate_up_proj_bias"))

    pre_allocated: dict[str, torch.Tensor] = {}
    is_dst = dst is not None and get_global_rank() == dst
    dst_group_rank = dist.get_group_rank(group, dst) if (p2p and is_dst) else 0

    for g_key, u_key, target_key in pairs:
        g_tensor, u_tensor = local.pop(g_key), local.pop(u_key)
        target_shape = (*g_tensor.shape[:-1], 2 * g_tensor.shape[-1])
        if p2p and is_dst:
            if not retain:
                local[target_key] = _shape_marker_like(g_tensor, target_shape)
                continue
            full_shape = (target_shape[0] * ep_size, *target_shape[1:])
            dst_buf = (
                alloc_dst(target_key, full_shape, g_tensor.dtype, g_tensor.device)
                if alloc_dst is not None
                else torch.empty(full_shape, dtype=g_tensor.dtype, device=g_tensor.device)
            )
            local_e = target_shape[0]
            local_slice = dst_buf[dst_group_rank * local_e : (dst_group_rank + 1) * local_e]
            interleave_gate_up(g_tensor, u_tensor, out=local_slice)
            pre_allocated[target_key] = dst_buf
            local[target_key] = local_slice
        elif p2p and not is_dst:
            buf = _reusable_send_buffer(send_scratch, target_key, target_shape, g_tensor.dtype, g_tensor.device)
            local[target_key] = interleave_gate_up(g_tensor, u_tensor, out=buf)
        elif ep_size == 1 and dst is not None and retain and alloc_dst is not None:
            dst_buf = alloc_dst(target_key, target_shape, g_tensor.dtype, g_tensor.device)
            local[target_key] = interleave_gate_up(g_tensor, u_tensor, out=dst_buf)
        else:
            local[target_key] = interleave_gate_up(g_tensor, u_tensor)
    return pre_allocated


class ExpertGather:
    """An expert export whose collectives are issued; :meth:`finish` hands it over in the hub layout on the caller's
    stream, ordered after this gather alone."""

    def __init__(
        self,
        layout: ExpertLayout,
        gathered: dict[str, torch.Tensor],
        *,
        device: torch.device | str,
        ready: torch.cuda.Event | None,
    ):
        self._layout = layout
        self._gathered = gathered
        self._device = device
        self._ready = ready

    @property
    def ready_event(self) -> torch.cuda.Event | None:
        """Completion CUDA event recorded on the gather stream, ``None`` when synchronous."""
        return self._ready

    def finish(self) -> dict:
        """The hub-layout tensors on ``device``; ``{}`` where nothing was retained."""
        gathered, self._gathered = self._gathered, {}
        if self._ready is not None:
            stream = torch.cuda.current_stream()
            stream.wait_event(self._ready)
            for tensor in gathered.values():
                tensor.record_stream(stream)
        return to_hub_expert_tensors(self._layout, gathered, device=self._device) if gathered else {}


class EPGatherMixin:
    """Expert export, mixed into :class:`EPMoELayerBase`, whose construction builds the state annotated here."""

    FAMILY: ClassVar[MoEFamilySpec]
    ep_config: EPConfig
    expert_tp_size: int
    expert_tp_group: object
    expert_lora_scaling: float
    has_expert_lora: bool
    _expert_lora_attrs: frozenset[str]
    _base_expert_named_params: Callable[[], list]
    expert_named_params: Callable[[], list]

    # The axis expert TP shards each runtime attribute along; ``down_proj_bias`` stays whole on expert-TP rank 0.
    EXPERT_TP_SHARD_DIMS: ClassVar[Mapping[str, int]] = {
        "gate_proj": 2,
        "up_proj": 2,
        "down_proj": 1,
        "gate_proj_bias": 1,
        "up_proj_bias": 1,
    }

    def gather_expert_tensors(
        self, local: Mapping[str, torch.Tensor], *, retain: bool = True, dst: int | None = None
    ) -> dict:
        """COLLECTIVE over the expert-TP and dispatch-EP groups. ``local`` (this rank's tensors by runtime attribute,
        matmul convention) with every expert and expert-TP shard, in ``local``'s order; ``{}`` without ``retain``.
        With ``dst`` (a global rank) only that rank receives, and a rank outside the EP group holding it joins
        nothing; within it the expert-TP shards still gather across their group.

        Only a retaining rank holds earlier attributes through a later receive, so it is the rank that runs out. It
        drops them and joins the collective anyway, raising past the last one, so its peers never pair with the wrong
        tensor. With nothing to drop the failure is the peers' own footprint and raises at once, which they wait out
        until the NCCL watchdog fires, as for any rank that fails to allocate its receive."""
        return self._gather_expert_tensors(local, retain=retain, dst=dst)

    def _gather_expert_tensors(
        self,
        local: Mapping[str, torch.Tensor],
        *,
        retain: bool = True,
        dst: int | None = None,
        pre_allocated: Mapping[str, torch.Tensor] | None = None,
        alloc_dst: Callable[[str, tuple[int, ...], torch.dtype, torch.device], torch.Tensor] | None = None,
    ) -> dict:
        if dst is not None and not group_holds_rank(self.ep_config.process_group, dst):
            return {}
        group, ep_size = self.ep_config.dispatch_ep_group, self.ep_config.ep_size
        if _can_use_p2p_gather(group, ep_size, self.expert_tp_size, dst):
            return p2p_gather_cat_dict_to_rank(
                local,
                group,
                ep_size,
                dst=dst,
                receive=retain,
                pre_allocated=pre_allocated,
                alloc_dst=alloc_dst,
            )

        gathered = {}
        failure: torch.cuda.OutOfMemoryError | None = None

        def in_step(collective: Callable[[bool], torch.Tensor | None]) -> torch.Tensor | None:
            nonlocal failure
            try:
                return collective(retain and failure is None)
            except torch.cuda.OutOfMemoryError as oom:
                if not gathered:
                    raise
                failure = failure or oom
                gathered.clear()
                return collective(False)

        for attr, tensor in local.items():
            if attr in self.EXPERT_TP_SHARD_DIMS:
                dim = self.EXPERT_TP_SHARD_DIMS[attr]
                tensor = in_step(
                    lambda _, t=tensor, d=dim: all_gather_cat(t, d, self.expert_tp_group, self.expert_tp_size)
                )
            if dst is None:
                tensor = in_step(lambda _, t=tensor: all_gather_cat(t, 0, group, ep_size))
            elif ep_size > 1:
                if not group_holds_rank(group, dst):
                    continue
                tensor = in_step(
                    lambda receive, t=tensor: gather_cat_to_rank(t, group, ep_size, dst=dst, receive=receive)
                )
            elif get_global_rank() != dst:
                tensor = None
            if retain and failure is None and tensor is not None:
                gathered[attr] = tensor
        if failure is not None:
            raise failure
        return gathered

    def start_gather_expert_state_dict(
        self,
        *,
        device: torch.device | str = "cpu",
        merge_lora: bool = False,
        retain: bool = True,
        dst: int | None = None,
        stream: torch.cuda.Stream | None = None,
        prep_stream: torch.cuda.Stream | None = None,
        sync_caller: bool = True,
        alloc_dst: Callable[[str, tuple[int, ...], torch.dtype, torch.device], torch.Tensor] | None = None,
        send_scratch: dict[str, torch.Tensor] | None = None,
    ) -> ExpertGather:
        """COLLECTIVE (see :meth:`gather_expert_tensors`). Issues this layer's gather and returns before it completes
        when ``stream`` is given, so the caller can forward the previous layer meanwhile; the collective order on
        every rank is the order of the calls. ``merge_lora`` folds each grouped-LoRA delta into its weight, so the RL
        weight sync ships the trained experts rather than the frozen base."""
        # Gated on built adapters, not the flag: the weight sync asks for the fold unconditionally.
        if merge_lora and self.has_expert_lora and self.expert_tp_size > 1:
            raise NotImplementedError(
                f"{type(self).__name__}: merge_lora is not implemented for the expert-TP gather "
                f"(expert_tensor_parallel_size={self.expert_tp_size}) — the export would carry "
                f"the FROZEN base experts. Gather with expert_tensor_parallel_size=1, or "
                f"implement the fold for the sharded layout."
            )
        layout = self.FAMILY.expert_layout
        if dst is not None and not group_holds_rank(self.ep_config.process_group, dst):
            return ExpertGather(layout, {}, device=device, ready=None)
        caller = torch.cuda.current_stream() if (stream is not None and sync_caller) else None
        group, ep_size = self.ep_config.dispatch_ep_group, self.ep_config.ep_size
        p2p = _can_use_p2p_gather(group, ep_size, self.expert_tp_size, dst)
        active_prep = prep_stream if (prep_stream is not None and stream is not None) else stream
        with torch.cuda.stream(active_prep) if active_prep is not None else contextlib.nullcontext():
            if caller is not None:
                active_prep.wait_stream(caller)
            local = {}
            for attr, param in self._base_expert_named_params():
                local[attr] = materialize_dtensor(param.data)
                if merge_lora and attr in self._expert_lora_attrs:
                    lora_a = materialize_dtensor(getattr(self, f"{attr}_lora_A").data)
                    lora_b = materialize_dtensor(getattr(self, f"{attr}_lora_B").data)
                    delta = expert_lora_delta(lora_a, lora_b, self.expert_lora_scaling)
                    local[attr] = (local[attr].float() + delta).to(local[attr].dtype)
            pre_allocated: dict[str, torch.Tensor] = {}
            pre_interleave_oom: torch.cuda.OutOfMemoryError | None = None
            if layout.kind is ExpertLayoutKind.INTERLEAVED_GLU and self.expert_tp_size == 1:
                try:
                    pre_allocated = _pre_interleave_glu(
                        local,
                        ep_size=ep_size,
                        group=group,
                        dst=dst,
                        retain=retain,
                        p2p=p2p,
                        alloc_dst=alloc_dst,
                        send_scratch=send_scratch,
                    )
                except torch.cuda.OutOfMemoryError as exc:
                    if not p2p:
                        raise
                    pre_interleave_oom = exc
                    pre_allocated.clear()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    # Replace any remaining gate/up pair with zero-alloc markers so dst drains peers cleanly.
                    for g_name in ("gate_proj_gmm", "gate_proj"):
                        u_name = g_name.replace("gate", "up", 1)
                        if g_name in local and u_name in local:
                            g_t, _ = local.pop(g_name), local.pop(u_name)
                            local["gate_up_proj"] = _shape_marker_like(g_t, (*g_t.shape[:-1], 2 * g_t.shape[-1]))
                            if f"{g_name}_bias" in local and f"{u_name}_bias" in local:
                                gb, _ = local.pop(f"{g_name}_bias"), local.pop(f"{u_name}_bias")
                                local["gate_up_proj_bias"] = _shape_marker_like(gb, (*gb.shape[:-1], 2 * gb.shape[-1]))
                    retain = False
            if (
                active_prep is not stream
                and p2p
                and retain
                and pre_interleave_oom is None
                and dst is not None
                and get_global_rank() == dst
            ):
                dst_group_rank = dist.get_group_rank(group, dst)
                try:
                    for attr, tensor in list(local.items()):
                        if attr in pre_allocated:
                            continue
                        full_shape = (tensor.shape[0] * ep_size, *tensor.shape[1:])
                        dst_buf = (
                            alloc_dst(attr, full_shape, tensor.dtype, tensor.device)
                            if alloc_dst is not None
                            else torch.empty(full_shape, dtype=tensor.dtype, device=tensor.device)
                        )
                        local_e = tensor.shape[0]
                        local_slice = dst_buf[dst_group_rank * local_e : (dst_group_rank + 1) * local_e]
                        local_slice.copy_(tensor, non_blocking=True)
                        pre_allocated[attr] = dst_buf
                        local[attr] = local_slice
                except torch.cuda.OutOfMemoryError as exc:
                    pre_interleave_oom = exc
                    pre_allocated.clear()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    retain = False
            prep_ev: torch.cuda.Event | None = None
            if active_prep is not stream and stream is not None:
                for tensor in local.values():
                    if tensor.is_cuda and tensor.untyped_storage().nbytes() > 0:
                        tensor.record_stream(stream)
                for tensor in pre_allocated.values():
                    if tensor.is_cuda:
                        tensor.record_stream(stream)
                prep_ev = torch.cuda.Event()
                prep_ev.record(active_prep)

        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            if caller is not None and active_prep is not stream:
                stream.wait_stream(caller)
            if prep_ev is not None:
                stream.wait_event(prep_ev)
            gathered = self._gather_expert_tensors(
                local,
                retain=retain,
                dst=dst,
                pre_allocated=pre_allocated or None,
                alloc_dst=alloc_dst,
            )
            del local, pre_allocated
            if pre_interleave_oom is not None:
                raise pre_interleave_oom
            ready = None
            if stream is not None:
                ready = torch.cuda.Event()
                ready.record(stream)
        return ExpertGather(layout, gathered, device=device, ready=ready)

    def gather_expert_state_dict(
        self,
        *,
        device: torch.device | str = "cpu",
        merge_lora: bool = False,
        retain: bool = True,
        dst: int | None = None,
    ) -> dict:
        """COLLECTIVE (see :meth:`gather_expert_tensors`). This layer's experts in the family's hub layout on
        ``device``, on every rank that retains or only on ``dst``."""
        return self.start_gather_expert_state_dict(
            device=device, merge_lora=merge_lora, retain=retain, dst=dst
        ).finish()

    def is_expert_param(self, name: str) -> bool:
        """Whether ``name``, relative to this layer, is one of its expert tensors, native adapters included. Save and
        weight sync split by it."""
        return name.split(".")[0] in {attr for attr, _param in self.expert_named_params()}

    def gather_layer_state_dict(self, layer_name: str, *, merge_lora: bool = False, retain: bool = True) -> dict:
        """COLLECTIVE (see :meth:`gather_expert_tensors`, plus each FSDP2-sharded replicated tensor): the whole layer
        for a checkpoint in the hub spelling, gathered experts then persistent replicated params and buffers. No LoRA
        layer sits inside an EP layer, so replicated tensors are written as they are. Persistent only, since a
        non-persistent buffer is absent from the sharded save and would break merged-from-sharded == gathered."""
        experts = self.gather_expert_state_dict(merge_lora=merge_lora, retain=retain)
        gathered = {f"{layer_name}.{self.FAMILY.to_hub_key(key)}": tensor for key, tensor in experts.items()}
        del experts
        for name, tensor in itertools.chain(self.named_parameters(), persistent_buffers(self)):
            if self.is_expert_param(name):
                continue
            if retain:
                gathered.setdefault(f"{layer_name}.{self.FAMILY.to_hub_key(name)}", full_cpu_tensor(tensor.data))
            else:
                materialize_dtensor(tensor.data)  # the same collective, without the host copy
        return gathered
