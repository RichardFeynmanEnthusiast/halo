"""The trainer side of the rollout-engine weight sync: every rank gathers the EP experts, the buffers a family declares
and the dense shards, and the forwarding rank streams them under hub names, PEFT folded out of place."""

from __future__ import annotations

import contextlib
import inspect
import itertools
import logging
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import partial
from typing import Protocol

import torch
import torch.distributed as dist
from accelerate.utils import is_peft_model
from torch.distributed.tensor import DTensor, Shard
from transformers.core_model_loading import rename_source_key

from halo.checkpoint.hub_layout import export_conversions, reversed_export_transforms, revert_conversions
from halo.diagnostics.profiling import log_cuda_memory
from halo.distributed.expert_parallel.families.roster import ep_layer_classes, ep_layer_classes_for_config
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.distributed.lora_fold import lora_folded_data
from halo.distributed.tensor_parallel.plain_params import hand_sliced_suffixes, iter_hand_sliced_full
from halo.env import env_flag, weight_sync_gather_ahead
from halo.hardware import current_device
from halo.model_loading.dtype import has_packed_quantized_params
from halo.models.attention.gpt_oss_sinks import SinksPolicy, neutralized_gpt_oss_sinks, stamped_sinks_policy
from halo.models.fp8_rollout import Fp8RolloutPlan, RolloutWeightPrecision, fp8_rollout_refusal
from halo.models.introspection.config_access import config_model_types, get_config_field, text_config
from halo.models.introspection.unwrapping import (
    base_transformers_model,
    plain_peft_param_name,
    unwrap_framework_wrappers,
)
from halo.models.moe.balancing import (
    NATIVE_BALANCING_BIAS_ADOPTED_ATTR,
    is_transient_balancing_router,
    iter_balancing_routers,
    resolve_balancing_slot,
)
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.family_specs import find_moe_family_spec, moe_family_spellings
from halo.models.peft_adapters import LoraFolds, adapted_tied_embeddings, lora_fold_targets
from halo.runtime.collectives import (
    collective_side_stream,
    gather_dim0_shards_to_rank,
    group_holds_rank,
    p2p_gather_flat_shards_to_rank,
)
from halo.runtime.consensus import DeferredRankFailure, barrier_on_exit
from halo.runtime.dtensor import materialize_dtensor, to_local
from halo.runtime.ranks import has_process_group, is_global_main_process
from halo.weight_sync.chunking import (
    LARGE_DEVICE_FIRST_CHUNK_BYTES,
    LARGE_DEVICE_STEADY_CHUNK_BYTES,
    WEIGHT_SYNC_CHUNK_BYTES,
    is_budget_pinned,
    is_large_sync_device,
)
from halo.weight_sync.registry import resolve_weight_sync_client
from halo.weight_sync.staging import ChunkStager
from halo.weight_sync.transport.packed_broadcast import PACKED_BUFFER_BYTES

logger = logging.getLogger(__name__)

# The rank the push sends from: accelerate's main process, which `sync_weights_to_client` takes as the forwarding rank.
FORWARDING_RANK = 0
_EP_LAYER_POOL_SLOTS = 16
_EP_LAYER_POOL_MAX_BYTES = 32 << 30
_EP_SEND_SCRATCH_SLOTS = 5
_DENSE_SMALL_WINDOW_BYTES = 256 * 1024 * 1024
_DENSE_LARGE_WINDOW_BYTES = 1 << 34
_DENSE_SHARD_ALIGN_BYTES = 16
_DENSE_ARENA_ALIGN_BYTES = 256
_P2P_MAX_FSDP_SIZE = 8


class WeightSyncSender(Protocol):
    """What a push sends through: one engine client, or a pool of them."""

    def scope_co_load_groups(self, module_names: Iterable[str]) -> None: ...

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None: ...

    def finish_weight_update(self) -> None: ...

    def abort_weight_update(self) -> None: ...


def _dense_params(
    model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]
) -> Iterator[tuple[str, torch.nn.Parameter]]:
    """All but the EP experts and the hand-sliced TP shards, which are not DTensors and go gathered through the
    drain."""
    hand_sliced = hand_sliced_suffixes(model)
    prefix_depths = _ep_prefix_depths(ep_layers)
    for name, param in model.named_parameters():
        if _is_ep_expert_param(name, ep_layers, prefix_depths) or (hand_sliced and name.endswith(hand_sliced)):
            continue
        yield name, param


def _ep_prefix_depths(ep_layers: dict[str, EPMoELayerBase]) -> tuple[int, ...]:
    return tuple(sorted({root.count(".") + 1 for root in ep_layers}))


def _find_ep_layer(
    name: str,
    ep_layers: dict[str, EPMoELayerBase],
    prefix_depths: tuple[int, ...],
) -> tuple[str, EPMoELayerBase] | None:
    if not ep_layers:
        return None
    parts = name.split(".")
    n_parts = len(parts)
    for depth in prefix_depths:
        if n_parts > depth:
            root = ".".join(parts[:depth])
            layer = ep_layers.get(root)
            if layer is not None:
                return root, layer
    return None


def _is_ep_expert_param(name: str, ep_layers: dict[str, EPMoELayerBase], prefix_depths: tuple[int, ...]) -> bool:
    found = _find_ep_layer(name, ep_layers, prefix_depths)
    if found is None:
        return False
    root, layer = found
    return layer.is_expert_param(name[len(root) + 1 :])


@dataclass
class _WeightPushPlan:
    param_ids: tuple[int, ...]
    buffer_count: int
    ep_layers: dict[str, EPMoELayerBase]
    ep_prefix_depths: tuple[int, ...]
    module_names: tuple[str, ...]
    dense_params: tuple[tuple[str, torch.nn.Parameter], ...]
    all_params: tuple[torch.nn.Parameter, ...]
    all_buffers: tuple[torch.Tensor, ...]
    base_model: torch.nn.Module
    peft_prefix: str | None
    conversions: dict
    renamings: dict
    converters: dict


_push_plan_cache: weakref.WeakKeyDictionary[torch.nn.Module, _WeightPushPlan] = weakref.WeakKeyDictionary()
_persistent_sync_states: weakref.WeakKeyDictionary[torch.nn.Module, object] = weakref.WeakKeyDictionary()


def _resolve_weight_push_plan(model: torch.nn.Module) -> _WeightPushPlan:
    all_params = tuple(model.parameters())
    param_ids = tuple(id(p) for p in all_params)
    all_buffers = tuple(model.buffers())
    buffer_count = len(all_buffers)
    cached = _push_plan_cache.get(model)
    if cached is not None and cached.param_ids == param_ids and cached.buffer_count == buffer_count:
        return cached

    ep_layers = dict(named_ep_layers(model))
    ep_prefix_depths = _ep_prefix_depths(ep_layers)
    hand_sliced = hand_sliced_suffixes(model)
    dense_list: list[tuple[str, torch.nn.Parameter]] = []
    for name, param in model.named_parameters():
        if _is_ep_expert_param(name, ep_layers, ep_prefix_depths):
            continue
        if hand_sliced and name.endswith(hand_sliced):
            continue
        dense_list.append((name, param))
    dense_params = tuple(dense_list)
    module_names = tuple(name for name, _ in model.named_modules())
    base_model = base_transformers_model(model)
    peft_prefix = model.prefix if is_peft_model(model) else None
    conversions = export_conversions(base_model)
    renamings, converters = reversed_export_transforms(conversions)
    plan = _WeightPushPlan(
        param_ids=param_ids,
        buffer_count=buffer_count,
        ep_layers=ep_layers,
        ep_prefix_depths=ep_prefix_depths,
        module_names=module_names,
        dense_params=dense_params,
        all_params=all_params,
        all_buffers=all_buffers,
        base_model=base_model,
        peft_prefix=peft_prefix,
        conversions=conversions,
        renamings=renamings,
        converters=converters,
    )
    with contextlib.suppress(TypeError):
        _push_plan_cache[model] = plan
    return plan


def _reject_unpushed_folds(model: torch.nn.Module, folds: LoraFolds, pushed: set[int]) -> None:
    unpushed = folds.keys() - pushed
    if unpushed:
        names = sorted(name for name, param in model.named_parameters() if id(param) in unpushed)
        raise ValueError(
            f"PEFT LoRA adapts {names}, which the weight sync does not send through its dense push, the "
            f"only path that folds PEFT adapters: the served weights would miss their delta. EP expert "
            f"weights take native expert LoRA (list the expert projections in lora_target_modules)."
        )


def _reject_adapted_tied_embeddings(model: torch.nn.Module) -> None:
    adapted = adapted_tied_embeddings(model)
    if adapted:
        leaves = sorted({path.rpartition(".")[2] for path in adapted})
        raise ValueError(
            f"PEFT adapts the {' and '.join(adapted.values())} ({', '.join(adapted)}) of a tied embedding "
            f"pair (tie_word_embeddings): training computes the two halves with different weights, while a rollout "
            f"server launched from this checkpoint holds them as one tensor, so no weight sync can serve the trained "
            f"policy. Remove {', '.join(leaves)} from lora_target_modules and lora_modules_to_save."
        )


def _reject_model_state(model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]) -> None:
    _reject_adapted_tied_embeddings(model)
    if has_packed_quantized_params(model):
        raise ValueError(
            "QLoRA (quantized base weights) is not supported with rollout-engine weight sync: the sync forwards "
            "raw parameter storage under base-weight names, and bnb-packed non-floating-point tensors "
            "corrupt the served policy. Use plain LoRA (use_peft without load_in_4bit/load_in_8bit) "
            "or full fine-tuning."
        )
    _reject_unpushed_folds(
        model, lora_fold_targets(model), {id(param) for _name, param in _dense_params(model, ep_layers)}
    )
    # Refused rather than repaired: every checkpoint writer re-emits neutralized sinks, but this sync
    # forwards named_parameters and has no such seam.
    if neutralized_gpt_oss_sinks(model):
        raise ValueError(
            "GptOss weight sync with sinks removed by the flash_attention_2 reset_sinks reset: the "
            "sync sends named_parameters only, so the removed sinks are never pushed and the rollout "
            "engine keeps generating with the pretrained sinks while the trainer runs without them — "
            "permanently off-policy with no error at sync time. On-policy RL for GptOss requires "
            "reset_sinks: false with a sink-carrying attention implementation (flash_attention_4 / "
            "eager), which is what the shipped GRPO configs set."
        )
    if stamped_sinks_policy(model) is SinksPolicy.TRAINABLE:
        raise ValueError(
            "train_sinks: true is SFT-only: no rollout engine has a validated end-to-end sync for sinks "
            "that change every step, so the trainer would drift from its generator with no error at sync "
            "time. On-policy GptOss RL keeps the pretrained sinks live and frozen (reset_sinks: false)."
        )


def _engine_loaded_buffer_attrs(layer: EPMoELayerBase, config) -> tuple[str, ...]:
    buffers = layer.FAMILY.engine_loaded_buffers
    return buffers.attrs if buffers is not None and get_config_field(config, buffers.config_flag, False) else ()


def _engine_loaded_buffer(layer: EPMoELayerBase, attr: str) -> torch.Tensor:
    """Read through the owner: ``lora_modules_to_save`` may wrap it, and the wrapper answers with the copy that routes.
    A parameter is refused, as the dense push already sends it."""
    owner, _, leaf = attr.rpartition(".")
    buffer = getattr(layer.get_submodule(owner), leaf)
    if not isinstance(buffer, torch.Tensor) or isinstance(buffer, torch.nn.Parameter):
        raise AttributeError(f"{attr!r} is {type(buffer).__name__}, not a buffer")
    return buffer


_TRAIN_OFFLINE = (
    "Online and environmental GRPO cannot train it. Train it offline: offline GRPO needs no server "
    "(agent-docs/training-methods/grpo/offline.md)."
)
_PUSH_THE_BASE = "Set rollout_adapter_sync: false: a full-weight sync into it is validated on both engines."


def _synced_dense_tower(config) -> bool:
    """A dense text tower its composite's family lists in ``MoEFamilySpec.synced_dense_towers``."""
    tower = text_config(config)
    spec = find_moe_family_spec(getattr(config, "model_type", None))
    return tower is not config and spec is not None and getattr(tower, "model_type", None) in spec.synced_dense_towers


def dense_tower_refusal(config, *, adapter_sync: bool = False) -> str | None:
    """Why no weight sync takes ``config``, read off the config alone: a dense model under a spelling a MoE family
    claims, other than a tower its family lists in ``synced_dense_towers`` (``ministral3`` under ``mistral3``: Ministral
    3, run, and Devstral Small 2, admitted by type), which ``adapter_sync`` still refuses. ``None`` for any other config. The caller adds the
    remedy that fits it (:func:`dense_tower_remedy` for a GRPO run)."""
    spellings = moe_family_spellings(config)
    if not spellings or has_routed_experts(config):
        return None
    synced = _synced_dense_tower(config)
    if synced and not adapter_sync:
        return None
    family_layers = sorted(cls.__name__ for cls in ep_layer_classes() if vars(cls).get("FAMILY") in spellings)
    tower = text_config(config)
    dense = f"its {getattr(tower, 'model_type', None)} text tower is dense" if tower is not config else "it is dense"
    route = "no rollout_adapter_sync" if synced else "no weight sync"
    return (
        f"model_type {sorted(config_model_types(config))} is a spelling of the MoE family {', '.join(family_layers)}, "
        f"but this checkpoint has no routed experts: {dense}, and {route} into a dense model under that "
        f"spelling has been validated (agent-docs/infrastructure/rollout-servers.md#construction-gates)."
    )


def dense_tower_remedy(config) -> str:
    """What a GRPO run :func:`dense_tower_refusal` refuses can do instead."""
    return _PUSH_THE_BASE if _synced_dense_tower(config) else _TRAIN_OFFLINE


def _reject_dense_tower_of_a_family_spelling(config, *, adapter_sync: bool) -> None:
    """Ahead of the load :func:`_reject_stock_tree` would refuse after."""
    if (reason := dense_tower_refusal(config, adapter_sync=adapter_sync)) is not None:
        raise ValueError(f"{reason} {dense_tower_remedy(config)}")


def _reject_stock_tree(config, family_layers: list[str], client_cls, *, adapter_sync: bool) -> None:
    """A model with no live EP layer forwards its stock module tree, whose expert names no validated sync reads. Only a
    dense model passes, under no MoE family's spelling or a composite one validated for it
    (:func:`dense_tower_refusal`)."""
    model_types = sorted(config_model_types(config))
    routed = has_routed_experts(config)
    if family_layers and routed:
        raise ValueError(
            f"{', '.join(family_layers)} resolves for model_type {model_types}, but the model carries no live EP "
            f"layer (expert_parallel_size 1 with use_grouped_gemm: false): weight sync ships experts in the layout "
            f"the family's gather_expert_state_dict emits, and without an EP layer it would forward the stock "
            f"module tree's fused expert tensors under module names, which {client_cls.ENGINE_RELEASE}'s loader drops "
            f"with no error, so attention, norms and routers would sync while the experts keep serving launch "
            f"weights. Set use_grouped_gemm: true (the torchrun default), which installs the EP layers at "
            f"expert_parallel_size 1 too."
        )
    if (reason := dense_tower_refusal(config, adapter_sync=adapter_sync)) is not None:
        raise ValueError(f"{reason} {dense_tower_remedy(config)}")
    if routed:
        raise ValueError(
            f"model_type {model_types} is a MoE with no Halo EP family, so no expert layout has been validated against "
            f"{client_cls.ENGINE_RELEASE}: SGLang's loaders drop the stock tree's fused experts with no error, vLLM takes "
            f"them only where the checkpoint spells gate_proj/up_proj and drops w1/w3 names, and no sync into such a "
            f"family has run, so experts could keep serving launch weights while the rest syncs. Train it offline "
            f"(offline GRPO needs no server), or add the family (agent-docs/models/adding-a-model.md)."
        )


def _reject_unservable_model_types(config, backend: str, client_cls) -> None:
    unservable = sorted(client_cls.UNSERVABLE_MODEL_TYPES.keys() & config_model_types(config))
    if unservable:
        facts = "; ".join(
            f"{model_type}: {client_cls.UNSERVABLE_MODEL_TYPES[model_type]}" for model_type in unservable
        )
        raise ValueError(
            f"rollout_backend={backend!r} cannot serve model_type {unservable}, so the weight sync has "
            f"no served model to land in — {facts}. See {client_cls.__name__}.UNSERVABLE_MODEL_TYPES."
        )


def _reject_refused_families(
    families: list[tuple[str, type[EPMoELayerBase]]], client_cls, *, adapter_sync: bool = False
) -> None:
    """Refuses a family with a ``weight_sync_refusal``. Under ``adapter_sync`` no base is pushed, so a family validated
    as an adapter on this engine (``adapter_sync_backends``) passes."""
    for where, cls in families:
        if cls.FAMILY.weight_sync_refusal is None:
            continue
        if adapter_sync and client_cls.BACKEND_KEY in cls.FAMILY.adapter_sync_backends:
            continue
        validated = ", ".join(cls.FAMILY.adapter_sync_backends)
        adapter_route = (
            f" rollout_adapter_sync serves its LoRA adapters beside the launch base on rollout_backend: {validated}."
            if validated
            else ""
        )
        raise ValueError(
            f"{cls.__name__} (at {where!r}) does not support weight sync, which feeds "
            f"{client_cls.ENGINE_RELEASE}'s model.load_weights directly: {cls.FAMILY.weight_sync_refusal}."
            f"{adapter_route} Online and environmental GRPO cannot train this model otherwise. Train it offline: "
            f"offline GRPO needs no server (agent-docs/training-methods/grpo/offline.md)."
        )


def serves_family_as_adapter(config, backend: str) -> bool:
    """Whether ``config`` is a family an engine run validated ``rollout_adapter_sync`` on for ``backend``."""
    if config is None:
        return False
    return any(backend in cls.FAMILY.adapter_sync_backends for cls in ep_layer_classes_for_config(config))


def _named_families(
    model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]
) -> list[tuple[str, type[EPMoELayerBase]]]:
    """Each live EP layer's class by its path; without live layers (the stock module tree), the registry's classes for
    the model's config, which carry the same contract."""
    if ep_layers:
        return [(name, type(module)) for name, module in ep_layers.items()]
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    return [(f"model_type registry for {type(model).__name__}", cls) for cls in ep_layer_classes_for_config(config)]


def base_push_refusal(model: torch.nn.Module) -> str | None:
    """Why no engine takes this model's full weights (its family's ``weight_sync_refusal``), ``None`` where they push."""
    families = _named_families(model, dict(named_ep_layers(model)))
    return next((cls.FAMILY.weight_sync_refusal for _where, cls in families if cls.FAMILY.weight_sync_refusal), None)


def pushes_base(model: torch.nn.Module, *, adapter_sync: bool) -> bool:
    """Whether a sync writes the served base. ``False`` for an adapter-synced policy over a base no push carries: its
    servers keep the launch base and form no weight-sync group."""
    return not (adapter_sync and base_push_refusal(model) is not None)


def _reject_unquantizable_rollout(config, backend: str, precision: RolloutWeightPrecision) -> None:
    """Refuses ``rollout_weight_precision: fp8_block`` on a family no GPU row has validated it for."""
    if precision == "bf16":
        return
    if (reason := fp8_rollout_refusal(config)) is not None:
        raise ValueError(
            f"rollout_weight_precision={precision!r} with rollout_backend={backend!r} and model_type "
            f"{sorted(config_model_types(config))} is refused: {reason}. Set rollout_weight_precision: bf16."
        )


def reject_unsyncable_config(
    config, backend: str, precision: RolloutWeightPrecision = "bf16", *, adapter_sync: bool = False
) -> None:
    """What ``config`` alone settles, for a script to raise before the load and the server preflights a refused family
    would pay for first. ``None`` for a config no rank could read, which the trainer's gate still sees as a model.
    ``adapter_sync`` pushes no base, so a refused family validated as an adapter on ``backend`` passes."""
    if config is None:
        return
    client_cls = resolve_weight_sync_client(backend)
    _reject_unservable_model_types(config, backend, client_cls)
    registry = f"model_type registry for {config.model_type}"
    _reject_refused_families(
        [(registry, cls) for cls in ep_layer_classes_for_config(config)], client_cls, adapter_sync=adapter_sync
    )
    _reject_dense_tower_of_a_family_spelling(config, adapter_sync=adapter_sync)
    _reject_unquantizable_rollout(config, backend, precision)


def _reject_engine_fit(
    model: torch.nn.Module, backend: str, ep_layers: dict[str, EPMoELayerBase], *, adapter_sync: bool
) -> None:
    """Refuses an unservable family, one with a ``weight_sync_refusal``, a stock tree whose experts or spelling no engine
    layout covers (:func:`_reject_stock_tree`), and one missing a buffer the push must carry."""
    client_cls = resolve_weight_sync_client(backend)
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    _reject_unservable_model_types(config, backend, client_cls)
    families = _named_families(model, ep_layers)
    _reject_refused_families(families, client_cls, adapter_sync=adapter_sync)
    if not ep_layers:
        _reject_stock_tree(
            config, sorted({cls.__name__ for _where, cls in families}), client_cls, adapter_sync=adapter_sync
        )
    for where, layer in ep_layers.items():
        for attr in _engine_loaded_buffer_attrs(layer, config):
            try:
                _engine_loaded_buffer(layer, attr)
            except AttributeError as missing:
                raise ValueError(
                    f"{type(layer).__name__} (at {where!r}) declares the buffer {attr!r} the weight sync must carry, "
                    f"but the layer holds none: the family moved or renamed it upstream, and {client_cls.ENGINE_RELEASE} "
                    f"would keep a value the trainer does not route with. Update {layer.FAMILY.model_types[0]}'s "
                    f"engine_loaded_buffers."
                ) from missing
    _warn_on_a_bias_the_engine_drops(ep_layers, client_cls, config)


def _warn_on_a_bias_the_engine_drops(ep_layers: dict[str, EPMoELayerBase], client_cls, config) -> None:
    """COLLECTIVE for a sharded slot. A checkpoint trained with bias balancing routes on its bias here while this engine
    never loads it, a systematic difference on every prompt. A warning, since ``routing_replay: rollout`` closes it."""
    if not client_cls.DROPPED_BALANCING_BIAS_MODEL_TYPES & set(config_model_types(config)):
        return
    carrying = 0
    for layer in ep_layers.values():
        slots = (resolve_balancing_slot(layer, attr) for attr in layer.FAMILY.balancing_slot.attrs)
        slot = next((slot for slot in slots if slot is not None), None)
        carrying += slot is not None and bool(materialize_dtensor(getattr(*slot)).any())
    if carrying and is_global_main_process():
        logger.warning(
            f"{carrying} MoE layers of this checkpoint hold a nonzero router bias, and {client_cls.ENGINE_RELEASE}'s "
            f"loader drops it: the trainer routes on the bias and the engine does not, a systematic gap on every "
            f"prompt rather than rounding noise. Set routing_replay: rollout, so the update trains through the "
            f"engine's selection."
        )


def _reject_balancing_state(model: torch.nn.Module) -> None:
    """Refuse enabled bias-update balancing state: the payload is parameters, plus the buffers a family declares at
    the value they loaded with, and no bias that moves between pushes."""
    # Enabled state, not the mode string, which the shipped scripts downgrade first; Zaya's native buffer is
    # neither adopted nor transient.
    balancing = sorted(
        {
            type(m).__name__
            for m in iter_balancing_routers(model)
            if getattr(m, NATIVE_BALANCING_BIAS_ADOPTED_ATTR, False) or is_transient_balancing_router(m)
        }
    )
    if balancing:
        raise ValueError(
            f"router bias-update balancing is enabled on {', '.join(balancing)} while weight sync to an "
            f"external rollout engine is configured: the sync payload carries no bias that moves (an adopted "
            f"buffer or a transient side-buffer), so trainer routing drifts from the generator producing the "
            f"trajectories. Run weight-sync RL with "
            f"moe_balancing: none — the shipped GRPO scripts downgrade it automatically."
        )


def reject_unsyncable_model(
    model: torch.nn.Module, backend: str, precision: RolloutWeightPrecision = "bf16", *, adapter_sync: bool = False
) -> None:
    """Refuses at construction; structural, so every rank raises alike. ``adapter_sync`` pushes no base, so a refused
    family validated as an adapter on ``backend`` passes; :func:`pushes_base` holds it to its launch base."""
    ep_layers = dict(named_ep_layers(model))
    _reject_model_state(model, ep_layers)
    _reject_engine_fit(model, backend, ep_layers, adapter_sync=adapter_sync)
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    _reject_unquantizable_rollout(config, backend, precision)
    _reject_balancing_state(model)


class _HubForwarder:
    """The engine skips an unknown name silently, hence the hub keys. A tensor a reverse ``WeightConverter`` claims is
    held until :meth:`flush`, as a many-to-one revert needs all its sources."""

    def __init__(
        self,
        client: WeightSyncSender,
        model: torch.nn.Module,
        ep_layers: dict[str, EPMoELayerBase],
        peft_prefix: str | None,
        guard: DeferredRankFailure,
        fp8_plan: Fp8RolloutPlan | None = None,
        plan: _WeightPushPlan | None = None,
    ):
        self._client = client
        self._guard = guard
        self._fp8_plan = fp8_plan
        self._ep_layers = ep_layers
        self._peft_prefix = peft_prefix
        self._held: dict[str, torch.Tensor] = {}
        self._held_bytes = 0
        if plan is not None:
            self._model = plan.base_model
            self._conversions = plan.conversions
            self._renamings = plan.renamings
            self._converters = plan.converters
            self._ep_prefix_depths = plan.ep_prefix_depths
            storage_tensors = itertools.chain((p.data for p in plan.all_params), plan.all_buffers)
        else:
            self._model = base_transformers_model(model)
            self._conversions = export_conversions(self._model)
            self._renamings, self._converters = reversed_export_transforms(self._conversions)
            self._ep_prefix_depths = _ep_prefix_depths(ep_layers)
            storage_tensors = itertools.chain((p.data for p in model.parameters()), model.buffers())
        self._live_storages = frozenset(to_local(t).untyped_storage().data_ptr() for t in storage_tensors)
        self._client_accepts_owned = "owned" in inspect.signature(client.update_named_param).parameters
        self._explicit_owned_ids: set[int] = set()
        self.zero_copy_ids: set[int] = set()

    def mark_owned(self, tensor: torch.Tensor) -> torch.Tensor:
        """Mark ``tensor`` as owned for its next emission without altering :meth:`send`'s call signature."""
        self._explicit_owned_ids.add(id(tensor))
        return tensor

    def send(self, name: str, tensor: torch.Tensor, *, bounded: bool = True) -> None:
        """``bounded=False`` for a tensor the caller keeps alive and flushes itself, whose hold adds no bytes."""
        self._guard.run(partial(self._forward, name, tensor, bounded))

    def flush(self) -> None:
        self._guard.run(self._revert_held)

    def _forward(self, name: str, tensor: torch.Tensor, bounded: bool) -> None:
        found = _find_ep_layer(name, self._ep_layers, self._ep_prefix_depths)
        if found is not None:
            layer_name, layer = found
            prefix = f"{layer_name}."
            name = prefix + layer.FAMILY.to_hub_key(name[len(prefix) :])
        if self._peft_prefix is not None:
            name = plain_peft_param_name(name, self._peft_prefix)
            if name is None:
                return
        if not self._conversions:
            self._emit(name, tensor)
            return
        renamed, claimed_by = rename_source_key(name, self._renamings, self._converters, reverse=True)
        if claimed_by is None:
            self._emit(renamed, tensor)
            return
        self._held[name] = tensor
        if not bounded:
            return
        self._held_bytes += tensor.nbytes
        if self._held_bytes > WEIGHT_SYNC_CHUNK_BYTES:
            raise RuntimeError(
                f"weight sync is holding {self._held_bytes / 2**30:.2f} GiB on the forwarding rank: "
                f"{len(self._held)} tensors up to {name!r} are claimed by a reverse WeightConverter of "
                f"{type(self._model).__name__} and cannot be sent until their sources are complete. The "
                f"held set lives on that one rank's GPU beside the gather, so it is bounded at "
                f"{WEIGHT_SYNC_CHUNK_BYTES / 2**30:.2f} GiB (HALO_WEIGHT_SYNC_CHUNK_MB) — a converter claiming "
                f"per-decoder-layer tensors needs a flush per layer, not one per gather phase."
            )

    def _revert_held(self) -> None:
        if not self._held:
            return
        held, self._held, self._held_bytes = self._held, {}, 0
        for hub_name, hub_tensor in revert_conversions(self._model, held, self._conversions).items():
            self._emit(hub_name, hub_tensor)

    def _emit(self, hub_name: str, tensor: torch.Tensor) -> None:
        """Under block-FP8 rollouts a selected weight goes out as the fp8 values and scales the server stores."""
        if self._fp8_plan is None:
            explicit = id(tensor) in self._explicit_owned_ids
            if explicit:
                self._explicit_owned_ids.discard(id(tensor))
            unaliased = (
                tensor.untyped_storage().data_ptr() not in self._live_storages
                and tensor.untyped_storage().nbytes() == tensor.nbytes
            )
            is_owned = explicit or unaliased
            if is_owned and self._client_accepts_owned:
                self.zero_copy_ids.add(id(tensor))
                self._client.update_named_param(hub_name, tensor, owned=True)
            else:
                self._client.update_named_param(hub_name, tensor)
            return
        for sent_name, sent in self._fp8_plan.expand(hub_name, tensor):
            # A tensor the plan made is nobody else's; one it passed through still aliases the live weight.
            if sent is not tensor and self._client_accepts_owned:
                self.zero_copy_ids.add(id(sent))
                self._client.update_named_param(sent_name, sent, owned=True)
            else:
                self._client.update_named_param(sent_name, sent)


@dataclass
class _PooledLayerSlot:
    buffers: dict[tuple[str, tuple[int, ...], torch.dtype], torch.Tensor]
    issued_views: list[torch.Tensor]
    staged_events: dict[int, list[torch.cuda.Event]]
    fallback_event: torch.cuda.Event | None = None
    in_gather: bool = False
    sync_generation: int = 0


class _EPLayerBufferPool:
    """Event-gated reusable Rank-0 EP layer pool on >= 120 GiB GPUs: persistent across syncs and retired either by
    in-sync ``StagedChunk`` reader events or by ``stager.completed_syncs`` advancing at sync completion."""

    def __init__(
        self,
        stager: ChunkStager,
        stream: torch.cuda.Stream,
        caller_stream: torch.cuda.Stream,
        *,
        prep_stream: torch.cuda.Stream | None = None,
        max_slots: int = _EP_LAYER_POOL_SLOTS,
        max_bytes: int = _EP_LAYER_POOL_MAX_BYTES,
    ) -> None:
        self._stager = stager
        self._stream = stream
        self._prep_stream = prep_stream
        self._caller = caller_stream
        self._max_slots = max_slots
        self._max_bytes = max_bytes
        self._allocated_bytes = 0
        self._current_sync = stager.completed_syncs
        self._slots: list[_PooledLayerSlot] = []
        self._layer_slots: dict[int, _PooledLayerSlot] = {}
        self._zero_copy_ids: set[int] = set()

    def prepare_for_sync(
        self,
        stager: ChunkStager,
        stream: torch.cuda.Stream,
        caller_stream: torch.cuda.Stream,
        *,
        prep_stream: torch.cuda.Stream | None = None,
    ) -> None:
        if stager is not self._stager:
            self.clear()
            self._stager = stager
        self._stream = stream
        self._prep_stream = prep_stream
        self._caller = caller_stream
        self._current_sync = stager.completed_syncs
        self._layer_slots.clear()
        self._zero_copy_ids = set()
        for slot in self._slots:
            if slot.sync_generation < self._current_sync:
                slot.in_gather = False
                slot.issued_views.clear()
                slot.staged_events.clear()
                slot.fallback_event = None

    def _poll_staged(self) -> None:
        recent = self._stager.recent_staged()
        for slot in self._slots:
            if slot.in_gather or slot.sync_generation < self._current_sync:
                continue
            for view in slot.issued_views:
                view_id = id(view)
                if view_id in self._zero_copy_ids and view_id not in slot.staged_events:
                    for staged in recent:
                        events = staged.readers_of(view)
                        if events is not None:
                            slot.staged_events[view_id] = events
                            break

    def _slot_dependencies(self, slot: _PooledLayerSlot) -> list[torch.cuda.Event] | None:
        """All GPU events gating ``slot`` reuse, or ``None`` if any view still sits un-staged in ``_param_buffer``."""
        if slot.in_gather:
            return None
        if slot.sync_generation < self._current_sync:
            return []
        events: list[torch.cuda.Event] = []
        if slot.fallback_event is not None:
            events.append(slot.fallback_event)
        for view in slot.issued_views:
            view_id = id(view)
            if view_id in self._zero_copy_ids:
                ev_list = slot.staged_events.get(view_id)
                if ev_list is None:
                    return None
                events.extend(ev_list)
        return events

    def _can_grow_slots(self) -> bool:
        if len(self._slots) >= self._max_slots:
            return False
        if len(self._slots) < 4:
            return True
        slot_bytes = sum(buf.nbytes for buf in self._slots[0].buffers.values())
        return self._allocated_bytes + slot_bytes <= self._max_bytes

    def begin_layer(
        self,
        layer_index: int,
    ) -> Callable[[str, tuple[int, ...], torch.dtype, torch.device], torch.Tensor]:
        self._poll_staged()
        chosen: _PooledLayerSlot | None = None
        chosen_events: list[torch.cuda.Event] = []
        oldest_pending: tuple[_PooledLayerSlot, list[torch.cuda.Event]] | None = None

        for slot in self._slots:
            deps = self._slot_dependencies(slot)
            if deps is None:
                continue
            if all(ev.query() for ev in deps):
                chosen = slot
                chosen_events = deps
                break
            if oldest_pending is None:
                oldest_pending = (slot, deps)

        if chosen is None and self._can_grow_slots():
            chosen = _PooledLayerSlot(buffers={}, issued_views=[], staged_events={})
            self._slots.append(chosen)
        elif chosen is None and oldest_pending is not None:
            chosen, chosen_events = oldest_pending

        if chosen is None:
            return lambda _attr, shape, dtype, device: torch.empty(shape, dtype=dtype, device=device)

        for ev in chosen_events:
            if self._prep_stream is not None:
                self._prep_stream.wait_event(ev)
            self._stream.wait_event(ev)
        chosen.issued_views.clear()
        chosen.staged_events.clear()
        chosen.fallback_event = None
        chosen.in_gather = True
        chosen.sync_generation = self._current_sync
        self._layer_slots[layer_index] = chosen

        def alloc(attr: str, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
            key = (attr, shape, dtype)
            buf = chosen.buffers.get(key)
            if buf is None or buf.device != device:
                stale_keys = [k for k in chosen.buffers if k[0] == attr]
                for stale in stale_keys:
                    old = chosen.buffers.pop(stale)
                    self._allocated_bytes = max(0, self._allocated_bytes - old.nbytes)
                with torch.cuda.stream(self._caller):
                    buf = torch.empty(shape, dtype=dtype, device=device)
                    alloc_ev = torch.cuda.Event()
                    alloc_ev.record(self._caller)
                buf.record_stream(self._stream)
                self._stream.wait_event(alloc_ev)
                if self._prep_stream is not None:
                    buf.record_stream(self._prep_stream)
                    self._prep_stream.wait_event(alloc_ev)
                chosen.buffers[key] = buf
                self._allocated_bytes += buf.nbytes
            view = buf.view(buf.shape)
            chosen.issued_views.append(view)
            return view

        return alloc

    def end_layer(self, layer_index: int, zero_copy_ids: set[int]) -> None:
        self._zero_copy_ids = zero_copy_ids
        slot = self._layer_slots.pop(layer_index, None)
        if slot is None:
            return
        if any(id(view) not in zero_copy_ids for view in slot.issued_views):
            ev = torch.cuda.Event()
            ev.record(self._caller)
            slot.fallback_event = ev
        slot.in_gather = False

    def finish_sync(self) -> None:
        for slot in self._slots:
            slot.in_gather = False
        self._layer_slots.clear()

    def clear(self) -> None:
        for slot in self._slots:
            for buf in slot.buffers.values():
                if buf.is_cuda:
                    buf.record_stream(self._stream)
                    if self._prep_stream is not None:
                        buf.record_stream(self._prep_stream)
        self._slots.clear()
        self._layer_slots.clear()
        self._allocated_bytes = 0


class _PersistentModelSyncState:
    """Cross-sync reusable CUDA pools and prep streams for >= 120 GiB GPUs, tied to ``model`` and cleared on
    ``close_communicator`` or sync abort."""

    def __init__(self) -> None:
        self.ep_prep_stream: torch.cuda.Stream | None = None
        self.ep_layer_pool: _EPLayerBufferPool | None = None
        ring = [({}, [None]) for _ in range(_EP_SEND_SCRATCH_SLOTS)]
        self.ep_send_ring: list[tuple[dict[str, torch.Tensor], list[torch.cuda.Event | None]]] = ring
        self.ep_send_cursor = 0
        self.dense_plan_ref: weakref.ReferenceType[_WeightPushPlan] | None = None
        self.batched_dense: _BatchedDenseGather | None = None
        self._registered_senders: weakref.WeakSet[object] = weakref.WeakSet()

    def bind_sender(self, sender: WeightSyncSender | None) -> None:
        if sender is None:
            return
        try:
            if sender in self._registered_senders:
                return
            self._registered_senders.add(sender)
        except TypeError:
            pass
        register_close = getattr(sender, "register_close_callback", None)
        if register_close is not None:
            register_close(self.clear)

    def ensure_ep_prep_stream(self, device: torch.device) -> torch.cuda.Stream:
        if self.ep_prep_stream is None or self.ep_prep_stream.device != device:
            self.ep_prep_stream = torch.cuda.Stream(device=device)
        return self.ep_prep_stream

    def resolve_ep_pool(
        self,
        stager: ChunkStager,
        stream: torch.cuda.Stream,
        caller_stream: torch.cuda.Stream,
        prep_stream: torch.cuda.Stream | None,
    ) -> _EPLayerBufferPool:
        if self.ep_layer_pool is None:
            self.ep_layer_pool = _EPLayerBufferPool(
                stager,
                stream,
                caller_stream,
                prep_stream=prep_stream,
            )
        else:
            self.ep_layer_pool.prepare_for_sync(
                stager,
                stream,
                caller_stream,
                prep_stream=prep_stream,
            )
        return self.ep_layer_pool

    def next_ep_send_slot(
        self,
        prep_stream: torch.cuda.Stream | None,
        stream: torch.cuda.Stream | None,
    ) -> tuple[dict[str, torch.Tensor], list[torch.cuda.Event | None]]:
        ring_len = len(self.ep_send_ring)
        slot_dict, event_box = self.ep_send_ring[self.ep_send_cursor % ring_len]
        self.ep_send_cursor += 1
        prev_ev = event_box[0]
        if prev_ev is not None:
            if prep_stream is not None:
                prep_stream.wait_event(prev_ev)
            elif stream is not None:
                stream.wait_event(prev_ev)
        event_box[0] = None
        return slot_dict, event_box

    def resolve_batched_dense(
        self,
        plan: _WeightPushPlan,
        folds: LoraFolds,
        guard: DeferredRankFailure,
        forwarding_rank: int,
    ) -> _BatchedDenseGather:
        if (
            not folds
            and self.batched_dense is not None
            and not self.batched_dense.is_cleared
            and self.dense_plan_ref is not None
            and self.dense_plan_ref() is plan
        ):
            self.batched_dense.prepare_for_sync(guard)
            return self.batched_dense
        if self.batched_dense is not None and not folds:
            self.batched_dense.clear()
        dense = _BatchedDenseGather(
            plan.dense_params,
            folds,
            guard,
            forwarding_rank,
        )
        dense._persistent = not folds
        if not folds:
            self.batched_dense = dense
            self.dense_plan_ref = weakref.ref(plan)
        return dense

    def clear(self) -> None:
        if self.ep_layer_pool is not None:
            self.ep_layer_pool.clear()
            self.ep_layer_pool = None
        side = collective_side_stream()
        for slot_dict, event_box in self.ep_send_ring:
            for buf in slot_dict.values():
                if buf.is_cuda:
                    if side is not None:
                        buf.record_stream(side)
                    if self.ep_prep_stream is not None:
                        buf.record_stream(self.ep_prep_stream)
            slot_dict.clear()
            event_box[0] = None
        self.ep_send_cursor = 0
        if self.batched_dense is not None:
            self.batched_dense.clear()
            self.batched_dense = None
        self.dense_plan_ref = None


def _resolve_persistent_sync_state(
    model: torch.nn.Module,
    device: torch.device,
    sender: WeightSyncSender | None,
) -> _PersistentModelSyncState | None:
    if not is_large_sync_device(device):
        return None
    state = _persistent_sync_states.get(model)
    if not isinstance(state, _PersistentModelSyncState):
        state = _PersistentModelSyncState()
        with contextlib.suppress(TypeError):
            _persistent_sync_states[model] = state
    state.bind_sender(sender)
    return state


def _clear_persistent_sync_state(model: torch.nn.Module) -> None:
    state = _persistent_sync_states.pop(model, None)
    if isinstance(state, _PersistentModelSyncState):
        state.clear()


def _sender_chunk_stager(sender: WeightSyncSender | None) -> ChunkStager | None:
    if sender is None:
        return None
    stager = getattr(sender, "chunk_stager", None)
    return stager if isinstance(stager, ChunkStager) else None


def _sender_uses_vllm_interleaved_schedule(sender: WeightSyncSender | None) -> bool:
    if sender is None:
        return False
    backend = getattr(sender, "BACKEND_NAME", "")
    if not isinstance(backend, str) or backend.lower() != "vllm":
        return False
    return not bool(getattr(sender, "has_co_load_groups", True))


def _partition_interleaved_dense(
    items: list[tuple[str, torch.Tensor, bool]],
) -> tuple[
    list[tuple[str, torch.Tensor, bool]],
    list[tuple[str, torch.Tensor, bool]],
    list[list[tuple[str, torch.Tensor, bool]]],
    list[tuple[str, torch.Tensor, bool]],
]:
    """Split dense tensors into initial and deferred zero-copy weights, closed small-tensor slabs, and a tail."""
    large: list[tuple[str, torch.Tensor, bool]] = []
    small_by_module: dict[str, list[tuple[str, torch.Tensor, bool]]] = {}
    for item in items:
        name, tensor, _ = item
        if tensor.nbytes > PACKED_BUFFER_BYTES and tensor.is_contiguous():
            large.append(item)
        else:
            module_key = name.rsplit(".", 1)[0] if "." in name else name
            small_by_module.setdefault(module_key, []).append(item)
    small = [item for group in small_by_module.values() for item in group]
    slabs: list[list[tuple[str, torch.Tensor, bool]]] = []
    slab_start = 0
    slab_bytes = 0
    for idx, (_, tensor, _) in enumerate(small):
        slab_bytes += tensor.nbytes
        if slab_bytes > PACKED_BUFFER_BYTES:
            slabs.append(small[slab_start : idx + 1])
            slab_start = idx + 1
            slab_bytes = 0
    initial_slab_bytes = sum(tensor.nbytes for _, tensor, _ in slabs[0]) if slabs else 0
    if large and large[0][1].nbytes + initial_slab_bytes <= LARGE_DEVICE_FIRST_CHUNK_BYTES:
        chunk0_large, deferred_large = large[:1], large[1:]
    else:
        chunk0_large, deferred_large = [], large
    return chunk0_large, deferred_large, slabs, small[slab_start:]


def _send_ep_expert_weights(
    ep_layers: dict[str, EPMoELayerBase],
    forwarder: _HubForwarder | None,
    guard: DeferredRankFailure,
    *,
    forwarding_rank: int = FORWARDING_RANK,
    stager: ChunkStager | None = None,
    persistent_state: _PersistentModelSyncState | None = None,
    on_all_ep_issued: Callable[[], None] | None = None,
    on_before_first_ep_send: Callable[[], None] | None = None,
    on_before_ep_layer: Callable[[int], None] | None = None,
    on_after_ep_layer: Callable[[], None] | None = None,
    on_after_all_ep_sent: Callable[[], None] | None = None,
) -> None:
    """COLLECTIVE. Each layer is delivered to ``forwarding_rank`` alone, and layer k+1's gather is issued before layer k
    is forwarded (``HALO_WEIGHT_SYNC_GATHER_AHEAD`` layers ahead, 0 for strictly in turn), in one order on every rank.
    The retained assembly is the sync's largest rank-local allocation, so it runs under ``guard`` and retaining stops
    after a failure. The gather stays in step through a failed retained receive
    (:meth:`~halo.distributed.expert_parallel.moe_layer.gather.EPGatherMixin.gather_expert_tensors`)."""
    device = current_device()
    large_device = is_large_sync_device(device)
    ahead = weight_sync_gather_ahead(3 if large_device else 1)
    layers = list(ep_layers.items())
    stream = collective_side_stream() if ahead else None
    caller_stream = torch.cuda.current_stream() if stream is not None else None
    use_prep = persistent_state is not None and stream is not None and device.type == "cuda"
    prep_stream = persistent_state.ensure_ep_prep_stream(device) if use_prep else None
    if stream is not None and caller_stream is not None:
        entry_event = torch.cuda.Event()
        entry_event.record(caller_stream)
        stream.wait_event(entry_event)
        if prep_stream is not None:
            prep_stream.wait_event(entry_event)

    layer_pool: _EPLayerBufferPool | None = None
    owns_layer_pool = False
    if (
        forwarder is not None
        and stager is not None
        and stream is not None
        and caller_stream is not None
        and large_device
    ):
        if persistent_state is not None:
            layer_pool = persistent_state.resolve_ep_pool(stager, stream, caller_stream, prep_stream)
        else:
            layer_pool = _EPLayerBufferPool(stager, stream, caller_stream, prep_stream=prep_stream)
            owns_layer_pool = True

    ephemeral_send_scratch: dict[str, torch.Tensor] = {}
    issued: deque = deque()
    ep_issued_notified = False

    def notify_ep_issued() -> None:
        nonlocal ep_issued_notified
        if not ep_issued_notified and on_all_ep_issued is not None:
            ep_issued_notified = True
            on_all_ep_issued()

    def issue(index: int) -> None:
        # Only the forwarding rank needs the assembled layer, and only while it can still send it.
        retain = forwarder is not None and guard.reason is None
        layer = layers[index][1]
        kwargs: dict[str, object] = {
            "device": "cuda",
            "merge_lora": True,
            "retain": retain,
            "dst": forwarding_rank,
            "stream": stream,
        }
        gather_params = inspect.signature(layer.start_gather_expert_state_dict).parameters
        if "sync_caller" in gather_params and stream is not None:
            kwargs["sync_caller"] = False
        if prep_stream is not None and "prep_stream" in gather_params:
            kwargs["prep_stream"] = prep_stream
        ring_event_box: list[torch.cuda.Event | None] | None = None
        if retain and layer_pool is not None and "alloc_dst" in gather_params:
            kwargs["alloc_dst"] = layer_pool.begin_layer(index)
        elif not retain and forwarder is None and "send_scratch" in gather_params:
            if persistent_state is not None and stream is not None:
                slot_dict, ring_event_box = persistent_state.next_ep_send_slot(prep_stream, stream)
                kwargs["send_scratch"] = slot_dict
            else:
                kwargs["send_scratch"] = ephemeral_send_scratch
        gather = partial(layer.start_gather_expert_state_dict, **kwargs)
        # Guarded only where it retains: elsewhere a raise is a group-wide failure, not this rank's own.
        pending = guard.run(gather) if retain else gather()
        if ring_event_box is not None and pending is not None:
            ring_event_box[0] = getattr(pending, "ready_event", None)
        issued.append(pending)

    try:
        for index in range(min(ahead, len(layers))):
            issue(index)
        if len(layers) <= ahead:
            notify_ep_issued()
        if on_before_first_ep_send is not None and layers:
            on_before_first_ep_send()
        for index, (layer_name, _) in enumerate(layers):
            if index + ahead < len(layers):
                issue(index + ahead)
                if index + ahead == len(layers) - 1:
                    notify_ep_issued()
            pending = issued.popleft()
            gathered = guard.run(pending.finish) if forwarder is not None and pending is not None else None
            del pending
            if gathered:
                if on_before_ep_layer is not None:
                    on_before_ep_layer(sum(param_data.nbytes for param_data in gathered.values()))
                for param_name, param_data in gathered.items():
                    # Alive in ``gathered`` until the flush below, so a hub split's hold costs nothing here; Step-3.7's
                    # fused bank alone is 5.6 GiB per layer at its release shape.
                    forwarder.send(f"{layer_name}.{param_name}", param_data, bounded=False)
                # Per layer, so a hub split of these experts never outlives the next gather.
                forwarder.flush()
                del param_data  # the loop's last binding would hold one tensor through the next gather
            # Released before the next layer's gather finishes, so only issued-ahead assemblies stay alive beside it.
            del gathered
            if layer_pool is not None:
                layer_pool.end_layer(index, forwarder.zero_copy_ids if forwarder is not None else set())
            if on_after_ep_layer is not None:
                on_after_ep_layer()
        notify_ep_issued()
        if on_after_all_ep_sent is not None and layers:
            on_after_all_ep_sent()
    finally:
        if layer_pool is not None:
            if owns_layer_pool:
                layer_pool.clear()
            else:
                layer_pool.finish_sync()
        if stream is not None:
            for buf in ephemeral_send_scratch.values():
                buf.record_stream(stream)
        ephemeral_send_scratch.clear()


def _send_engine_loaded_buffers(ep_layers: dict[str, EPMoELayerBase], forwarder: _HubForwarder | None, config) -> None:
    """COLLECTIVE for a sharded buffer, so every rank walks them. Run before the dense push, whose flush ends the
    forwarder's holding."""
    for layer_name, layer in ep_layers.items():
        for attr in _engine_loaded_buffer_attrs(layer, config):
            data = materialize_dtensor(_engine_loaded_buffer(layer, attr))
            if forwarder is not None:
                forwarder.send(f"{layer_name}.{attr}", data)


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


@dataclass(frozen=True)
class _DenseLargeParam:
    name: str
    param: torch.nn.Parameter
    local_shape: tuple[int, ...]
    full_shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    full_nbytes: int
    order_index: int


@dataclass(frozen=True)
class _DenseBatchParam:
    name: str
    param: torch.nn.Parameter
    local_shape: tuple[int, ...]
    full_shape: tuple[int, ...]
    dtype: torch.dtype
    offset: int
    nbytes: int
    arena_offset: int
    full_nbytes: int
    order_index: int


@dataclass
class _DenseBatchWindow:
    mesh_group: dist.ProcessGroup
    mesh_size: int
    device: torch.device
    large_device: bool
    large_entries: tuple[_DenseLargeParam, ...]
    entries: tuple[_DenseBatchParam, ...]
    total_bytes: int
    arena_bytes: int
    ready_event: torch.cuda.Event | None = None
    received: dict[int, torch.Tensor] | None = None
    large_ready: dict[int, torch.Tensor] | None = None
    arena_ready: torch.Tensor | None = None


class _BatchedDenseGather:
    """Groups 1-D FSDP2 ``Shard(0)`` dense DTensors into P2P windows. On >= 120 GiB GPUs, >256 MiB full tensors receive
    directly into persistent ``[total_rows, ...]`` buffers while <=256 MiB tensors assemble inside a persistent
    contiguous ``uint8`` arena via ``torch._foreach_copy_``."""

    def __init__(
        self,
        dense_params: tuple[tuple[str, torch.nn.Parameter], ...],
        folds: LoraFolds,
        guard: DeferredRankFailure,
        forwarding_rank: int,
        *,
        persistent: bool = False,
    ) -> None:
        self._guard = guard
        self._forwarding_rank = forwarding_rank
        self._persistent = persistent
        self._windows: list[_DenseBatchWindow] = []
        self.batched_ids: set[int] = set()
        self._send_buf: torch.Tensor | None = None
        self._recv_bufs: dict[int, torch.Tensor] = {}
        self._large_bufs: dict[tuple[int, int, tuple[int, ...], torch.dtype], torch.Tensor] = {}
        self._arena_buf: torch.Tensor | None = None
        self._stream = collective_side_stream()
        self._prep_stream: torch.cuda.Stream | None = None
        self._emitted = False
        self._cleared = False
        self._build_windows(dense_params, folds)

    @property
    def is_emitted(self) -> bool:
        return self._emitted

    @property
    def is_cleared(self) -> bool:
        return self._cleared

    @property
    def is_large_device(self) -> bool:
        return bool(self._windows) and all(window.large_device for window in self._windows)

    def prepare_for_sync(self, guard: DeferredRankFailure) -> None:
        self._guard = guard
        self._emitted = False
        for window in self._windows:
            window.ready_event = None
            window.received = None
            window.large_ready = None
            window.arena_ready = None

    def _build_windows(
        self,
        dense_params: tuple[tuple[str, torch.nn.Parameter], ...],
        folds: LoraFolds,
    ) -> None:
        if not has_process_group():
            return
        eligible: list[tuple[dist.ProcessGroup, int, torch.device, str, torch.nn.Parameter, torch.Tensor]] = []
        for name, param in dense_params:
            if id(param) in folds or not isinstance(param.data, DTensor):
                continue
            dt = param.data
            if dt.device.type != "cuda" or dt.device_mesh.ndim != 1:
                continue
            if len(dt.placements) != 1 or not isinstance(dt.placements[0], Shard) or dt.placements[0].dim != 0:
                continue
            mesh_pg = dt.device_mesh.get_group(0)
            mesh_size = dt.device_mesh.size(0)
            if not (1 < mesh_size <= _P2P_MAX_FSDP_SIZE):
                continue
            if dist.get_backend(mesh_pg) != dist.Backend.NCCL or not group_holds_rank(mesh_pg, self._forwarding_rank):
                continue
            local_t = to_local(dt)
            if dt.shape[0] % mesh_size != 0 or local_t.shape != (dt.shape[0] // mesh_size, *dt.shape[1:]):
                continue
            eligible.append((mesh_pg, mesh_size, dt.device, name, param, local_t))
            self.batched_ids.add(id(param))

        if not eligible:
            return

        large_device = is_large_sync_device(eligible[0][2])
        window_limit = _DENSE_LARGE_WINDOW_BYTES if large_device else _DENSE_SMALL_WINDOW_BYTES
        current_key: tuple[int, int, torch.device] | None = None
        current_pg: dist.ProcessGroup | None = None
        large_entries: list[_DenseLargeParam] = []
        entries: list[_DenseBatchParam] = []
        offset = 0
        arena_offset = 0
        order_counter = 0

        def flush_window() -> None:
            nonlocal large_entries, entries, offset, arena_offset
            if (entries or large_entries) and current_pg is not None and current_key is not None:
                self._windows.append(
                    _DenseBatchWindow(
                        mesh_group=current_pg,
                        mesh_size=current_key[1],
                        device=current_key[2],
                        large_device=large_device,
                        large_entries=tuple(large_entries),
                        entries=tuple(entries),
                        total_bytes=offset,
                        arena_bytes=arena_offset,
                    )
                )
            large_entries = []
            entries = []
            offset = 0
            arena_offset = 0

        for mesh_pg, mesh_size, device, name, param, local_t in eligible:
            key = (id(mesh_pg), mesh_size, device)
            nbytes = local_t.numel() * local_t.element_size()
            full_nbytes = nbytes * mesh_size
            full_shape = (local_t.shape[0] * mesh_size, *local_t.shape[1:])
            order_idx = order_counter
            order_counter += 1
            if current_key is not None and key != current_key:
                flush_window()
            if large_device and full_nbytes > PACKED_BUFFER_BYTES:
                current_key = key
                current_pg = mesh_pg
                large_entries.append(
                    _DenseLargeParam(
                        name=name,
                        param=param,
                        local_shape=tuple(local_t.shape),
                        full_shape=full_shape,
                        dtype=local_t.dtype,
                        nbytes=nbytes,
                        full_nbytes=full_nbytes,
                        order_index=order_idx,
                    )
                )
                continue
            aligned_offset = _align_up(offset, _DENSE_SHARD_ALIGN_BYTES)
            if current_key is not None and entries and aligned_offset + nbytes > window_limit:
                flush_window()
                aligned_offset = 0
            aligned_arena = _align_up(arena_offset, _DENSE_ARENA_ALIGN_BYTES)
            current_key = key
            current_pg = mesh_pg
            entries.append(
                _DenseBatchParam(
                    name=name,
                    param=param,
                    local_shape=tuple(local_t.shape),
                    full_shape=full_shape,
                    dtype=local_t.dtype,
                    offset=aligned_offset,
                    nbytes=nbytes,
                    arena_offset=aligned_arena,
                    full_nbytes=full_nbytes,
                    order_index=order_idx,
                )
            )
            offset = aligned_offset + nbytes
            arena_offset = aligned_arena + full_nbytes
        flush_window()

    def _issue_large_device_window(self, window_idx: int, window: _DenseBatchWindow, *, wait_caller: bool) -> None:
        stream = self._stream
        assert stream is not None
        caller = torch.cuda.current_stream(window.device)
        if self._prep_stream is None or self._prep_stream.device != window.device:
            self._prep_stream = torch.cuda.Stream(device=window.device)
        prep = self._prep_stream
        if wait_caller:
            entry_ev = torch.cuda.Event()
            entry_ev.record(caller)
            stream.wait_event(entry_ev)
            prep.wait_event(entry_ev)

        is_dst = dist.get_rank() == self._forwarding_rank
        if not is_dst:
            pack_ev: torch.cuda.Event | None = None
            if window.entries:
                if self._send_buf is None or self._send_buf.numel() < window.total_bytes:
                    with torch.cuda.stream(caller):
                        self._send_buf = torch.empty(window.total_bytes, dtype=torch.uint8, device=window.device)
                        alloc_ev = torch.cuda.Event()
                        alloc_ev.record(caller)
                    self._send_buf.record_stream(prep)
                    self._send_buf.record_stream(stream)
                    prep.wait_event(alloc_ev)
                    stream.wait_event(alloc_ev)
                with torch.cuda.stream(prep):
                    dsts = [self._send_buf[e.offset : e.offset + e.nbytes] for e in window.entries]
                    srcs = [to_local(e.param.data).contiguous().view(-1).view(torch.uint8) for e in window.entries]
                    torch._foreach_copy_(dsts, srcs, non_blocking=True)
                    pack_ev = torch.cuda.Event()
                    pack_ev.record(prep)
            with torch.cuda.stream(stream):
                if window.large_entries:
                    large_shards = [to_local(le.param.data) for le in window.large_entries]
                    gather_dim0_shards_to_rank(
                        large_shards,
                        None,
                        window.mesh_group,
                        window.mesh_size,
                        dst=self._forwarding_rank,
                    )
                if window.entries:
                    if pack_ev is not None:
                        stream.wait_event(pack_ev)
                    p2p_gather_flat_shards_to_rank(
                        self._send_buf,
                        window.total_bytes,
                        window.mesh_group,
                        window.mesh_size,
                        dst=self._forwarding_rank,
                        device=window.device,
                    )
                ready = torch.cuda.Event()
                ready.record(stream)
                window.ready_event = ready
            return

        receive = self._guard.reason is None
        dst_group_rank = dist.get_group_rank(window.mesh_group, self._forwarding_rank)
        large_targets: list[torch.Tensor] = []
        arena_buf: torch.Tensor | None = None
        if receive:
            fresh_allocs: list[torch.Tensor] = []

            def ensure_dst_buffers() -> None:
                nonlocal arena_buf
                with torch.cuda.stream(caller):
                    for le in window.large_entries:
                        key = (window_idx, le.order_index, le.full_shape, le.dtype)
                        buf = self._large_bufs.get(key)
                        if buf is None or buf.device != window.device:
                            buf = torch.empty(le.full_shape, dtype=le.dtype, device=window.device)
                            self._large_bufs[key] = buf
                            fresh_allocs.append(buf)
                        large_targets.append(buf)
                    if window.entries:
                        if (
                            self._arena_buf is None
                            or self._arena_buf.numel() < window.arena_bytes
                            or self._arena_buf.device != window.device
                        ):
                            self._arena_buf = torch.empty(window.arena_bytes, dtype=torch.uint8, device=window.device)
                            fresh_allocs.append(self._arena_buf)
                        arena_buf = self._arena_buf
                        for peer_rank in range(window.mesh_size):
                            if peer_rank == dst_group_rank:
                                continue
                            rbuf = self._recv_bufs.get(peer_rank)
                            if rbuf is None or rbuf.numel() < window.total_bytes or rbuf.device != window.device:
                                rbuf = torch.empty(window.total_bytes, dtype=torch.uint8, device=window.device)
                                self._recv_bufs[peer_rank] = rbuf
                                fresh_allocs.append(rbuf)
                    if fresh_allocs:
                        alloc_ev = torch.cuda.Event()
                        alloc_ev.record(caller)
                        for buf in fresh_allocs:
                            buf.record_stream(prep)
                            buf.record_stream(stream)
                        prep.wait_event(alloc_ev)
                        stream.wait_event(alloc_ev)

            self._guard.run(ensure_dst_buffers)
            if self._guard.reason is not None:
                receive = False
                large_targets.clear()
                arena_buf = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if receive:
            with torch.cuda.stream(prep):
                for le, target in zip(window.large_entries, large_targets, strict=True):
                    local_rows = le.local_shape[0]
                    own_slice = target[dst_group_rank * local_rows : (dst_group_rank + 1) * local_rows]
                    own_slice.copy_(to_local(le.param.data), non_blocking=True)
                if window.entries and arena_buf is not None:
                    r0 = dst_group_rank
                    r0_dsts = [
                        arena_buf[e.arena_offset + r0 * e.nbytes : e.arena_offset + (r0 + 1) * e.nbytes]
                        for e in window.entries
                    ]
                    r0_srcs = [to_local(e.param.data).contiguous().view(-1).view(torch.uint8) for e in window.entries]
                    torch._foreach_copy_(r0_dsts, r0_srcs, non_blocking=True)

        peer_received: dict[int, torch.Tensor] | None = None
        with torch.cuda.stream(stream):
            if window.large_entries:
                large_shards = [to_local(le.param.data) for le in window.large_entries]
                gather_dim0_shards_to_rank(
                    large_shards,
                    large_targets if receive else None,
                    window.mesh_group,
                    window.mesh_size,
                    dst=self._forwarding_rank,
                    receive=receive,
                )
            if window.entries:
                if receive:
                    peer_received = self._guard.run(
                        partial(
                            p2p_gather_flat_shards_to_rank,
                            None,
                            window.total_bytes,
                            window.mesh_group,
                            window.mesh_size,
                            dst=self._forwarding_rank,
                            device=window.device,
                            receive=True,
                            recv_bufs=self._recv_bufs,
                        )
                    )
                    if self._guard.reason is not None:
                        receive = False
                else:
                    p2p_gather_flat_shards_to_rank(
                        None,
                        window.total_bytes,
                        window.mesh_group,
                        window.mesh_size,
                        dst=self._forwarding_rank,
                        device=window.device,
                        receive=False,
                    )
            p2p_done_ev = torch.cuda.Event()
            p2p_done_ev.record(stream)

        if not receive:
            window.ready_event = p2p_done_ev
            return

        with torch.cuda.stream(prep):
            prep.wait_event(p2p_done_ev)
            if window.entries and arena_buf is not None and peer_received:
                for peer_rank, recv_buf in peer_received.items():
                    peer_dsts = [
                        arena_buf[e.arena_offset + peer_rank * e.nbytes : e.arena_offset + (peer_rank + 1) * e.nbytes]
                        for e in window.entries
                    ]
                    peer_srcs = [recv_buf[e.offset : e.offset + e.nbytes] for e in window.entries]
                    torch._foreach_copy_(peer_dsts, peer_srcs, non_blocking=True)
            large_pairs = zip(window.large_entries, large_targets, strict=True)
            window.large_ready = {le.order_index: target for le, target in large_pairs}
            window.arena_ready = arena_buf
            ready = torch.cuda.Event()
            ready.record(prep)
            window.ready_event = ready

    def issue_window(self, window_idx: int, *, wait_caller: bool) -> None:
        if not self._windows or window_idx >= len(self._windows):
            return
        window = self._windows[window_idx]
        if window.ready_event is not None:
            return
        if window.large_device and self._stream is not None:
            self._issue_large_device_window(window_idx, window, wait_caller=wait_caller)
            return
        stream = self._stream
        caller = torch.cuda.current_stream(window.device)
        ctx = torch.cuda.stream(stream) if stream is not None else None
        if stream is not None and wait_caller:
            entry_ev = torch.cuda.Event()
            entry_ev.record(caller)
            stream.wait_event(entry_ev)

        is_dst = dist.get_rank() == self._forwarding_rank
        with ctx if ctx is not None else contextlib.nullcontext():
            if not is_dst:
                if self._send_buf is None or self._send_buf.numel() < window.total_bytes:
                    self._send_buf = torch.empty(window.total_bytes, dtype=torch.uint8, device=window.device)
                dsts = [self._send_buf[e.offset : e.offset + e.nbytes] for e in window.entries]
                srcs = [to_local(e.param.data).contiguous().view(-1).view(torch.uint8) for e in window.entries]
                torch._foreach_copy_(dsts, srcs, non_blocking=True)
                p2p_gather_flat_shards_to_rank(
                    self._send_buf,
                    window.total_bytes,
                    window.mesh_group,
                    window.mesh_size,
                    dst=self._forwarding_rank,
                    device=window.device,
                )
            else:
                receive = self._guard.reason is None
                if receive:
                    window.received = self._guard.run(
                        partial(
                            p2p_gather_flat_shards_to_rank,
                            None,
                            window.total_bytes,
                            window.mesh_group,
                            window.mesh_size,
                            dst=self._forwarding_rank,
                            device=window.device,
                            receive=True,
                            recv_bufs=self._recv_bufs,
                        )
                    )
                else:
                    p2p_gather_flat_shards_to_rank(
                        None,
                        window.total_bytes,
                        window.mesh_group,
                        window.mesh_size,
                        dst=self._forwarding_rank,
                        device=window.device,
                        receive=False,
                    )
            ready = torch.cuda.Event()
            ready.record(stream if stream is not None else caller)
            window.ready_event = ready

    def issue_first_window(self, *, wait_caller: bool = False) -> None:
        self.issue_window(0, wait_caller=wait_caller)

    def issue_all_windows(self, *, wait_caller: bool = True) -> None:
        for idx in range(len(self._windows)):
            self.issue_window(idx, wait_caller=wait_caller and idx == 0)

    def _materialize_window_tensors(self, window: _DenseBatchWindow) -> list[tuple[str, torch.Tensor, bool]]:
        caller = torch.cuda.current_stream(window.device)
        if window.ready_event is not None:
            caller.wait_event(window.ready_event)
        if window.large_device and (window.large_ready is not None or window.arena_ready is not None):
            ordered: list[tuple[int, str, torch.Tensor, bool]] = []
            if window.large_ready:
                for buf in window.large_ready.values():
                    buf.record_stream(caller)
                for le in window.large_entries:
                    ordered.append((le.order_index, le.name, window.large_ready[le.order_index], True))
            if window.arena_ready is not None and window.entries:
                arena = window.arena_ready
                arena.record_stream(caller)
                for se in window.entries:
                    view = arena[se.arena_offset : se.arena_offset + se.full_nbytes].view(se.dtype).view(se.full_shape)
                    ordered.append((se.order_index, se.name, view, True))
            ordered.sort(key=lambda item: item[0])
            window.received = None
            window.large_ready = None
            window.arena_ready = None
            return [(name, tensor, is_owned) for _, name, tensor, is_owned in ordered]

        if not window.received:
            window.received = None
            return []
        for buf in window.received.values():
            buf.record_stream(caller)
        dst_group_rank = dist.get_group_rank(window.mesh_group, self._forwarding_rank)
        out: list[tuple[str, torch.Tensor, bool]] = []
        for entry in window.entries:
            local_t = to_local(entry.param.data)
            parts: list[torch.Tensor] = []
            for r in range(window.mesh_size):
                if r == dst_group_rank:
                    parts.append(local_t)
                else:
                    raw = window.received[r][entry.offset : entry.offset + entry.nbytes]
                    parts.append(raw.view(entry.dtype).view(entry.local_shape))
            out.append((entry.name, torch.cat(parts, dim=0), True))
        window.received = None
        return out

    def collect_ready_tensors(self, *, wait_caller_first: bool = False) -> list[tuple[str, torch.Tensor, bool]]:
        if not self._windows or self._emitted:
            return []
        self._emitted = True
        is_dst = dist.get_rank() == self._forwarding_rank
        results: list[tuple[str, torch.Tensor, bool]] = []
        for idx, window in enumerate(self._windows):
            self.issue_window(idx, wait_caller=wait_caller_first and idx == 0)
            if is_dst:
                results.extend(self._materialize_window_tensors(window))
            elif window.ready_event is not None:
                torch.cuda.current_stream(window.device).wait_event(window.ready_event)
        return results

    def send_windows(self, forwarder: _HubForwarder | None, *, wait_caller_first: bool) -> None:
        if not self._windows or self._emitted:
            return
        self._emitted = True
        is_dst = dist.get_rank() == self._forwarding_rank
        try:
            for idx, window in enumerate(self._windows):
                self.issue_window(idx, wait_caller=wait_caller_first and idx == 0)
                if is_dst and forwarder is not None:
                    for name, full_tensor, is_owned in self._materialize_window_tensors(window):
                        if is_owned:
                            forwarder.mark_owned(full_tensor)
                        forwarder.send(name, full_tensor)
                elif window.ready_event is not None:
                    torch.cuda.current_stream(window.device).wait_event(window.ready_event)
        finally:
            if not self._persistent:
                self.clear()

    def finish_sync(self) -> None:
        for window in self._windows:
            window.received = None
            window.large_ready = None
            window.arena_ready = None
            window.ready_event = None
        if not self._persistent:
            self.clear()

    def clear(self) -> None:
        for stream in (self._stream, self._prep_stream):
            if stream is None:
                continue
            if self._send_buf is not None and self._send_buf.is_cuda:
                self._send_buf.record_stream(stream)
            for buf in self._recv_bufs.values():
                if buf.is_cuda:
                    buf.record_stream(stream)
            for buf in self._large_bufs.values():
                if buf.is_cuda:
                    buf.record_stream(stream)
            if self._arena_buf is not None and self._arena_buf.is_cuda:
                self._arena_buf.record_stream(stream)
        self._send_buf = None
        self._recv_bufs.clear()
        self._large_bufs.clear()
        self._arena_buf = None
        self._windows.clear()
        self._cleared = True


def _send_dense_weights(
    model: torch.nn.Module,
    ep_layers: dict[str, EPMoELayerBase],
    forwarder: _HubForwarder | None,
    folds: LoraFolds,
    *,
    plan: _WeightPushPlan | None = None,
    batched_dense: _BatchedDenseGather | None = None,
    pre_emitted_ids: set[int] | None = None,
    live_params_immutable: bool = False,
    wait_caller_first: bool = True,
) -> None:
    """COLLECTIVE. One ``full_tensor()`` over FSDP2 DP and TP, the hand-sliced TP shards through their own drain;
    refuses a PEFT fold target the push did not send."""
    folded: set[int] = set()
    skip_ids = set(batched_dense.batched_ids) if batched_dense is not None else set()
    if pre_emitted_ids:
        skip_ids |= pre_emitted_ids
    if batched_dense is not None and not batched_dense.is_emitted:
        ready_dense = batched_dense.collect_ready_tensors(wait_caller_first=wait_caller_first)
        if forwarder is not None:
            for item_name, item_tensor, item_owned in ready_dense:
                if item_owned:
                    forwarder.mark_owned(item_tensor)
                forwarder.send(item_name, item_tensor)

    dense_iter = plan.dense_params if plan is not None else _dense_params(model, ep_layers)
    # Stream gather→send→drop (a dict = full dense copy/rank: OOM at 70B+); param order keeps collectives in step.
    for name, param in dense_iter:
        param_id = id(param)
        if param_id in skip_ids:
            continue
        is_folded = param_id in folds
        if is_folded:
            folded.add(param_id)
        is_dtensor = isinstance(param.data, DTensor)
        data = materialize_dtensor(lora_folded_data(param, folds))
        if forwarder is not None:
            elide_copy = (
                live_params_immutable and not is_folded and not is_dtensor and data.is_cuda and data.is_contiguous()
            )
            if elide_copy:
                forwarder.mark_owned(data)
            forwarder.send(name, data)
        # Dropped before the next gather, so two full tensors are never alive at once.
        del data
    _reject_unpushed_folds(model, folds, folded)

    for name, full_tensor in iter_hand_sliced_full(model):
        if forwarder is not None:
            forwarder.send(name, full_tensor)
    if forwarder is not None:
        forwarder.flush()


def gather_and_send_weights(
    model: torch.nn.Module,
    sender: WeightSyncSender | None,
    *,
    fold_adapters: bool = True,
    precision: RolloutWeightPrecision = "bf16",
    _guard: DeferredRankFailure | None = None,
    _live_params_immutable: bool = False,
) -> None:
    """COLLECTIVE. A send can fail on the forwarding rank alone, so each runs under a deferred failure: a rank raising
    mid-loop would leave every peer blocked in the next gather until the watchdog fires. The caller closes the
    update. ``fold_adapters=False`` sends the frozen base alone, for an engine that serves the adapters apart.
    ``precision="fp8_block"`` quantizes the selected weights after the adapters are folded."""
    # Read the shards the optimizer steps, not the unsharded copies a forward can leave registered.
    reshard_fsdp2_modules(model)
    guard = _guard if _guard is not None else DeferredRankFailure("weight-sync push to the rollout engine")
    plan = _resolve_weight_push_plan(model)
    if sender is not None:
        scope_co_load = getattr(sender, "scope_co_load_groups", None)
        if scope_co_load is not None:
            guard.run(partial(scope_co_load, plan.module_names))
    ep_layers = plan.ep_layers
    fp8_plan = Fp8RolloutPlan.for_config(plan.base_model.config) if precision == "fp8_block" else None
    make_forwarder = partial(_HubForwarder, sender, model, ep_layers, plan.peft_prefix, guard, fp8_plan, plan)
    forwarder = guard.run(make_forwarder) if sender else None
    if forwarder is not None:
        begin_open = getattr(sender, "begin_open_update", None)
        if begin_open is not None:
            guard.run(begin_open)
    # Out of place, not PEFT's merge/unmerge, whose bf16 unmerge misses the frozen base by a rounding step.
    folds = lora_fold_targets(model) if fold_adapters else {}
    device = current_device()
    persistent_state = _resolve_persistent_sync_state(model, device, sender)
    if not (plan.conversions and folds):
        if persistent_state is not None:
            batched_dense = persistent_state.resolve_batched_dense(plan, folds, guard, FORWARDING_RANK)
        else:
            batched_dense = _BatchedDenseGather(plan.dense_params, folds, guard, FORWARDING_RANK)
    else:
        batched_dense = None

    ep_has_layers = bool(ep_layers)
    early_dense = batched_dense is not None and ep_has_layers and batched_dense.is_large_device
    interleave_dense = (
        early_dense
        and forwarder is not None
        and not is_budget_pinned()
        and not plan.conversions
        and fp8_plan is None
        and _sender_uses_vllm_interleaved_schedule(sender)
    )
    pre_emitted_ids: set[int] = set()
    deferred_large_dense: list[tuple[str, torch.Tensor, bool]] = []
    dense_slabs: list[list[tuple[str, torch.Tensor, bool]]] = []
    trailing_small_dense: list[tuple[str, torch.Tensor, bool]] = []
    next_large_idx = 0
    next_slab_idx = 0

    def emit_dense_items(items: list[tuple[str, torch.Tensor, bool]]) -> None:
        assert forwarder is not None
        for item_name, item_tensor, item_owned in items:
            if item_owned:
                forwarder.mark_owned(item_tensor)
            forwarder.send(item_name, item_tensor)

    def prepare_interleaved_chunk0() -> None:
        nonlocal deferred_large_dense, dense_slabs, trailing_small_dense, next_slab_idx
        assert batched_dense is not None and forwarder is not None
        ready_items = batched_dense.collect_ready_tensors(wait_caller_first=False)
        batched_ids = batched_dense.batched_ids
        for name, param in plan.dense_params:
            param_id = id(param)
            if param_id in batched_ids or param_id in folds or isinstance(param.data, DTensor):
                continue
            pre_emitted_ids.add(param_id)
            data = param.data
            elide_copy = _live_params_immutable and data.is_cuda and data.is_contiguous()
            ready_items.append((name, data, elide_copy))
        chunk0_large, deferred_large_dense, dense_slabs, trailing_small_dense = _partition_interleaved_dense(
            ready_items,
        )
        emit_dense_items(chunk0_large)
        if dense_slabs:
            emit_dense_items(dense_slabs[0])
            next_slab_idx = 1

    def maybe_emit_next_chunk_dense() -> None:
        nonlocal next_large_idx, next_slab_idx
        flushed = int(getattr(sender, "chunks_flushed", 0))
        while next_large_idx < len(deferred_large_dense) and next_large_idx < flushed:
            emit_dense_items([deferred_large_dense[next_large_idx]])
            next_large_idx += 1
        while next_slab_idx < len(dense_slabs) and next_slab_idx <= flushed:
            emit_dense_items(dense_slabs[next_slab_idx])
            next_slab_idx += 1

    def before_ep_layer_send(layer_bytes: int) -> None:
        flush_fn = getattr(sender, "flush_chunk", None)
        buffered = getattr(sender, "buffered_bytes", None)
        if flush_fn is None or not isinstance(buffered, int) or buffered <= 0:
            return
        flushed = int(getattr(sender, "chunks_flushed", 0))
        budget = LARGE_DEVICE_FIRST_CHUNK_BYTES if flushed == 0 else LARGE_DEVICE_STEADY_CHUNK_BYTES
        if layer_bytes <= budget and buffered + layer_bytes > budget:
            guard.run(flush_fn)
            maybe_emit_next_chunk_dense()

    def emit_remaining_interleaved_dense() -> None:
        nonlocal next_large_idx, next_slab_idx
        while next_slab_idx < len(dense_slabs):
            emit_dense_items(dense_slabs[next_slab_idx])
            next_slab_idx += 1
        if next_large_idx < len(deferred_large_dense):
            emit_dense_items(deferred_large_dense[next_large_idx:])
            next_large_idx = len(deferred_large_dense)
        emit_dense_items(trailing_small_dense)

    try:
        if early_dense and batched_dense is not None:
            batched_dense.issue_all_windows(wait_caller=True)
        late_dense_cb: Callable[[], None] | None = None
        if batched_dense is not None and ep_has_layers and not early_dense:
            late_dense_cb = partial(batched_dense.issue_first_window, wait_caller=True)
        _send_ep_expert_weights(
            ep_layers,
            forwarder,
            guard,
            stager=_sender_chunk_stager(sender),
            persistent_state=persistent_state,
            on_all_ep_issued=late_dense_cb,
            on_before_first_ep_send=prepare_interleaved_chunk0 if interleave_dense else None,
            on_before_ep_layer=before_ep_layer_send if interleave_dense else None,
            on_after_ep_layer=maybe_emit_next_chunk_dense if interleave_dense else None,
            on_after_all_ep_sent=emit_remaining_interleaved_dense if interleave_dense else None,
        )
        _send_engine_loaded_buffers(ep_layers, forwarder, getattr(plan.base_model, "config", None))
        _send_dense_weights(
            model,
            ep_layers,
            forwarder,
            folds,
            plan=plan,
            batched_dense=batched_dense,
            pre_emitted_ids=pre_emitted_ids if interleave_dense else None,
            live_params_immutable=_live_params_immutable,
            wait_caller_first=not ep_has_layers and not early_dense,
        )
    finally:
        if batched_dense is not None:
            batched_dense.finish_sync()
    if _guard is None:
        guard.reject()


def _finish_and_close(sender: WeightSyncSender, model: torch.nn.Module) -> None:
    """Send the tail chunk and close the engine's update, aborting it if that raises before the close."""
    try:
        sender.finish_weight_update()
    except BaseException:
        sender.abort_weight_update()
        _clear_persistent_sync_state(model)
        raise


def _reject_missing_client() -> None:
    raise RuntimeError(
        "The weight-sync push reached its forwarding rank with no engine client: the gather would run and "
        "send nothing, leaving the engine serving the old weights. The client must be formed before a push "
        "(the environmental trainer's _form_weight_sync_group; online GRPO's TRL vllm_client)."
    )


def sync_weights_to_client(
    model: torch.nn.Module,
    client: WeightSyncSender | None,
    is_main: bool,
    is_tp_main: bool,
    *,
    fold_adapters: bool = True,
    precision: RolloutWeightPrecision = "bf16",
    _defer_reject: bool = False,
) -> None:
    """COLLECTIVE. Only the forwarding rank (global main, TP rank 0) sends; its missing ``client`` is refused on every
    rank at the close's verdict."""
    forwarding = is_main and is_tp_main
    sender = client if forwarding else None
    flush = DeferredRankFailure("weight-sync flush to the rollout engine")
    if forwarding and client is None:
        flush.run(_reject_missing_client)
    try:
        if sender is not None:
            begin_open = getattr(sender, "begin_open_update", None)
            if begin_open is not None:
                flush.run(begin_open)
        gather_and_send_weights(
            model,
            sender,
            fold_adapters=fold_adapters,
            precision=precision,
            _guard=flush,
            _live_params_immutable=True,
        )
    except BaseException:
        # The push opened an update before reshard or mid-gather, which only the forwarding rank can close.
        if sender is not None:
            sender.abort_weight_update()
        _clear_persistent_sync_state(model)
        raise
    if flush.reason is not None:
        if sender is not None:
            sender.abort_weight_update()
        _clear_persistent_sync_state(model)
    # After every gather, so no peer waits in a collective, but a peer must not roll out against a paused engine.
    if sender is not None:
        flush.run(partial(_finish_and_close, sender, model))
    if _defer_reject:
        if flush.reason is not None:
            raise RuntimeError(flush.reason)
    else:
        flush.reject()


def sync_trainer_weights(
    trainer,
    client: WeightSyncSender | None,
    *,
    fold_adapters: bool = True,
    precision: RolloutWeightPrecision = "bf16",
) -> None:
    """COLLECTIVE. ``client`` is the caller's handle on the main process."""
    model = unwrap_framework_wrappers(trainer.model)
    config = trainer.parallelism_config
    is_main = trainer.accelerator.is_main_process
    is_tp_main = (trainer._get_tp_rank() == 0) if config.is_tp_mode else True

    log_memory = env_flag("HALO_WEIGHT_SYNC_MEM_LOG")
    if log_memory:
        log_cuda_memory("weight-sync pre")

    # Every rank waits for the push to land, and a raise must not skip the barrier the peers block in.
    with barrier_on_exit(f"Weight sync at step {trainer.state.global_step}"):
        sync_weights_to_client(
            model,
            client,
            is_main,
            is_tp_main,
            fold_adapters=fold_adapters,
            precision=precision,
            _defer_reject=True,
        )

    if log_memory:
        log_cuda_memory("weight-sync post")

    logger.debug(
        f"Synced distributed weights to the rollout engine at step {trainer.state.global_step} "
        f"(ep={config.has_ep_group}, tp={config.is_tp_mode}, "
        f"expert_tp={config.is_expert_tp_mode}, peft={is_peft_model(model)})"
    )
