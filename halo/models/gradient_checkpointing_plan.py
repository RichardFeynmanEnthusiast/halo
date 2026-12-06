"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pyarrow.compute as pc
import torch
from datasets import Dataset
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.gradient_checkpointing import (
    declares_non_reentrant,
    make_sac_context_fn,
    wrap_checkpoint_func_with_sac,
)
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    uniform_row_length: int | None = None
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION
    layer_counts: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class SacLayerSpec:
    """Per-layer geometry for frozen-base LoRA two-tier selective activation checkpointing."""

    num_layers: int
    hidden_size: int
    intermediate_size: int
    tier1_output_elems_per_tok: int
    tier2_only_output_elems_per_tok: int
    min_weight_dim: int = 64


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows and ctx.uniform_row_length is None:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT requires packing or pre-tokenized rows of one length)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    return reasons


def uniform_pretokenized_row_length(dataset) -> int | None:
    """One positive input-id length across the whole Arrow split, including any selected row indices."""
    if not isinstance(dataset, Dataset) or not len(dataset) or "input_ids" not in dataset.column_names:
        return None
    min_len = max_len = None
    for batch in dataset.select_columns(["input_ids"]).with_format("arrow").iter(batch_size=4096):
        lengths = pc.list_value_length(batch.column("input_ids"))
        if lengths.null_count:
            return None
        limits = pc.min_max(lengths).as_py()
        min_len = limits["min"] if min_len is None else min(min_len, limits["min"])
        max_len = limits["max"] if max_len is None else max(max_len, limits["max"])
        if min_len != max_len:
            return None
    return min_len or None


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def predict_peak(step: StepMemory, num_layers: int, every_n_layers: int) -> int:
    """A layer that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more through the
    forward and the backward, and with no layer checkpointed the backward loses its recompute; the optimizer phase,
    after the activations are freed, is the same under every policy."""
    checkpointed = checkpointed_layer_count(num_layers, every_n_layers)
    extra = (num_layers - checkpointed) * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(step: StepMemory, num_layers: int, budget_bytes: int, floor_index: int = 0) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers)[floor_index:]:
        predicted = predict_peak(step, num_layers, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if (
        record is None
        or record.finished
        or record.layer_counts is not None
        or fingerprint_mismatches(record.fingerprint, fingerprint)
    ):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def _checkpoint_func_of(layer: GradientCheckpointingLayer):
    return getattr(layer, "_halo_base_checkpoint_func", getattr(layer, "_gradient_checkpointing_func", None))


def resolve_sac_layer_spec(model: torch.nn.Module, *, min_weight_dim: int = 64) -> SacLayerSpec | None:
    """Return :class:`SacLayerSpec` for non-reentrant frozen-base LoRA decoder layers, else ``None``."""
    layers = plan_layers(model)
    if not layers or not all(declares_non_reentrant(_checkpoint_func_of(layer)) for layer in layers):
        return None
    base = base_transformers_model(model)
    config = getattr(base, "config", None)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    hidden_size = getattr(text_config, "hidden_size", None)
    intermediate_size = getattr(text_config, "intermediate_size", None)
    num_heads = getattr(text_config, "num_attention_heads", None)
    if not (hidden_size and intermediate_size and num_heads):
        return None
    head_dim = getattr(text_config, "head_dim", None) or (hidden_size // num_heads)
    if not any(param.requires_grad for param in layers[0].parameters()):
        return None
    if any(
        isinstance(mod, torch.nn.Linear) and min(mod.weight.shape) > min_weight_dim and mod.weight.requires_grad
        for layer in layers
        for mod in layer.modules()
    ):
        return None
    mlp_expansion = intermediate_size > hidden_size
    tier1_base_elems = tier2_only_elems = 0
    for mod in layers[0].modules():
        if (
            isinstance(mod, torch.nn.Linear)
            and min(mod.weight.shape) > min_weight_dim
            and not mod.weight.requires_grad
        ):
            if mod.out_features < intermediate_size if mlp_expansion else mod.out_features <= hidden_size:
                tier1_base_elems += mod.out_features
            else:
                tier2_only_elems += mod.out_features
    if tier1_base_elems == 0:
        return None
    attn_elems = num_heads * head_dim + 2 * num_heads
    return SacLayerSpec(
        num_layers=len(layers),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        tier1_output_elems_per_tok=tier1_base_elems + attn_elems,
        tier2_only_output_elems_per_tok=tier2_only_elems,
        min_weight_dim=min_weight_dim,
    )


def predict_sac_peak(step: StepMemory, spec: SacLayerSpec, counts: tuple[int, int, int, int]) -> int:
    """Predicted peak allocated bytes for ``counts = (uncheckpointed, tier2_sac, tier1_sac, full_ckpt)`` ordered as
    ``[full_ckpt, tier1_sac, tier2_sac, uncheckpointed]`` so backward frees heavier layers LIFO first."""
    uncheckpointed, tier2_sac, tier1_sac, full_ckpt = counts
    extra_u = max(0, step.layer_recompute_bytes - step.layer_input_bytes)
    scale_t1 = spec.tier1_output_elems_per_tok / spec.hidden_size
    scale_t2 = (spec.tier1_output_elems_per_tok + spec.tier2_only_output_elems_per_tok) / spec.hidden_size
    extra_t1 = min(extra_u, int(1.05 * step.layer_input_bytes * scale_t1))
    extra_t2 = min(extra_u, max(extra_t1, int(1.05 * step.layer_input_bytes * scale_t2)))
    recomp_t1 = int(0.65 * step.layer_recompute_bytes)
    recomp_t2 = int(0.30 * step.layer_recompute_bytes)
    base_bwd = max(0, step.backward_peak - step.layer_recompute_bytes)
    head_phase = step.head_phase_peak + uncheckpointed * extra_u + tier2_sac * extra_t2 + tier1_sac * extra_t1
    bwd_u = (
        base_bwd + uncheckpointed * extra_u + tier2_sac * extra_t2 + tier1_sac * extra_t1 if uncheckpointed > 0 else 0
    )
    bwd_t2 = base_bwd + tier2_sac * extra_t2 + tier1_sac * extra_t1 + recomp_t2 if tier2_sac > 0 else 0
    bwd_t1 = base_bwd + tier1_sac * extra_t1 + recomp_t1 if tier1_sac > 0 else 0
    bwd_f = step.backward_peak if full_ckpt > 0 else 0
    return max(head_phase, bwd_u, bwd_t2, bwd_t1, bwd_f, step.peak)


def resolve_sac_layer_plan(
    step: StepMemory,
    spec: SacLayerSpec,
    budget_bytes: int,
    floor_counts: tuple[int, int, int, int] | None = None,
) -> tuple[tuple[int, int, int, int], int]:
    """Choose granular ``(uncheckpointed, tier2_sac, tier1_sac, full_ckpt)`` counts from ``0..num_layers`` fitting
    ``budget_bytes``, respecting an unfinished run's ``floor_counts``."""
    num_layers = spec.num_layers

    def allowed(counts: tuple[int, int, int, int]) -> bool:
        if floor_counts is None:
            return True
        if floor_counts[:3] == (0, 0, 0):
            return counts[:3] == (0, 0, 0)
        return counts[:3] < floor_counts[:3]

    best: tuple[int, int, int, int] = (0, 0, 0, num_layers)
    best_pred = predict_sac_peak(step, spec, best)

    for tier1 in range(1, num_layers + 1):
        cand = (0, 0, tier1, num_layers - tier1)
        if not allowed(cand):
            continue
        pred = predict_sac_peak(step, spec, cand)
        if pred <= budget_bytes:
            best, best_pred = cand, pred
        else:
            break

    if best[2] == num_layers:
        for tier2 in range(1, num_layers + 1):
            cand = (0, tier2, num_layers - tier2, 0)
            if not allowed(cand):
                continue
            pred = predict_sac_peak(step, spec, cand)
            if pred <= budget_bytes:
                best, best_pred = cand, pred
            else:
                break

    if best[1] == num_layers:
        for unckpt in range(1, num_layers + 1):
            cand = (unckpt, num_layers - unckpt, 0, 0)
            if not allowed(cand):
                continue
            pred = predict_sac_peak(step, spec, cand)
            if pred <= budget_bytes:
                best, best_pred = cand, pred
            else:
                break

    return best, best_pred


def apply_sac_layer_plan(
    model: torch.nn.Module, counts: tuple[int, int, int, int], spec: SacLayerSpec
) -> tuple[int, int, int, int]:
    """Assign ``[full_ckpt, tier1_sac, tier2_sac, uncheckpointed]`` across text decoder layers."""
    layers = plan_layers(model)
    uncheckpointed, tier2_sac, tier1_sac, full_ckpt = counts
    if not layers or uncheckpointed + tier2_sac + tier1_sac + full_ckpt != len(layers):
        raise RuntimeError(f"Expected {sum(counts)} text decoder layers on {type(model).__name__}, got {len(layers)}.")
    tier1_ctx = (
        make_sac_context_fn(
            1,
            hidden_size=spec.hidden_size,
            intermediate_size=spec.intermediate_size,
            min_weight_dim=spec.min_weight_dim,
        )
        if tier1_sac > 0
        else None
    )
    tier2_ctx = (
        make_sac_context_fn(
            2,
            hidden_size=spec.hidden_size,
            intermediate_size=spec.intermediate_size,
            min_weight_dim=spec.min_weight_dim,
        )
        if tier2_sac > 0
        else None
    )
    for index, layer in enumerate(layers):
        base_func = getattr(layer, "_halo_base_checkpoint_func", layer._gradient_checkpointing_func)
        layer._halo_base_checkpoint_func = base_func
        if index < full_ckpt:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = base_func
        elif index < full_ckpt + tier1_sac:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = wrap_checkpoint_func_with_sac(base_func, tier1_ctx)
        elif index < full_ckpt + tier1_sac + tier2_sac:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = wrap_checkpoint_func_with_sac(base_func, tier2_ctx)
        else:
            layer.gradient_checkpointing = False
            layer._gradient_checkpointing_func = base_func
    return counts


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0
    return sum(layer.gradient_checkpointing for layer in layers)
