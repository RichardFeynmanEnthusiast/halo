#!/usr/bin/env python
"""Two-tier selective activation checkpointing and granular K-of-N layer planning."""

import copy
import functools
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    MemoryReader,
    restore_sac_floor_counts,
    save_gradient_checkpointing_plan,
)
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.models.gradient_checkpointing import (
    declares_non_reentrant,
    in_backward_pass,
    make_sac_context_fn,
    wrap_checkpoint_func_with_sac,
)
from halo.models.gradient_checkpointing_plan import (
    CHECKPOINTING_OFF,
    DENSE_BUDGET_FRACTION,
    GradientCheckpointingPlan,
    PlanContext,
    SacLayerSpec,
    StepMemory,
    apply_sac_layer_plan,
    plan_budget_bytes,
    predict_sac_peak,
    resolve_sac_layer_plan,
    resolve_sac_layer_spec,
)


class _LoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, *, r: int = 8, dropout: float = 0.05):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.base.weight.requires_grad_(False)
        self.lora_dropout = nn.Dropout(dropout)
        self.lora_a = nn.Linear(in_features, r, bias=False)
        self.lora_b = nn.Linear(r, out_features, bias=False)
        nn.init.normal_(self.lora_b.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(self.lora_dropout(x)))


class _DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, hidden: int = 128, intermediate: int = 256, heads: int = 4, kv_heads: int = 2, r: int = 8):
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // heads
        self.q_proj = _LoRALinear(hidden, hidden, r=r)
        self.k_proj = _LoRALinear(hidden, kv_heads * self.head_dim, r=r)
        self.v_proj = _LoRALinear(hidden, kv_heads * self.head_dim, r=r)
        self.attn_gate = nn.Linear(hidden, hidden, bias=False)
        self.attn_gate.weight.requires_grad_(False)
        self.o_proj = _LoRALinear(hidden, hidden, r=r)
        self.mlp_gate = _LoRALinear(hidden, intermediate, r=r)
        self.mlp_up = _LoRALinear(hidden, intermediate, r=r)
        self.mlp_down = _LoRALinear(intermediate, hidden, r=r)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(batch, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(batch, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        k = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
        v = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).reshape(batch, seq, self.hidden) * torch.sigmoid(self.attn_gate(hidden_states))
        hidden_states = hidden_states + self.o_proj(attn)
        mlp_out = F.silu(self.mlp_gate(hidden_states)) * self.mlp_up(hidden_states)
        return hidden_states + self.mlp_down(mlp_out)


class _DecoderModel(nn.Module):
    def __init__(self, num_layers: int = 4, hidden: int = 128, intermediate: int = 256):
        super().__init__()
        self.config = SimpleNamespace(
            get_text_config=lambda: SimpleNamespace(
                hidden_size=hidden,
                intermediate_size=intermediate,
                num_attention_heads=4,
                head_dim=hidden // 4,
            )
        )
        self.model = SimpleNamespace()
        self.layers = nn.ModuleList(
            [_DecoderLayer(hidden=hidden, intermediate=intermediate) for _ in range(num_layers)]
        )
        self.model.layers = self.layers

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class _RecomputeOpCounter(TorchDispatchMode):
    def __init__(self, min_dim: int = 16):
        super().__init__()
        self.min_dim = min_dim
        self.frozen_mm = []
        self.trainable_mm = 0
        self.sdpa = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if in_backward_pass() and torch.is_grad_enabled():
            packet = getattr(func, "_overloadpacket", None)
            name = getattr(packet, "_qualified_op_name", "") or str(func)
            if name.startswith("aten::_scaled_dot_product_") and "backward" not in name:
                self.sdpa += 1
            elif func is torch.ops.aten.mm.default:
                weight = args[1]
                if not weight.requires_grad and min(weight.shape) > self.min_dim:
                    self.frozen_mm.append(weight.shape[-1])
                elif weight.requires_grad:
                    self.trainable_mm += 1
        return func(*args, **(kwargs or {}))


def _enable_non_reentrant(model: _DecoderModel) -> None:
    base_ckpt = functools.partial(checkpoint, use_reentrant=False)
    for layer in model.layers:
        layer._gradient_checkpointing_func = base_ckpt
        layer.gradient_checkpointing = True


def test_sac_tiers_keep_dropout_gradient_parity_and_skip_frozen_gemm_and_sdpa_recompute():
    torch.manual_seed(7)
    base_model = _DecoderModel(num_layers=1, hidden=128, intermediate=256).train()
    x_ref = torch.randn(2, 16, 128, requires_grad=True)

    ref = copy.deepcopy(base_model)
    torch.manual_seed(99)
    ref_loss = ref(x_ref).sum()
    ref_loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in ref.named_parameters() if p.requires_grad}

    for tier, expected_recomputed_outs in ((1, [256, 256]), (2, [])):
        model = copy.deepcopy(base_model)
        _enable_non_reentrant(model)
        layer = model.layers[0]
        ctx_fn = make_sac_context_fn(tier, hidden_size=128, intermediate_size=256, min_weight_dim=16)
        layer._gradient_checkpointing_func = wrap_checkpoint_func_with_sac(layer._gradient_checkpointing_func, ctx_fn)
        assert declares_non_reentrant(layer._gradient_checkpointing_func)

        x = x_ref.detach().clone().requires_grad_(True)
        torch.manual_seed(99)
        counter = _RecomputeOpCounter(min_dim=16)
        with counter:
            loss = model(x).sum()
            loss.backward()

        assert torch.equal(loss, ref_loss)
        torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
        for name, expected_grad in ref_grads.items():
            torch.testing.assert_close(
                dict(model.named_parameters())[name].grad, expected_grad, atol=1e-6, rtol=1e-6
            )
        assert counter.frozen_mm == expected_recomputed_outs
        assert counter.sdpa == 0
        assert counter.trainable_mm > 0


def test_sac_rejects_reentrant_checkpoint_func():
    reentrant_fn = functools.partial(checkpoint, use_reentrant=True)
    ctx_fn = make_sac_context_fn(1, hidden_size=128, intermediate_size=256, min_weight_dim=16)
    with pytest.raises(ValueError, match="use_reentrant=False"):
        wrap_checkpoint_func_with_sac(reentrant_fn, ctx_fn)


def test_resolve_sac_layer_spec_gates_and_mixed_mode_parity():
    torch.manual_seed(11)
    model = _DecoderModel(num_layers=4, hidden=128, intermediate=256).train()
    _enable_non_reentrant(model)

    spec = resolve_sac_layer_spec(model, min_weight_dim=16)
    assert spec is not None
    assert spec.num_layers == 4
    # 6 projections <= 128 (q, k, v, attn_gate, o, mlp_down -> 128+64+64+128+128+128=640) + attn (128+8) = 776
    assert spec.tier1_output_elems_per_tok == 776
    # mlp_gate + mlp_up = 256 + 256 = 512
    assert spec.tier2_only_output_elems_per_tok == 512

    # Full fine-tuning (large trainable weight) and reentrant checkpointing must both return None.
    full_ft = copy.deepcopy(model)
    full_ft.layers[0].q_proj.base.weight.requires_grad_(True)
    assert resolve_sac_layer_spec(full_ft, min_weight_dim=16) is None

    reentrant = copy.deepcopy(model)
    for layer in reentrant.layers:
        layer._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=True)
    assert resolve_sac_layer_spec(reentrant, min_weight_dim=16) is None

    # Mixed [full, tier1, tier2, uncheckpointed] across 4 layers preserves exact gradients.
    x_ref = torch.randn(2, 16, 128, requires_grad=True)
    ref = copy.deepcopy(model)
    for layer in ref.layers:
        layer.gradient_checkpointing = False
    torch.manual_seed(55)
    ref_loss = ref(x_ref).sum()
    ref_loss.backward()

    apply_sac_layer_plan(model, (1, 1, 1, 1), spec)
    assert [layer.gradient_checkpointing for layer in model.layers] == [True, True, True, False]
    x = x_ref.detach().clone().requires_grad_(True)
    torch.manual_seed(55)
    loss = model(x).sum()
    loss.backward()
    assert torch.equal(loss, ref_loss)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-6, rtol=1e-6)


def test_granular_k_of_52_planner_across_1k_to_32k_and_floor_ratchet():
    gib = 2**30
    kib = 1024
    hidden = 6656
    intermediate = 19968
    num_layers = 52
    spec = SacLayerSpec(
        num_layers=num_layers,
        hidden_size=hidden,
        intermediate_size=intermediate,
        tier1_output_elems_per_tok=4096 + 256 + 256 + 4096 + 6656 + 6656 + 4096 + 64,
        tier2_only_output_elems_per_tok=intermediate * 2,
    )
    h200_total = int(139.7 * gib)
    static_bytes = int(54.5 * gib)

    def make_step(tokens: int) -> tuple[StepMemory, int]:
        layer_input = tokens * hidden * 2
        layer_recompute = tokens * 348 * kib
        head_phase = static_bytes + num_layers * layer_input + tokens * 130 * kib
        bwd_peak = head_phase + layer_recompute
        step = StepMemory(
            peak=bwd_peak,
            head_phase_peak=head_phase,
            backward_peak=bwd_peak,
            layer_recompute_bytes=layer_recompute,
            layer_input_bytes=layer_input,
            reserved_peak=int(bwd_peak * 1.015),
            non_torch_bytes=int(1.5 * gib),
        )
        return step, plan_budget_bytes(step, h200_total, ep_group_size=1)

    for tokens in (1024, 2048):
        step, budget = make_step(tokens)
        counts, pred = resolve_sac_layer_plan(step, spec, budget)
        assert counts == (52, 0, 0, 0)
        assert pred <= budget

    step_4k, budget_4k = make_step(4096)
    counts_4k, pred_4k = resolve_sac_layer_plan(step_4k, spec, budget_4k)
    assert 30 <= counts_4k[0] < 52 and counts_4k[0] + counts_4k[1] == 52 and counts_4k[3] == 0
    assert pred_4k <= budget_4k

    step_8k, budget_8k = make_step(8192)
    counts_8k, pred_8k = resolve_sac_layer_plan(step_8k, spec, budget_8k)
    assert counts_8k[0] == 0 and counts_8k[1] >= 48 and counts_8k[1] + counts_8k[2] == 52 and counts_8k[3] == 0
    assert pred_8k <= budget_8k

    step_16k, budget_16k = make_step(16384)
    counts_16k, pred_16k = resolve_sac_layer_plan(step_16k, spec, budget_16k)
    assert counts_16k[0] == 0 and counts_16k[1] + counts_16k[2] == 52 and counts_16k[3] == 0
    assert pred_16k <= budget_16k

    step_20k, budget_20k = make_step(20480)
    counts_20k, pred_20k = resolve_sac_layer_plan(step_20k, spec, budget_20k)
    assert counts_20k[0] == 0 and counts_20k[1] == 0 and counts_20k[2] >= 35 and sum(counts_20k) == 52
    assert pred_20k <= budget_20k

    step_32k, budget_32k = make_step(32768)
    counts_32k, pred_32k = resolve_sac_layer_plan(step_32k, spec, budget_32k)
    assert counts_32k[0] == 0 and counts_32k[1] == 0 and 10 <= counts_32k[2] <= 25 and counts_32k[3] > 25
    assert pred_32k <= budget_32k

    # OOM floor ratchet steps down monotonically one layer at a time.
    step_1k, budget_1k = make_step(1024)
    assert resolve_sac_layer_plan(step_1k, spec, budget_1k, floor_counts=(52, 0, 0, 0))[0] == (51, 1, 0, 0)
    assert resolve_sac_layer_plan(step_1k, spec, budget_1k, floor_counts=(0, 52, 0, 0))[0] == (0, 51, 1, 0)
    assert resolve_sac_layer_plan(step_1k, spec, budget_1k, floor_counts=(0, 0, 52, 0))[0] == (0, 0, 51, 1)
    assert resolve_sac_layer_plan(step_1k, spec, budget_1k, floor_counts=(0, 0, 0, 52))[0] == (0, 0, 0, 52)
    assert predict_sac_peak(step_8k, spec, counts_8k) == pred_8k


def test_callback_records_and_ratchets_sac_layer_counts(tmp_path):
    torch.manual_seed(3)
    model = _DecoderModel(num_layers=4, hidden=128, intermediate=256).train()
    _enable_non_reentrant(model)
    fingerprint = {"model_type": "muse_glimmer_text", "num_layers": 4}
    ctx = PlanContext(
        num_layers=4,
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        packed_rows=False,
        multimodal_rows=False,
        ep_group_size=1,
        looped_layers=False,
        uniform_row_length=16,
        fingerprint=fingerprint,
    )
    alloc_state = {"cur": 0, "peak": 0}

    def reader():
        return MemoryReader(
            lambda: alloc_state["cur"],
            lambda: alloc_state["peak"],
            lambda: alloc_state["peak"],
            lambda: alloc_state.update(peak=alloc_state["cur"]),
            lambda: 0,
        )

    out_dir = str(tmp_path)
    save_gradient_checkpointing_plan(
        out_dir,
        GradientCheckpointingPlan(
            every_n_layers=CHECKPOINTING_OFF, fingerprint=fingerprint, layer_counts=(4, 0, 0, 0)
        ),
    )
    floor = restore_sac_floor_counts(out_dir, fingerprint, 4)
    assert floor == (4, 0, 0, 0)

    cb = GradientCheckpointingPlanCallback(
        ctx, total_device_bytes=int(10**9 / DENSE_BUDGET_FRACTION), floor_counts=floor, reader=reader()
    )
    args = SimpleNamespace(output_dir=out_dir)
    state = SimpleNamespace(global_step=0)
    x = torch.randn(2, 16, 128, requires_grad=True)
    for step in range(2):
        state.global_step = step + 1
        cb.on_step_begin(args, state, None, model=model)
        alloc_state["cur"] = 1000
        alloc_state["peak"] = 2000
        model(x).sum().backward()
        cb.on_pre_optimizer_step(args, state, None)
        cb.on_step_end(args, state, None, model=model)

    assert cb.plan is not None
    assert cb.plan.layer_counts == (3, 1, 0, 0)
    saved = json.loads((tmp_path / RUN_PLAN_FILE).read_text())
    assert saved["layer_counts"] == [3, 1, 0, 0]
    assert not saved["finished"]
    cb.on_train_end(args, state, None)
    assert json.loads((tmp_path / RUN_PLAN_FILE).read_text())["finished"]
    assert restore_sac_floor_counts(out_dir, fingerprint, 4) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
