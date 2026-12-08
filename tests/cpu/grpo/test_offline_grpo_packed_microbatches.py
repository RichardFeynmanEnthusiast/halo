#!/usr/bin/env python
"""Offline GRPO's packed training scorer: flattened varlen forward and backward parity with the unpacked full-logits
path, eval-mode reference preservation, varlen marker emission, and construction-time eligibility gates."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels import head_logprobs
from halo.kernels.head_logprobs import LowRankDelta, _can_use_fused_head_logprobs, chunked_head_logprobs
from halo.models.gradient_checkpointing_plan import CHECKPOINTING_OFF, select_token_budget_checkpointing_policy
from halo.models.segment_markers import SegmentMarkers
from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16, _launch_tables
from halo.trainers.grpo.offline.offline_rules import can_pack_offline_rows
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_packed_rows
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.parallelism.mode_setup import ModeSetupMixin
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.repo import probe_findings

SEED = 23
PROMPT_LENS = (5, 2, 6, 3)
COMPLETION_LENS = (4, 5, 2, 3)


def _tiny_qwen3(attn_impl: str = "sdpa") -> Qwen3ForCausalLM:
    torch.manual_seed(SEED)
    config = Qwen3Config(**TINY_QWEN3_CONFIG)
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config).float().train()
    model.config._attn_implementation = attn_impl
    return model


def _collated_batch(vocab_size: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    torch.manual_seed(SEED + 1)
    max_p, max_c = max(PROMPT_LENS), max(COMPLETION_LENS)
    input_ids = torch.zeros(len(PROMPT_LENS), max_p + max_c, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, (p_len, c_len) in enumerate(zip(PROMPT_LENS, COMPLETION_LENS, strict=True)):
        tokens = torch.randint(1, vocab_size, (p_len + c_len,))
        input_ids[i, max_p - p_len : max_p + c_len] = tokens
        attention_mask[i, max_p - p_len : max_p + c_len] = 1
    return input_ids, attention_mask, max_c


def _stub_trainer(model: Qwen3ForCausalLM, *, packs: bool) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.model = model
    trainer._use_chunked_grpo_logprobs = False
    trainer._packs_microbatches = packs
    trainer._pp_runner = None
    trainer.temperature = 1.0
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m, device=torch.device("cpu"))
    trainer.args = SimpleNamespace(policy_gradient_formulation="prob_weighted")
    trainer.beta = 0.0
    return trainer


def test_packed_offline_scoring_matches_full_logits_forward_and_gradients():
    # Qwen3's SDPA path isolates packed documents through position_ids on CPU, exercising the packed scorer end to end.
    unpacked_model = _tiny_qwen3("sdpa")
    packed_model = _tiny_qwen3("sdpa")
    input_ids, attention_mask, keep = _collated_batch(unpacked_model.config.vocab_size)
    comp_mask = attention_mask[:, -keep:].float()

    calls: list[tuple[int, ...]] = []
    orig_forward = packed_model.model.forward
    packed_model.model.forward = lambda *a, **kw: calls.append(tuple(kw["input_ids"].shape)) or orig_forward(*a, **kw)

    full_logps = _stub_trainer(unpacked_model, packs=False)._get_per_token_logps(
        unpacked_model, input_ids, attention_mask, keep
    )
    packed_logps = _stub_trainer(packed_model, packs=True)._get_per_token_logps(
        packed_model, input_ids, attention_mask, keep
    )

    expected_tokens = sum(p + c for p, c in zip(PROMPT_LENS, COMPLETION_LENS, strict=True))
    assert calls == [(1, expected_tokens)], f"expected one flattened [1, {expected_tokens}] backbone call, got {calls}"
    torch.testing.assert_close(packed_logps * comp_mask, full_logps * comp_mask, atol=1e-4, rtol=1e-4)

    (full_logps * comp_mask).sum().backward()
    (packed_logps * comp_mask).sum().backward()
    for name in ("lm_head.weight", "model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"):
        got = dict(packed_model.named_parameters())[name].grad
        want = dict(unpacked_model.named_parameters())[name].grad
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4, msg=name)


def test_eval_mode_keeps_unpacked_scoring_for_reference_sweep_parity():
    model = _tiny_qwen3("sdpa").eval()
    trainer = _stub_trainer(model, packs=True)
    trainer._packed_logps = lambda *a, **kw: pytest.fail("eval-mode reference or eval forward took the packed branch")
    input_ids, attention_mask, keep = _collated_batch(model.config.vocab_size)
    with torch.no_grad():
        logps = trainer._get_per_token_logps(model, input_ids, attention_mask, keep)
    assert logps.shape == (len(PROMPT_LENS), keep)


def test_build_packed_rows_emits_varlen_bounds_for_multi_and_single_document():
    ids = torch.tensor([[0, 11, 12, 13], [21, 22, 23, 24]])
    multi = build_packed_rows(
        ids, [(1, 4), (0, 4)], [2, 1], SegmentMarkers(), emit_varlen_on_restart=True, emit_varlen_one_document=True
    )
    assert multi.input_ids.tolist() == [[11, 12, 13, 21, 22, 23, 24]]
    assert multi.position_ids.tolist() == [[0, 1, 2, 0, 1, 2, 3]]
    assert multi.hidden_index.tolist() == [0, 1, 5]
    assert multi.kwargs["cu_seq_lens_q"].tolist() == [0, 3, 7]
    assert multi.kwargs["max_length_q"] == 4 and multi.kwargs["max_length_k"] == 4

    single = build_packed_rows(
        torch.tensor([[0, 5, 6, 7, 0]]), [(1, 4)], [2], SegmentMarkers(), emit_varlen_one_document=True
    )
    assert single.input_ids.tolist() == [[5, 6, 7]]
    assert single.position_ids.tolist() == [[0, 1, 2]]
    assert single.hidden_index.tolist() == [0, 1]
    assert single.kwargs["cu_seq_lens_q"].tolist() == [0, 3]
    assert single.kwargs["max_length_q"] == 3


def test_can_pack_offline_rows_gates_model_attention_and_parallelism():
    args = SimpleNamespace(max_prompt_length=512, max_completion_length=1024, per_device_train_batch_size=4)
    flash_model = _tiny_qwen3("flash_attention_2")
    assert can_pack_offline_rows(flash_model, ParallelismConfig(), args)

    sdpa_model = _tiny_qwen3("sdpa")
    assert not can_pack_offline_rows(sdpa_model, ParallelismConfig(), args)
    single_row_args = SimpleNamespace(max_prompt_length=512, max_completion_length=1024, per_device_train_batch_size=1)
    assert can_pack_offline_rows(sdpa_model, ParallelismConfig(), single_row_args)

    cp = SimpleNamespace(is_cp_mode=True, is_pp_mode=False, ep_size=1)
    pp = SimpleNamespace(is_cp_mode=False, is_pp_mode=True, ep_size=1)
    assert not can_pack_offline_rows(flash_model, cp, args)
    assert not can_pack_offline_rows(flash_model, pp, args)

    row_pos_model = _tiny_qwen3("flash_attention_2")
    row_pos_model.config.rope_parameters = {"llama_4_scaling_beta": 0.1}
    assert not can_pack_offline_rows(row_pos_model, ParallelismConfig(), args)


class _FakeCudaParam(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


def test_adamw_bf16_launch_cache_tracks_reallocated_grads_and_resets_on_load(monkeypatch):
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda _device: 256)
    captured: list[tuple[list, torch.Tensor, torch.Tensor, int]] = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, idx, hp, progs, _scale, _skip, _ts: captured.append((list(updates), idx, hp, progs)),
    )
    params = [_FakeCudaParam(torch.randn(32, dtype=torch.bfloat16)) for _ in range(6)]
    opt = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], lr=5e-4, weight_decay=0.01)

    stable_grads = [torch.randn(32, dtype=torch.bfloat16) for _ in params]
    cached_entry = None
    for step_idx in range(4):
        opt.zero_grad(set_to_none=True)
        # Steps 0 and 1 move every grad pointer; steps 2 and 3 reuse one buffer set across both ring slots.
        grads = [torch.randn(32, dtype=torch.bfloat16) for _ in params] if step_idx < 2 else stable_grads
        for p, g in zip(params, grads, strict=True):
            p.grad = g
        captured.clear()
        opt.step()
        assert len(captured) == 1 and len(opt._launch_cache) == 1
        entry = next(iter(opt._launch_cache.values()))
        if cached_entry is None:
            cached_entry = entry
        else:
            assert entry is cached_entry, "structural cache entry should be reused across grad reallocations"
        updates, idx, hp, progs = captured[0]
        ref_idx, ref_hp, ref_progs = _launch_tables(updates)
        assert progs == ref_progs
        assert torch.equal(idx, ref_idx)
        assert torch.equal(hp, ref_hp)

    saved = opt.state_dict()
    opt.load_state_dict(saved)
    assert len(opt._launch_cache) == 0


class _SingleDeviceClipHarness(ModeSetupMixin, GradientClippingMixin):
    def __init__(self, model: nn.Module, optimizer):
        self.model = model
        self.optimizer = optimizer
        self.parallelism_config = ParallelismConfig()
        self._accelerate_manages_wrap = False
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._ep_config = None
        self._pp_chain_group = None
        self.accelerator = SimpleNamespace(clip_grad_norm_=None)

    def _ep_layers(self):
        return []

    def _get_sharded_expert_param_ids(self):
        return set()

    def _tp_sharded_plain_param_ids(self):
        return set()

    def _top_level_model(self):
        return self.model


def test_single_device_wrap_defers_grad_clip_to_adamw_bf16_and_falls_back_otherwise():
    model = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    model.weight.grad = torch.full_like(model.weight, 4.0)
    raw_grad = model.weight.grad.clone()
    bf16_opt = AdamWBF16(list(model.named_parameters()), lr=1e-3)

    harness = _SingleDeviceClipHarness(model, bf16_opt)
    harness._wrap_for_parallel_mode()
    assert harness.accelerator.clip_grad_norm_ is not None

    norm = harness.accelerator.clip_grad_norm_(model.parameters(), 1.0)
    assert float(norm) > 1.0
    assert torch.equal(model.weight.grad, raw_grad), "deferred clip must not scale bf16 grads in place"
    assert bf16_opt._grad_scale is not None and float(bf16_opt._grad_scale) < 1.0

    # Non-deferring optimizer falls back to in-place scaling.
    plain_opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    fallback_harness = _SingleDeviceClipHarness(model, plain_opt)
    fallback_harness._wrap_for_parallel_mode()
    fallback_harness.accelerator.clip_grad_norm_(model.parameters(), 1.0)
    assert float(model.weight.grad.float().norm()) == pytest.approx(1.0, rel=1e-2)


def test_token_budget_checkpointing_policy_relaxes_on_ample_vram_and_tightens_on_long_batches():
    qwen3_4b_cfg = SimpleNamespace(
        hidden_size=2560,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=9728,
    )
    total_96gib = 96 * 1024**3
    static_32gib = 32 * 1024**3

    assert (
        select_token_budget_checkpointing_policy(
            qwen3_4b_cfg,
            num_layers=36,
            total_tokens=600,
            total_device_bytes=total_96gib,
            static_bytes=static_32gib,
            head_workspace_bytes=100 * 1024**2,
        )
        == CHECKPOINTING_OFF
    )
    assert (
        select_token_budget_checkpointing_policy(
            qwen3_4b_cfg,
            num_layers=36,
            total_tokens=6000,
            total_device_bytes=total_96gib,
            static_bytes=static_32gib,
            head_workspace_bytes=800 * 1024**2,
        )
        == CHECKPOINTING_OFF
    )
    mid_policy = select_token_budget_checkpointing_policy(
        qwen3_4b_cfg,
        num_layers=36,
        total_tokens=16000,
        total_device_bytes=total_96gib,
        static_bytes=static_32gib,
        head_workspace_bytes=1024**3,
    )
    assert mid_policy in (8, 4, 3, 2)
    tight_policy = select_token_budget_checkpointing_policy(
        qwen3_4b_cfg,
        num_layers=36,
        total_tokens=52000,
        total_device_bytes=total_96gib,
        static_bytes=static_32gib,
        head_workspace_bytes=2 * 1024**3,
    )
    assert tight_policy == 1


@pytest.mark.parametrize("depth", [1, 3])
def test_world_metrics_moments_batch_and_single_rank_flush_match_moments_bit_for_bit(depth):
    keys = ("positive/logps", "negative/logps", "positive/pg_objective", "negative/pg_objective", "empty/sign")
    ref_metrics = WorldMetrics()
    batched_metrics = WorldMetrics()
    for step in range(depth):
        gen = torch.Generator().manual_seed(100 + step)
        vals = torch.randn(len(keys), 8, generator=gen, dtype=torch.float32).to(torch.float64)
        vals[0, 0] = -0.0
        masks = torch.tensor(
            [
                [True, False, True, True, False, False, True, False],
                [False, True, False, False, True, True, False, True],
                [True, True, False, False, True, False, False, False],
                [False, False, True, True, False, True, True, True],
                [False] * 8,
            ],
            dtype=torch.bool,
        )
        batched_metrics.moments_batch(keys, vals, masks)
        for idx, key in enumerate(keys):
            ref_metrics.moments(key, vals[idx], masks[idx])

    got = batched_metrics.flush()
    want = ref_metrics.flush()
    assert list(got) == list(want)
    assert "empty/sign_mean" not in got
    for k in want:
        assert got[k] == want[k], f"mismatch on {k} at depth={depth}: {got[k]} != {want[k]}"


_FUSED_HEAD_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.head_logprobs import _FusedHeadLogprobFunction, _HeadLogprobFunction

torch.manual_seed(7)
M, H, V = 11, 16, 73
hidden = torch.randn(M, H, dtype=torch.bfloat16)
weight = torch.randn(V, H, dtype=torch.bfloat16) * 0.25
targets = torch.randint(0, V, (M,), dtype=torch.long)
targets[3] = -100
targets[8] = -100
upstream = torch.randn(M, dtype=torch.float32)
upstream[5] = 0.0

h1, w1 = hidden.clone().requires_grad_(True), weight.clone().requires_grad_(True)
h2, w2 = hidden.clone().requires_grad_(True), weight.clone().requires_grad_(True)
lp_fused, _ = _FusedHeadLogprobFunction.apply(h1, w1, targets, 0.8, 1.5, 4.0)
lp_ref, _ = _HeadLogprobFunction.apply(h2, w2, targets, None, 0.8, 1.5, 4.0, False, ())
(lp_fused * upstream).sum().backward()
(lp_ref * upstream).sum().backward()

findings = []
if not torch.allclose(lp_fused, lp_ref, atol=3e-2, rtol=2e-2):
    findings.append(f"logps max diff {(lp_fused - lp_ref).abs().max().item()}")
if not torch.allclose(h1.grad.float(), h2.grad.float(), atol=5e-2, rtol=5e-2):
    findings.append(f"h.grad max diff {(h1.grad.float() - h2.grad.float()).abs().max().item()}")
if not torch.allclose(w1.grad.float(), w2.grad.float(), atol=5e-2, rtol=5e-2):
    findings.append(f"w.grad max diff {(w1.grad.float() - w2.grad.float()).abs().max().item()}")
print("FUSED_HEAD_FINDINGS:" + "|".join(findings))
"""


def test_fused_head_gates_and_interpreted_kernel_parity_with_ignored_targets(monkeypatch):
    h_cpu = torch.randn(4, 8, dtype=torch.bfloat16)
    w_cpu = torch.randn(32, 8, dtype=torch.bfloat16)
    t_1d = torch.tensor([1, -100, 3, 0], dtype=torch.long)
    assert not _can_use_fused_head_logprobs(h_cpu, w_cpu, t_1d, None, compute_entropy=False, low_rank=())

    logps, ent = chunked_head_logprobs(h_cpu.float(), w_cpu.float(), t_1d, None, 1.0)
    assert ent is None and torch.isfinite(logps).all()

    fake_h = _FakeCudaParam(torch.randn(4, 8, dtype=torch.bfloat16))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _can_use_fused_head_logprobs(fake_h, w_cpu, t_1d, None, compute_entropy=False, low_rank=())
    assert not _can_use_fused_head_logprobs(fake_h, w_cpu, t_1d, torch.zeros(32), compute_entropy=False, low_rank=())
    assert not _can_use_fused_head_logprobs(fake_h, w_cpu, t_1d, None, compute_entropy=True, low_rank=())
    assert not _can_use_fused_head_logprobs(
        fake_h, w_cpu, t_1d.unsqueeze(1), None, compute_entropy=False, low_rank=()
    )
    delta = LowRankDelta(fake_h, torch.zeros(2, 8), torch.zeros(32, 2), 1.0)
    assert not _can_use_fused_head_logprobs(fake_h, w_cpu, t_1d, None, compute_entropy=False, low_rank=(delta,))
    monkeypatch.setattr(head_logprobs, "_FUSED_HEAD_MAX_LOGIT_BYTES", 64)
    assert not _can_use_fused_head_logprobs(fake_h, w_cpu, t_1d, None, compute_entropy=False, low_rank=())

    assert probe_findings(_FUSED_HEAD_PROBE, "FUSED_HEAD_FINDINGS:") == []


def test_offline_collator_and_compute_loss_keep_batch_recorder_inputs_untouched():
    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=0)
    batch = collator(
        [
            {
                "prompt_input_ids": [1, 2, 3],
                "completion_input_ids": [4, 5],
                "group_id": 0,
                "group_size": 2,
                "advantage": 0.5,
            },
            {
                "prompt_input_ids": [6],
                "completion_input_ids": [7, 8, 9],
                "group_id": 0,
                "group_size": 2,
                "advantage": -0.5,
            },
        ]
    )
    expected_keys = {
        "prompt_input_ids",
        "prompt_attention_mask",
        "completion_input_ids",
        "completion_attention_mask",
        "group_id",
        "group_size",
        "advantage",
    }
    assert set(batch) == expected_keys
    snapshot = {k: v.clone() for k, v in batch.items()}

    model = _tiny_qwen3("sdpa")
    trainer = _stub_trainer(model, packs=True)
    trainer.parallelism_config = ParallelismConfig()
    trainer.cp_config = None
    trainer.min_log_prob = -3.0
    trainer.loss_type = "dapo"
    trainer.max_completion_length = 16
    trainer._precompute_reference = False
    trainer._peft_has_been_casted_to_bf16 = False
    trainer._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}

    loss = trainer.compute_loss(model, batch, num_items_in_batch=torch.tensor(2.5))
    loss.backward()
    assert set(batch) == expected_keys
    for key, before in snapshot.items():
        assert torch.equal(batch[key], before), f"compute_loss mutated batch[{key!r}]"
    flushed = trainer._sign_metrics["train"].flush()
    assert "positive/logps_mean" in flushed and "negative/logps_mean" in flushed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
