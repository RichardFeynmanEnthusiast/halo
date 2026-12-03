#!/usr/bin/env python
"""Offline GRPO's packed training scorer: flattened varlen forward and backward parity with the unpacked full-logits
path, eval-mode reference preservation, varlen marker emission, and construction-time eligibility gates."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo.offline.offline_rules import can_pack_offline_rows
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_packed_rows
from tests.common.models import TINY_QWEN3_CONFIG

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

    cp = SimpleNamespace(is_cp_mode=True, is_pp_mode=False, ep_size=1)
    pp = SimpleNamespace(is_cp_mode=False, is_pp_mode=True, ep_size=1)
    assert not can_pack_offline_rows(flash_model, cp, args)
    assert not can_pack_offline_rows(flash_model, pp, args)

    row_pos_model = _tiny_qwen3("flash_attention_2")
    row_pos_model.config.rope_parameters = {"llama_4_scaling_beta": 0.1}
    assert not can_pack_offline_rows(row_pos_model, ParallelismConfig(), args)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
