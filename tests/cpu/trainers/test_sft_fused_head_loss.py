#!/usr/bin/env python
"""``DistributedSFTTrainer`` scores eligible CUDA causal-LM forwards through ``fused_head_loss`` inside ``base.forward``,
including composite wrappers and softcapped / vocabulary-cut heads that ``lce_forward`` cannot patch."""

import copy
import types
from collections import defaultdict
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers.functional import CrossEntropyOutput
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import _resolve_chunk_mem_const
from halo.model_loading.liger.dispatch import LIGER_APPLIED_CONFIG_ATTR
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.introspection.config_access import set_config_field_run_scoped
from halo.models.introspection.unwrapping import base_transformers_model
from halo.trainers import sft as sft_module
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.cp_model import head_input_lengths
from tests.common.inkling2 import tiny_inkling2_loop_config
from tests.common.world_metrics import fake_world

BATCH, SEQ = 2, 12
SEED = 7
RELATIVE_TOLERANCE = 1e-5


class _FakeCudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


def _mark_head_cuda(model: nn.Module) -> None:
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    head.weight = _FakeCudaParameter(head.weight.detach().clone(), requires_grad=head.weight.requires_grad)


def _torch_flce(
    input,
    weight,
    target,
    bias=None,
    *,
    ignore_index,
    reduction,
    softcap,
    accum_dtype,
    return_predicted_tokens,
    chunk_mem_const=1,
):
    assert accum_dtype is torch.float32 and return_predicted_tokens and chunk_mem_const >= 1
    logits = F.linear(input, weight, bias).float()
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    loss = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction=reduction)
    predicted = torch.where(target == ignore_index, -1, logits.argmax(dim=-1))
    return CrossEntropyOutput(loss=loss, predicted_tokens=predicted)


def _trainer_host(
    model: nn.Module,
    *,
    liger_applied: dict | None = None,
    use_liger_kernel: bool = False,
    loss_type: str = "nll",
    tp_size: int = 1,
    logging_strategy: str = "steps",
    average_tokens: bool = True,
    num_processes: int = 2,
) -> DistributedSFTTrainer:
    base = base_transformers_model(model)
    if liger_applied is not None:
        set_config_field_run_scoped(base.config, LIGER_APPLIED_CONFIG_ATTR, liger_applied)
    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = model
    trainer.model_wrapped = model
    trainer.args = types.SimpleNamespace(
        use_liger_kernel=use_liger_kernel,
        prediction_loss_only=False,
        loss_type=loss_type,
        logging_strategy=logging_strategy,
        average_tokens_across_devices=average_tokens,
        n_gpu=1,
    )
    trainer.accelerator = types.SimpleNamespace(num_processes=num_processes, unwrap_model=lambda m: m)
    trainer.parallelism_config = types.SimpleNamespace(
        is_cp_mode=False,
        cp_size=1,
        pp_size=1,
        tp_size=tp_size,
        non_dp_replication_factor=tp_size,
    )
    trainer._pp_runner = None
    trainer.is_deepspeed_enabled = False
    trainer.is_fsdp_enabled = False
    trainer.aux_loss_enabled = False
    trainer.compute_metrics = None
    trainer.preprocess_logits_for_metrics = None
    trainer.label_smoother = None
    trainer.compute_loss_func = None
    trainer.model_accepts_loss_kwargs = True
    trainer.current_gradient_accumulation_steps = 2
    trainer._warned_empty_labels = True
    trainer._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    trainer._total_train_tokens = 0
    trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    return trainer


def _inkling2_loop_model(*, lora: bool) -> nn.Module:
    apply_inkling2_patches()
    torch.manual_seed(SEED)
    config = tiny_inkling2_loop_config()
    config.text_config.final_logit_softcapping = 0.5
    model = Inkling2LoopForConditionalGeneration(config).float()
    if lora:
        model = get_peft_model(
            model,
            LoraConfig(
                r=4,
                lora_alpha=8,
                target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)\.linear",
                task_type="CAUSAL_LM",
            ),
        )
        for name, param in model.named_parameters():
            if "lora_B" in name:
                nn.init.normal_(param, std=0.05)
    return model.train()


def _batch(vocab_size: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(SEED)
    ids = torch.randint(0, vocab_size, (BATCH, SEQ), generator=gen)
    labels = ids.clone()
    labels[:, :3] = LABEL_IGNORE_INDEX
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}


def _rel_gap(got: torch.Tensor, want: torch.Tensor) -> float:
    return ((got - want).abs().max() / want.abs().max().clamp(min=1e-12)).item()


@pytest.mark.parametrize("lora", [True, False], ids=["lora_frozen_head", "full_ft"])
@pytest.mark.parametrize("num_items", [None, torch.tensor(16)], ids=["token_mean", "num_items_scaled"])
def test_inkling2_loop_sft_fused_head_matches_stock_loss_accuracy_and_gradients(lora, num_items, monkeypatch):
    monkeypatch.setattr(sft_module, "_FUSED_HEAD_MIN_TOKENS", BATCH * (SEQ - 1))
    reference_model = _inkling2_loop_model(lora=lora)
    fused_model = copy.deepcopy(reference_model)
    _mark_head_cuda(fused_model)

    vocab = base_transformers_model(reference_model).config.text_config.unpadded_vocab_size
    ref_trainer = _trainer_host(reference_model)
    fused_trainer = _trainer_host(fused_model, liger_applied={"rms_norm": True, "cross_entropy": True})

    with head_input_lengths(base_transformers_model(reference_model)) as ref_lengths:
        ref_loss = ref_trainer.compute_loss(reference_model, _batch(vocab), num_items_in_batch=num_items)
    ref_loss.backward()

    with (
        mock.patch.object(cross_entropy, "liger_fused_linear_cross_entropy", _torch_flce),
        head_input_lengths(base_transformers_model(fused_model)) as fused_lengths,
    ):
        fused_loss = fused_trainer.compute_loss(fused_model, _batch(vocab), num_items_in_batch=num_items)
    fused_loss.backward()

    assert ref_lengths == [SEQ]
    assert fused_lengths == [1], f"expected [1] token projected through lm_head, got {fused_lengths}"
    assert _rel_gap(fused_loss.detach(), ref_loss.detach()) <= RELATIVE_TOLERANCE

    ref_grads = {k: p.grad for k, p in reference_model.named_parameters() if p.grad is not None}
    fused_grads = {k: p.grad for k, p in fused_model.named_parameters() if p.grad is not None}
    assert fused_grads.keys() == ref_grads.keys()
    for name, want in ref_grads.items():
        assert _rel_gap(fused_grads[name], want) <= RELATIVE_TOLERANCE, name
    if lora:
        assert base_transformers_model(fused_model).get_output_embeddings().weight.grad is None

    for trainer in (ref_trainer, fused_trainer):
        with fake_world(trainer._loss_metrics["train"]):
            trainer._drain_loss_metrics()
    assert fused_trainer._metrics["train"]["mean_token_accuracy"] == pytest.approx(
        ref_trainer._metrics["train"]["mean_token_accuracy"], rel=1e-6
    )
    assert "entropy" not in fused_trainer._metrics["train"]


def test_min_tokens_gate_and_hidden_dtype_alignment(monkeypatch):
    assert sft_module._FUSED_HEAD_MIN_TOKENS == 4096

    torch.manual_seed(0)
    qwen = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=48,
        )
    ).train()
    _mark_head_cuda(qwen)
    trainer = _trainer_host(qwen, liger_applied={"cross_entropy": True})

    # 4 * (1024 - 1) = 4092 < 4096: stays on single-GEMM unfused path.
    below_ids = torch.randint(0, 48, (4, 1024))
    below_inputs = {"input_ids": below_ids, "attention_mask": torch.ones_like(below_ids), "labels": below_ids.clone()}
    with (
        mock.patch.object(cross_entropy, "liger_fused_linear_cross_entropy", side_effect=AssertionError("ran early")),
        head_input_lengths(qwen) as below_lengths,
    ):
        trainer.compute_loss(qwen, below_inputs)
    assert below_lengths == [1024]

    # 4 * (1025 - 1) = 4096 >= 4096: engages fused head path.
    at_ids = torch.randint(0, 48, (4, 1025))
    at_inputs = {"input_ids": at_ids, "attention_mask": torch.ones_like(at_ids), "labels": at_ids.clone()}
    with (
        mock.patch.object(cross_entropy, "liger_fused_linear_cross_entropy", _torch_flce),
        head_input_lengths(qwen) as at_lengths,
    ):
        trainer.compute_loss(qwen, at_inputs)
    assert at_lengths == [1]

    # Inkling-2-Mini's backbone emits fp32 hidden states while lm_head.weight is bf16; score_backbone must cast
    # shift_hidden to head.weight.dtype so Liger's reusable mm_out buffer engages.
    monkeypatch.setattr(sft_module, "_FUSED_HEAD_MIN_TOKENS", BATCH * (SEQ - 1))
    inkling_bf16 = _inkling2_loop_model(lora=True).to(torch.bfloat16)
    _mark_head_cuda(inkling_bf16)
    seen_dtypes: list[tuple[torch.dtype, torch.dtype]] = []

    def recording_flce(input, weight, *args, **kwargs):
        seen_dtypes.append((input.dtype, weight.dtype))
        return _torch_flce(input, weight, *args, **kwargs)

    bf16_trainer = _trainer_host(inkling_bf16, liger_applied={"rms_norm": True, "cross_entropy": True})
    vocab = base_transformers_model(inkling_bf16).config.text_config.unpadded_vocab_size
    with mock.patch.object(cross_entropy, "liger_fused_linear_cross_entropy", recording_flce):
        loss = bf16_trainer.compute_loss(inkling_bf16, _batch(vocab))
    loss.backward()
    assert seen_dtypes == [(torch.bfloat16, torch.bfloat16)]


def test_exclusions_keep_the_full_logits_path(monkeypatch):
    monkeypatch.setattr(sft_module, "_FUSED_HEAD_MIN_TOKENS", 1)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=48,
        )
    ).train()
    _mark_head_cuda(model)

    cases = [
        _trainer_host(copy.deepcopy(model), liger_applied=None, use_liger_kernel=False),
        _trainer_host(copy.deepcopy(model), liger_applied={"cross_entropy": True}, loss_type="dft"),
        _trainer_host(copy.deepcopy(model), liger_applied={"cross_entropy": True}, tp_size=2),
    ]
    for trainer in cases:
        assert trainer._sft_fused_head is None

    # return_outputs=True must return materialized logits for callers that inspect them.
    active = _trainer_host(copy.deepcopy(model), liger_applied={"cross_entropy": True})
    assert active._sft_fused_head is not None
    with mock.patch.object(cross_entropy, "liger_fused_linear_cross_entropy", _torch_flce):
        _loss, outputs = active.compute_loss(active.model, _batch(48), return_outputs=True)
    assert outputs.logits is not None and outputs.logits.shape == (BATCH, SEQ, 48)

    # A PEFT tuner wrapping lm_head must fall back rather than dropping the adapter delta.
    adapted_base = copy.deepcopy(model)
    _mark_head_cuda(adapted_base)
    adapted_head = get_peft_model(adapted_base, LoraConfig(r=2, target_modules=["q_proj", "lm_head"]))
    assert _trainer_host(adapted_head, liger_applied={"cross_entropy": True})._sft_fused_head is None


def test_logging_strategy_no_skips_entropy_and_argmax_on_materialized_logits():
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=48,
        )
    ).train()
    trainer = _trainer_host(model, logging_strategy="no")
    with mock.patch.object(sft_module, "entropy_from_logits", side_effect=AssertionError("entropy ran")):
        loss = trainer.compute_loss(model, _batch(48))
    assert torch.isfinite(loss)
    with fake_world(trainer._loss_metrics["train"]):
        trainer._drain_loss_metrics()
    assert trainer._total_train_tokens == BATCH * SEQ
    assert "entropy" not in trainer._metrics["train"]
    assert "mean_token_accuracy" not in trainer._metrics["train"]


def test_chunk_mem_const_prevents_skinny_head_gemms_on_wide_vocabularies():
    vocab, hidden_size = 200_058, 2_560
    budget = logit_chunk_rows(vocab)
    small = torch.empty((1023, hidden_size), dtype=torch.bfloat16)
    const_small = _resolve_chunk_mem_const(small, vocab)
    # 1023 rows at V=200k fit in two chunks of ~512 rows rather than 64 chunks of 16 rows.
    inc_small = (vocab + const_small * hidden_size - 1) // (const_small * hidden_size)
    assert const_small > 1 and inc_small <= (1023 + budget - 1) // budget

    large = torch.empty((131_072, hidden_size), dtype=torch.bfloat16)
    assert _resolve_chunk_mem_const(large, vocab) >= 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
