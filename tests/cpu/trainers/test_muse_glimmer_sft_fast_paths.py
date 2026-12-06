#!/usr/bin/env python
"""Muse Glimmer's active-token head and text-only load."""

import re

import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer as glimmer

from halo.data.collators.padded import GLIMMER_ALL_ATTENDED, GLIMMER_EMPTY_LABELS, MuseGlimmerTextBatch
from halo.model_loading.checkpoint_coverage import verify_checkpoint_coverage
from halo.model_loading.liger import cross_entropy, frozen_head
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, glimmer_text_load
from halo.models.gradient_checkpointing_plan import uniform_pretokenized_row_length
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.segment_markers import single_row_varlen_kwargs
from halo.trainers.sft import DistributedSFTTrainer, _glimmer_token_nll
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

_FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]
_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


def _lora_config():
    return LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, lora_dropout=0.05, target_modules=_TARGETS)


@pytest.mark.parametrize("mode", ["compacted", "fused", "dense"])
@pytest.mark.parametrize(("empty", "denominator"), [(False, None), (False, 7), (True, None), (True, 0)])
def test_glimmer_head_reaches_peft_and_preserves_scale_and_softcap(monkeypatch, mode, empty, denominator):
    apply_muse_glimmer_patches()
    torch.manual_seed(3)
    base = tiny_family_model(_FAMILY).eval()
    base.config.text_config.use_cache = True
    base.config.text_config.output_multiplier = 0.196
    base.config.text_config.final_logit_softcapping = 20.0
    with torch.no_grad():
        base.lm_head.weight.mul_(480)
    model = get_peft_model(base, _lora_config()).eval()
    backbone = hidden_state_backbone(model)
    assert isinstance(backbone, glimmer.MuseGlimmerTextModel)
    head, transform = cross_entropy.resolve_fused_head(model)
    inputs = {"input_ids": torch.tensor([[3, 4, 5, 6], [9, 7, 8, 4]]), "use_cache": False}
    labels = torch.tensor([[3, -100, 5, 6], [-100, 7, -100, 4]])
    if empty:
        labels.fill_(-100)

    expected_logits = model(**inputs).logits[:, :-1]
    expected_count = labels[:, 1:].ne(-100).sum()
    denom = max(denominator, 1) if denominator is not None else expected_count.clamp(min=1)
    expected = F.cross_entropy(expected_logits.flatten(0, 1), labels[:, 1:].flatten(), reduction="sum") / denom
    adapters = [p for p in model.parameters() if p.requires_grad]
    expected_grads = torch.autograd.grad(expected, adapters)

    def cpu_kernel(hidden, weight, targets, bias, *, softcap, **kwargs):
        assert mode != "dense", "the short path must not call the fused head"
        if mode == "compacted":
            assert hidden.shape[0] == expected_count and targets.ne(-100).all()
        else:
            assert hidden.shape[0] == labels.shape[0] * (labels.shape[1] - 1)
            assert torch.equal(targets, labels[:, 1:].flatten())
        assert softcap == 20.0 and not weight.requires_grad
        raw = F.linear(hidden, weight, bias)
        capped = softcap * torch.tanh(raw / softcap)
        return type(
            "Result",
            (),
            {"loss": F.cross_entropy(capped, targets, reduction="sum"), "predicted_tokens": capped.argmax(dim=-1)},
        )()

    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", cpu_kernel)
    peft_calls, head_calls, backbone_calls = [], [], []
    peft_hook = model.register_forward_pre_hook(lambda _, args, kw: peft_calls.append(kw), with_kwargs=True)
    head_hook = head.register_forward_pre_hook(lambda _, args: head_calls.append(args[0].shape))
    backbone_hook = backbone.register_forward_pre_hook(lambda _, args, kw: backbone_calls.append(kw), with_kwargs=True)
    with peft_hook, head_hook, backbone_hook:
        loss, output = _glimmer_token_nll(
            model,
            head,
            transform,
            {"input_ids": inputs["input_ids"]},
            labels,
            denominator,
            dense=mode == "dense",
            compact=mode == "compacted",
        )
    assert len(peft_calls) == 1 and peft_calls[0]["labels"] is None
    assert len(backbone_calls) == 1 and backbone_calls[0]["use_cache"] is False
    assert len(head_calls) == (1 if mode == "dense" else 0)
    assert output.logits is None
    torch.testing.assert_close(loss, expected, atol=2e-5, rtol=2e-5)
    for actual, reference in zip(torch.autograd.grad(loss, adapters), expected_grads, strict=True):
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)


def test_glimmer_resolves_head_once_per_base_model(monkeypatch):
    apply_muse_glimmer_patches()
    base = tiny_family_model(_FAMILY)
    model = get_peft_model(base, _lora_config())
    replacement = tiny_family_model(_FAMILY)
    trainer = object.__new__(DistributedSFTTrainer)
    original = cross_entropy.resolve_head_transform
    probed = []

    def count_probe(model):
        probed.append(model)
        return original(model)

    monkeypatch.setattr(cross_entropy, "resolve_head_transform", count_probe)
    resolved = trainer._glimmer_head(model)
    assert resolved is not None and resolved[0] is base.lm_head
    assert trainer._glimmer_head(base) is resolved
    assert trainer._glimmer_head(model) is resolved
    assert trainer._glimmer_head(replacement)[0] is replacement.lm_head
    assert probed == [base, replacement]


def test_frozen_fused_head_preserves_ignore_labels_across_chunks(monkeypatch):
    class RowKernel:
        def __getitem__(self, grid):
            def launch(
                logits,
                _stride,
                targets,
                _target_stride,
                _weights,
                losses,
                _z_loss,
                _loss_stride,
                _accuracy,
                _accuracy_stride,
                predicted,
                _prediction_stride,
                _vocab,
                _count,
                _sum_weight,
                _weight_sum,
                ignore,
                *,
                softcap,
                reduction,
                **flags,
            ):
                assert grid == (len(logits),) and ignore == -100 and reduction == "sum"
                with torch.enable_grad():
                    detached = logits.detach().clone().requires_grad_()
                    capped = softcap * torch.tanh(detached / softcap)
                    terms = F.cross_entropy(capped, targets, ignore_index=ignore, reduction="none")
                    (grad,) = torch.autograd.grad(terms.sum(), detached)
                losses.copy_(terms.detach())
                predicted.copy_(capped.argmax(-1).masked_fill(targets == ignore, -1))
                if flags["HAS_GRADIENTS"]:
                    logits.copy_(grad)

            return launch

    torch.manual_seed(13)
    monkeypatch.setattr(frozen_head, "liger_cross_entropy_kernel", RowKernel())
    hidden = torch.randn(13, 4, requires_grad=True)
    weight = torch.randn(32, 4)
    targets = torch.arange(13)
    targets[::2] = -100
    targets[3] = -100
    actual, predicted = frozen_head.FrozenLinearCrossEntropySum.apply(hidden, weight, targets, 20.0)
    logits = 20.0 * torch.tanh(F.linear(hidden, weight) / 20.0)
    expected = F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum")
    torch.testing.assert_close(actual, expected)
    assert torch.equal(predicted, logits.argmax(dim=-1).masked_fill(targets == -100, -1))
    torch.testing.assert_close(
        torch.autograd.grad(actual * 0.4, hidden)[0], torch.autograd.grad(expected * 0.4, hidden)[0]
    )


@pytest.mark.parametrize(
    ("vlm_run", "save_strategy", "targets", "pruned"),
    [
        (False, "no", None, True),
        (False, "steps", _TARGETS, True),
        (False, "steps", None, False),
        (True, "no", _TARGETS, False),
        (False, "steps", ["vision_projection"], False),
    ],
)
def test_idle_vision_pruning_keeps_checkpoint_and_adapter_coverage(tmp_path, vlm_run, save_strategy, targets, pruned):
    apply_muse_glimmer_patches()
    stock = tiny_family_model(_FAMILY)
    if pruned:
        stock.save_pretrained(tmp_path)
    with glimmer_text_load(
        vlm_run=vlm_run, save_strategy=save_strategy, use_peft=targets is not None, target_modules=targets
    ):
        if pruned:
            model, info = type(stock).from_pretrained(tmp_path, output_loading_info=True)
            verify_checkpoint_coverage(model, info["missing_keys"], source="test")
            assert not info["unexpected_keys"]
        else:
            model = tiny_family_model(_FAMILY)

    for name in ("vision_tower", "vision_adapter", "vision_projection"):
        assert isinstance(getattr(model.model, name), nn.Identity) == pruned
    assert all(not parameter.is_meta for parameter in model.parameters())
    assert re.search(
        glimmer.MuseGlimmerPreTrainedModel._keys_to_ignore_on_load_unexpected[-2], "model.vision_tower.layer.weight"
    )
    if pruned:
        old = get_peft_model(stock, _lora_config())
        new = get_peft_model(model, _lora_config())
        names = {name for name, p in old.named_parameters() if p.requires_grad}
        assert names and names == {name for name, p in new.named_parameters() if p.requires_grad}


def test_host_collator_preserves_single_row_varlen_and_attention_mask():
    mask = torch.ones(1, 4, dtype=torch.long)
    batch = {"input_ids": torch.arange(4).view(1, 4), "attention_mask": mask, "labels": torch.full_like(mask, -100)}
    batch.update(single_row_varlen_kwargs(batch))
    collator = MuseGlimmerTextBatch(lambda _: dict(batch), special_token_ids=(0, 1))
    result = collator([])
    assert result["attention_mask"] is mask
    assert result["cu_seq_lens_q"] is batch["cu_seq_lens_q"]
    assert result[GLIMMER_EMPTY_LABELS] is True
    batch["labels"][0, -1] = 3
    assert collator([])[GLIMMER_EMPTY_LABELS] is False


def test_host_collator_stamps_all_attended_only_on_unpadded_multi_row_batches():
    mask = torch.ones(2, 4, dtype=torch.long)
    batch = {
        "input_ids": torch.arange(8).view(2, 4),
        "attention_mask": mask,
        "labels": torch.ones(2, 4, dtype=torch.long),
    }
    collator = MuseGlimmerTextBatch(lambda _: dict(batch), special_token_ids=(0, 1))
    result = collator([])
    assert result["attention_mask"] is mask
    assert result[GLIMMER_ALL_ATTENDED] is True

    padded = {**batch, "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])}
    assert GLIMMER_ALL_ATTENDED not in MuseGlimmerTextBatch(lambda _: dict(padded), special_token_ids=(0, 1))([])

    packed = {**batch, "position_ids": torch.tensor([[0, 1, 0, 1], [0, 1, 2, 3]])}
    assert GLIMMER_ALL_ATTENDED not in MuseGlimmerTextBatch(lambda _: dict(packed), special_token_ids=(0, 1))([])


def test_glimmer_forward_pops_all_attended_and_passes_none_mask_preserving_input_dict():
    apply_muse_glimmer_patches()
    torch.manual_seed(5)
    model = get_peft_model(tiny_family_model(_FAMILY), _lora_config()).train()
    backbone = hidden_state_backbone(model)
    head, transform = cross_entropy.resolve_fused_head(model)
    mask = torch.ones(2, 6, dtype=torch.long)
    ids = torch.randint(3, 20, (2, 6))
    labels = ids.clone()
    labels[:, :2] = -100

    backbone_calls = []
    hook = backbone.register_forward_pre_hook(lambda _, args, kw: backbone_calls.append(dict(kw)), with_kwargs=True)
    inputs_with_flag = {"input_ids": ids, "attention_mask": mask, GLIMMER_ALL_ATTENDED: True}
    with hook:
        loss_fast, _ = _glimmer_token_nll(model, head, transform, inputs_with_flag, labels, None, dense=True)
        out_direct = model(input_ids=ids, attention_mask=mask, use_cache=False, **{GLIMMER_ALL_ATTENDED: True})
        loss_ref, _ = _glimmer_token_nll(
            model, head, transform, {"input_ids": ids, "attention_mask": mask}, labels, None, dense=True
        )
    assert inputs_with_flag["attention_mask"] is mask
    assert inputs_with_flag[GLIMMER_ALL_ATTENDED] is True
    assert len(backbone_calls) == 3
    assert backbone_calls[0]["attention_mask"] is None and GLIMMER_ALL_ATTENDED not in backbone_calls[0]
    assert backbone_calls[1]["attention_mask"] is None and GLIMMER_ALL_ATTENDED not in backbone_calls[1]
    assert backbone_calls[2]["attention_mask"] is mask
    assert out_direct.logits is not None
    torch.testing.assert_close(loss_fast, loss_ref)


def test_uniform_rows_are_checked_across_the_actual_split():
    rows = Dataset.from_dict({"input_ids": [[1, 2], [2, 3], [1], [3, 4]]})
    assert uniform_pretokenized_row_length(rows) is None
    assert uniform_pretokenized_row_length(rows.select([3, 0, 1])) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
