"""Text kernels and scoped vision pruning for Muse Glimmer."""

import functools
import re
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.muse_glimmer import modeling_muse_glimmer as glimmer

from halo.kernels.fused_glu import GluCombine
from halo.kernels.jit_cache import pin_liger_impls
from halo.kernels.muse_glimmer_rope import muse_glimmer_rope
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.kernel_warmups import register_kernel_warmup

_VISION_MODULES = ("vision_tower", "multi_modal_projector", "vision_adapter", "vision_projection")
_VISION_KEY_PATTERNS = (
    r"^model\.(vision_tower|multi_modal_projector)\.",
    r"^model\.(vision_adapter|vision_projection)\.",
)
_vision_policy: ContextVar[tuple[bool, str | Sequence[str] | None, Sequence[str]] | None] = ContextVar(
    "muse_glimmer_vision_policy", default=None
)
_fused_silu_mul = GluCombine.silu()


@contextmanager
def glimmer_text_load(*, vlm_run, save_strategy, use_peft, target_modules=None, modules_to_save=None):
    """Enable pruning only inside a policy load whose batches and save policy make the tower idle."""
    policy = None
    if not vlm_run and (save_strategy == "no" or use_peft):
        policy = (save_strategy == "no", target_modules if use_peft else None, tuple(modules_to_save or ()))
    token = _vision_policy.set(policy)
    try:
        yield
    finally:
        _vision_policy.reset(token)


def _matches_suffix(name, targets):
    return any(name == target or name.endswith("." + target) for target in targets)


def prune_idle_vision(model: nn.Module) -> None:
    policy = _vision_policy.get()
    if policy is None:
        return
    no_save, targets, modules_to_save = policy
    if targets == "all-linear":
        return
    match_target = (
        re.compile(targets).fullmatch
        if isinstance(targets, str)
        else functools.partial(_matches_suffix, targets=targets or ())
    )
    if not no_save and not targets:
        return
    for name, _ in model.named_modules(prefix="model"):
        subtree = name.removeprefix("model.").partition(".")[0]
        if subtree in _VISION_MODULES and (match_target(name) or _matches_suffix(name, modules_to_save)):
            return
    for name in _VISION_MODULES:
        if hasattr(model, name):
            setattr(model, name, nn.Identity())


def _learned_rms_norm(hidden, weight, eps, *, offset):
    # Load after pin_liger_impls sets the provider for this process.
    from liger_kernel.transformers.functional import liger_rms_norm  # noqa: PLC0415

    return liger_rms_norm(hidden, weight, eps, offset=offset, casting_mode="gemma", in_place=False)


def _centered_norm(original):
    @functools.wraps(original)
    def forward(self, hidden):
        if not hidden.is_cuda:
            return original(self, hidden)
        return _learned_rms_norm(hidden, self.weight, self.eps, offset=1.0)

    return forward


def _rms_norm(original):
    @functools.wraps(original)
    def forward(self, hidden_states):
        if not self.with_scale:
            return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, self.eps)
        if getattr(self, "_halo_glimmer_final_text_norm", False) and hidden_states.is_cuda:
            return _learned_rms_norm(hidden_states, self.weight, self.eps, offset=0.0)
        return original(self, hidden_states)

    return forward


def _text_mlp(original):
    @functools.wraps(original)
    def forward(self, x):
        if self.config.hidden_activation != "silu":
            return original(self, x)
        return self.down_proj(_fused_silu_mul(self.gate_proj(x), self.up_proj(x)))

    return forward


class GlimmerHiddenState:
    """Deliver the hidden state at its native dtype, before the outer AMP wrapper converts model outputs."""

    hidden: torch.Tensor | None = None


def supports_glimmer_hidden_state(model: nn.Module) -> bool:
    return getattr(type(model).forward, "_halo_glimmer_hidden_state", False)


def _capture_hidden_state(original):
    @functools.wraps(original)
    def forward(self, *args, glimmer_hidden_state: GlimmerHiddenState | None = None, **kwargs):
        if kwargs.pop("_all_attended", False) and kwargs.get("pixel_values") is None:
            if len(args) >= 2:
                args = (args[0], None, *args[2:])
            else:
                kwargs["attention_mask"] = None
        if glimmer_hidden_state is None:
            return original(self, *args, **kwargs)
        # This path is called with keyword inputs by SFT, through the outer PEFT/AMP forward.
        kwargs.pop("labels", None)
        kwargs.pop("logits_to_keep", None)
        kwargs.update(use_cache=False, return_dict=True)
        glimmer_hidden_state.hidden = self.model(**kwargs).last_hidden_state
        return CausalLMOutputWithPast()

    forward._halo_glimmer_hidden_state = True
    return forward


def warm_muse_glimmer_kernels(model):
    backbone = backbone_with_layers(model)
    if not isinstance(backbone, glimmer.MuseGlimmerTextModel) or not backbone.layers:
        return
    layer = backbone.layers[0]
    weight = (
        layer.input_layernorm.weight.to_local()
        if hasattr(layer.input_layernorm.weight, "to_local")
        else (layer.input_layernorm.weight)
    )
    if not weight.is_cuda:
        return

    def activation(*shape):
        return torch.zeros(shape, device=weight.device, dtype=weight.dtype, requires_grad=True)

    for norm, offset in ((layer.input_layernorm, 1.0), (layer.post_attention_layernorm, 1.0), (backbone.norm, 0.0)):
        x = activation(2, weight.numel())
        w = torch.ones_like(x[0], requires_grad=True)
        torch.autograd.grad(_learned_rms_norm(x, w, norm.eps, offset=offset).sum(), (x, w))
    up_weight = layer.mlp.up_proj.weight
    width = up_weight.to_local().shape[0] if hasattr(up_weight, "to_local") else up_weight.shape[0]
    if layer.mlp.config.hidden_activation == "silu":
        gate, up = activation(2, width), activation(2, width)
        torch.autograd.grad(_fused_silu_mul(gate, up).sum(), (gate, up))
    if any(backbone.config.layer_rope_theta):
        dim = layer.self_attn.head_dim
        proj = layer.self_attn.q_proj.weight
        kv_proj = layer.self_attn.k_proj.weight
        q_heads = (proj.to_local().shape[0] if hasattr(proj, "to_local") else proj.shape[0]) // dim
        kv_heads = (kv_proj.to_local().shape[0] if hasattr(kv_proj, "to_local") else kv_proj.shape[0]) // dim
        q, k = activation(1, 2, q_heads, dim), activation(1, 2, kv_heads, dim)
        cos = torch.ones((1, 2, dim), device=weight.device, dtype=weight.dtype)
        qr, kr = muse_glimmer_rope(q.transpose(1, 2), k.transpose(1, 2), cos, torch.zeros_like(cos))
        torch.autograd.grad((qr.square().sum(), kr.square().sum()), (q, k))


@functools.cache
def apply_muse_glimmer_kernels() -> None:
    pin_liger_impls()
    original_rope = glimmer.apply_rotary_pos_emb

    @functools.wraps(original_rope)
    def rope(q, k, cos, sin, unsqueeze_dim=1):
        if q.is_cuda and unsqueeze_dim == 1 and not (cos.requires_grad or sin.requires_grad):
            return muse_glimmer_rope(q, k, cos, sin)
        return original_rope(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

    def mark_text_norm(model):
        model.norm._halo_glimmer_final_text_norm = True

    glimmer.apply_rotary_pos_emb = rope
    for cls, wrap in (
        (glimmer.MuseGlimmerTextCenteredRMSNorm, _centered_norm),
        (glimmer.MuseGlimmerRMSNorm, _rms_norm),
        (glimmer.MuseGlimmerTextMLP, _text_mlp),
    ):
        patch_layer_forward(cls, wrap(cls.forward))
    _patch_init(glimmer.MuseGlimmerTextModel, mark_text_norm)
    register_kernel_warmup(warm_muse_glimmer_kernels)


def _patch_init(cls, after_init):
    original = cls.__init__

    @functools.wraps(original)
    def __init__(self, config):
        original(self, config)
        after_init(self)

    cls.__init__ = __init__


@functools.cache
def apply_muse_glimmer_patches() -> None:
    apply_muse_glimmer_kernels()
    causal_lm = glimmer.MuseGlimmerForConditionalGeneration
    patch_layer_forward(causal_lm, _capture_hidden_state(causal_lm.forward))
    _patch_init(glimmer.MuseGlimmerModel, prune_idle_vision)
    cls = glimmer.MuseGlimmerPreTrainedModel
    cls._keys_to_ignore_on_load_unexpected = [*(cls._keys_to_ignore_on_load_unexpected or ()), *_VISION_KEY_PATTERNS]
