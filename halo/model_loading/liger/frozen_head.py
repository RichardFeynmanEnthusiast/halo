"""Chunked, summed linear cross-entropy for a frozen CUDA output projection."""

import torch
import triton
from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel

from halo.kernels.logprobs import LABEL_IGNORE_INDEX


class FrozenLinearCrossEntropySum(torch.autograd.Function):
    """Use Liger's per-chunk CE kernel without reading a target count back to the host."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, softcap):
        rows, width = hidden.shape
        vocab = weight.shape[0]
        chunk_size = triton.next_power_of_2(triton.cdiv(rows, triton.cdiv(vocab, width)))
        losses = torch.zeros(rows, dtype=torch.float32, device=hidden.device)
        predicted = torch.empty(rows, dtype=torch.long, device=hidden.device)
        grad_hidden = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        targets = targets.contiguous()
        for start in range(0, rows, chunk_size):
            end = min(start + chunk_size, rows)
            logits = hidden[start:end] @ weight.t()
            liger_cross_entropy_kernel[(end - start,)](
                logits,
                logits.stride(0),
                targets[start:end],
                1,
                None,
                losses[start:end],
                None,
                1,
                None,
                0,
                predicted[start:end],
                1,
                vocab,
                1,  # Unweighted sum does not use the number of non-ignored targets.
                0.0,
                0.0,
                LABEL_IGNORE_INDEX,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="sum",
                softcap=softcap,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=False,
                RETURN_PREDICTED_TOKENS=True,
                BLOCK_SIZE=min(32768, triton.next_power_of_2(vocab)),
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=softcap is not None,
                HAS_GRADIENTS=grad_hidden is not None,
                num_warps=32,
            )
            if grad_hidden is not None:
                # The CE kernel overwrites its temporary logits with dL/dlogits.
                if logits.dtype == weight.dtype == grad_hidden.dtype:
                    torch.mm(logits, weight, out=grad_hidden[start:end])
                else:
                    grad_hidden[start:end] = logits @ weight
            del logits
        ctx.save_for_backward(grad_hidden)
        ctx.mark_non_differentiable(predicted)
        return losses.sum(), predicted

    @staticmethod
    def backward(ctx, grad_loss, _grad_predicted):
        (grad_hidden,) = ctx.saved_tensors
        return grad_hidden * grad_loss if grad_hidden is not None else None, None, None, None
