"""The flattened varlen input of a packed GRPO micro-batch: its rows concatenated into one ``[1, N]`` sequence whose
positions restart per row, the document markers the family's mixers read, and the hidden positions each row scores."""

import itertools
from typing import NamedTuple

import torch
import torch.nn.functional as F

from halo.models.segment_markers import SegmentMarkers


class PackedRows(NamedTuple):
    """``input_ids`` and ``position_ids`` are ``[1, N]``; ``kwargs`` the markers to forward beside them (empty for one
    document unless ``emit_varlen_one_document`` asks for its varlen set); ``hidden_index`` the flat positions whose
    hidden states predict each row's real completion tokens, row after row."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    kwargs: dict
    hidden_index: torch.Tensor
    hidden_slice: slice | None = None


def build_packed_rows(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    markers: SegmentMarkers,
    *,
    emit_varlen_on_restart: bool = False,
    emit_varlen_one_document: bool = False,
) -> PackedRows:
    """Rows ``input_ids[i, lo:hi]`` for ``(lo, hi)`` in ``spans``, flattened. ``widths[i]`` is how many trailing
    positions row ``i`` scores (the per-row path's ``hidden[:, :-1][:, -width:]``), so its hidden positions are the
    ``width`` before its last token."""
    device = input_ids.device
    use_cuda = device.type == "cuda" and torch.cuda.is_available()
    if len(spans) == 1:
        (lo, hi), width = spans[0], widths[0]
        length = hi - lo
        positions = torch.arange(length, device=device).unsqueeze(0)
        start_pos = length - 1 - width
        end_pos = length - 1
        hidden_index = torch.arange(start_pos, end_pos, device=device)
        kwargs: dict = {}
        if emit_varlen_one_document:
            cu_cpu = torch.tensor([0, length], dtype=torch.int32)
            cu_seq_lens = cu_cpu.pin_memory().to(device, non_blocking=True) if use_cuda else cu_cpu.to(device)
            kwargs = {
                "cu_seq_lens_q": cu_seq_lens,
                "cu_seq_lens_k": cu_seq_lens,
                "max_length_q": length,
                "max_length_k": length,
            }
        return PackedRows(input_ids[:, lo:hi], positions, kwargs, hidden_index, slice(start_pos, end_pos))

    row_width = input_ids.size(1)
    lengths = [hi - lo for lo, hi in spans]
    ends = list(itertools.accumulate(lengths))
    source = torch.cat([torch.arange(i * row_width + lo, i * row_width + hi) for i, (lo, hi) in enumerate(spans)])
    positions_1d = torch.cat([torch.arange(length) for length in lengths])
    hidden_index = torch.cat([torch.arange(end - 1 - width, end - 1) for end, width in zip(ends, widths, strict=True)])
    n_tokens = source.numel()
    i64_part = torch.cat([source, positions_1d, hidden_index])
    i64_len = i64_part.numel()

    nonzero_lengths = [length for length in lengths if length > 0]
    restarts = len(nonzero_lengths) > 1
    want_cu = restarts and (markers.cu_seq_lens or emit_varlen_on_restart)
    want_seq_idx = restarts and markers.seq_idx

    i32_parts: list[torch.Tensor] = []
    cu_len = 0
    if want_cu:
        nonzero_ends = [end for length, end in zip(lengths, ends, strict=True) if length > 0]
        cu_cpu = torch.tensor([0, *nonzero_ends], dtype=torch.int32)
        cu_len = cu_cpu.numel()
        i32_parts.append(cu_cpu)
    if want_seq_idx:
        doc_ids = torch.repeat_interleave(
            torch.arange(len(nonzero_lengths), dtype=torch.int32),
            torch.tensor(nonzero_lengths, dtype=torch.int64),
        )
        i32_parts.append(doc_ids)

    if i32_parts:
        flat_i32 = torch.cat(i32_parts) if len(i32_parts) > 1 else i32_parts[0]
        i32_total = flat_i32.numel()
        padded_i32 = F.pad(flat_i32, (0, 1)) if (i32_total & 1) else flat_i32
        combined = torch.cat([i64_part, padded_i32.view(torch.int64)])
    else:
        i32_total = 0
        combined = i64_part

    dev_buf = combined.pin_memory().to(device, non_blocking=True) if use_cuda else combined.to(device)
    dev_source = dev_buf[:n_tokens]
    dev_positions = dev_buf[n_tokens : 2 * n_tokens].unsqueeze(0)
    dev_hidden_index = dev_buf[2 * n_tokens : i64_len]

    kwargs = {}
    if i32_total:
        dev_i32 = dev_buf[i64_len:].view(torch.int32)[:i32_total]
        offset = 0
        if want_cu:
            cu_seq_lens = dev_i32[:cu_len]
            max_len = max(nonzero_lengths)
            kwargs["cu_seq_lens_q"] = cu_seq_lens
            kwargs["cu_seq_lens_k"] = cu_seq_lens
            kwargs["max_length_q"] = max_len
            kwargs["max_length_k"] = max_len
            offset = cu_len
        if want_seq_idx:
            kwargs["seq_idx"] = dev_i32[offset : offset + n_tokens].unsqueeze(0)

    return PackedRows(
        input_ids.reshape(-1)[dev_source].unsqueeze(0),
        dev_positions,
        kwargs,
        dev_hidden_index,
    )
