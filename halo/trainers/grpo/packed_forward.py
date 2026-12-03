"""The flattened varlen input of a packed GRPO micro-batch: its rows concatenated into one ``[1, N]`` sequence whose
positions restart per row, the document markers the family's mixers read, and the hidden positions each row scores."""

from typing import NamedTuple

import torch

from halo.models.segment_markers import (
    SegmentMarkers,
    packed_row_segment_kwargs,
)


class PackedRows(NamedTuple):
    """``input_ids`` and ``position_ids`` are ``[1, N]``; ``kwargs`` the markers to forward beside them (empty for one
    document unless ``emit_varlen_one_document`` asks for its varlen set); ``hidden_index`` the flat positions whose
    hidden states predict each row's real completion tokens, row after row."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    kwargs: dict
    hidden_index: torch.Tensor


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
    if len(spans) == 1:
        (lo, hi), width = spans[0], widths[0]
        length = hi - lo
        positions = torch.arange(length, device=device).unsqueeze(0)
        hidden_index = torch.arange(length - 1 - width, length - 1, device=device)
        kwargs: dict = {}
        if emit_varlen_one_document:
            cu_seq_lens = torch.tensor([0, length], dtype=torch.int32, device=device)
            kwargs = {
                "cu_seq_lens_q": cu_seq_lens,
                "cu_seq_lens_k": cu_seq_lens,
                "max_length_q": length,
                "max_length_k": length,
            }
        return PackedRows(input_ids[:, lo:hi], positions, kwargs, hidden_index)

    row_width = input_ids.size(1)
    lengths = [hi - lo for lo, hi in spans]
    ends = torch.tensor(lengths).cumsum(0).tolist()
    source = torch.cat([torch.arange(i * row_width + lo, i * row_width + hi) for i, (lo, hi) in enumerate(spans)])
    positions_1d = torch.cat([torch.arange(length) for length in lengths])
    hidden_index = torch.cat([torch.arange(end - 1 - width, end - 1) for end, width in zip(ends, widths, strict=True)])
    packed_indices = torch.cat([source, positions_1d, hidden_index]).to(device, non_blocking=True)
    n_tokens = source.numel()
    dev_source = packed_indices[:n_tokens]
    dev_positions = packed_indices[n_tokens : 2 * n_tokens].unsqueeze(0)
    dev_hidden_index = packed_indices[2 * n_tokens :]
    effective = SegmentMarkers(seq_idx=markers.seq_idx, cu_seq_lens=markers.cu_seq_lens or emit_varlen_on_restart)
    kwargs = packed_row_segment_kwargs(positions_1d.unsqueeze(0), effective)
    moved = {id(value): value.to(device, non_blocking=True) for value in kwargs.values() if torch.is_tensor(value)}
    return PackedRows(
        input_ids.reshape(-1)[dev_source].unsqueeze(0),
        dev_positions,
        {key: moved.get(id(value), value) for key, value in kwargs.items()},
        dev_hidden_index,
    )
