"""Standalone Arrow text tokenization and sequence-packing worker, free of ``halo`` bootstrap imports."""

import json
import os
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("ARROW_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

PACK_STRATEGIES = frozenset({"bfd", "bfd_split", "wrapped"})
INT32_MAX = (1 << 31) - 1

_worker_fast_tokenizers: dict[tuple[str, bool], Tokenizer] = {}


def resolve_worker_fast_tokenizer(backend_json: str, *, encode_special_tokens: bool = False) -> Tokenizer:
    """Worker-local Rust tokenizer with Rayon pinned to one thread to avoid pool oversubscription."""
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    key = (backend_json, encode_special_tokens)
    tok = _worker_fast_tokenizers.get(key)
    if tok is None:
        if len(_worker_fast_tokenizers) >= 4:
            _worker_fast_tokenizers.clear()
        tok = Tokenizer.from_str(backend_json)
        tok.no_truncation()
        tok.no_padding()
        tok.encode_special_tokens = encode_special_tokens
        _worker_fast_tokenizers[key] = tok
    return tok


def build_token_table(rows: list[list[int]], use_int32: bool, include_attention_mask: bool) -> pa.Table:
    """Pack Python token-ID lists into a typed Arrow list or large-list table."""
    value_type = pa.int32() if use_int32 else pa.int64()
    np_dtype = np.int32 if use_int32 else np.int64
    total = sum(len(row) for row in rows)
    if total <= INT32_MAX:
        list_type = pa.list_(value_type)
        ids_array = pa.array(rows, type=list_type)
        if not include_attention_mask:
            return pa.Table.from_arrays([ids_array], names=["input_ids"])
        ones = pa.array(np.ones(total, dtype=np_dtype), type=value_type)
        mask_array = pa.ListArray.from_arrays(ids_array.offsets, ones, type=list_type)
        return pa.Table.from_arrays([ids_array, mask_array], names=["input_ids", "attention_mask"])

    large_list_type = pa.large_list(value_type)
    ids_array = pa.array(rows, type=large_list_type)
    if not include_attention_mask:
        return pa.Table.from_arrays([ids_array], names=["input_ids"])
    ones = pa.array(np.ones(total, dtype=np_dtype), type=value_type)
    mask_array = pa.LargeListArray.from_arrays(ids_array.offsets, ones, type=large_list_type)
    return pa.Table.from_arrays([ids_array, mask_array], names=["input_ids", "attention_mask"])


def finish_encoded_rows(
    encoded: list[list[int]],
    *,
    max_length: int,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    include_attention_mask: bool,
    use_int32: bool,
) -> pa.Table:
    """Apply truncation, optional EOS append, and empty-row filtering to encoded token lists."""
    add_eos = append_eos and eos_id is not None
    cap = max_length - 1 if add_eos else max_length
    rows: list[list[int]] = []
    for ids in encoded:
        if truncate and len(ids) > cap:
            ids = ids[:cap]
        if add_eos:
            ids.append(eos_id)
        elif not ids:
            continue
        rows.append(ids)
    return build_token_table(rows, use_int32, include_attention_mask)


def encode_fast_text_table(
    texts: list[str],
    *,
    backend_json: str,
    encode_special_tokens: bool = False,
    max_length: int,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    include_attention_mask: bool,
    use_int32: bool = True,
) -> pa.Table:
    """Batch-encode pre-filtered text strings with Rust ``encode_batch_fast`` into an Arrow table."""
    if not texts:
        return build_token_table([], use_int32, include_attention_mask)
    worker_tok = resolve_worker_fast_tokenizer(backend_json, encode_special_tokens=encode_special_tokens)
    encoded = [enc.ids for enc in worker_tok.encode_batch_fast(texts, add_special_tokens=False)]
    return finish_encoded_rows(
        encoded,
        max_length=max_length,
        eos_id=eos_id,
        append_eos=append_eos,
        truncate=truncate,
        include_attention_mask=include_attention_mask,
        use_int32=use_int32,
    )


def _check_packable_columns(columns: list[pa.Array]) -> None:
    first_offsets = None
    for idx, column in enumerate(columns):
        if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)):
            raise TypeError("Packing requires all columns to be lists of lists.")
        if idx == 0:
            first_offsets = column.offsets
        elif not first_offsets.equals(column.offsets):
            raise ValueError("All columns must have values of the same length.")


class _SegmentTree:
    """Segment tree matching TRL's ``_SegmentTree`` for Best-Fit-Decreasing bin capacity lookup."""

    def __init__(self, maxval: int) -> None:
        self.maxval = maxval
        self.tree_size = 1 << (maxval - 1).bit_length()
        self.tree = [0] * (2 * self.tree_size)

    def add(self, val: int) -> None:
        i = self.tree_size + val - 1
        self.tree[i] = val
        while i > 1:
            i >>= 1
            left, right = self.tree[i << 1], self.tree[(i << 1) + 1]
            self.tree[i] = left if left >= right else right

    def remove(self, val: int) -> None:
        i = self.tree_size + val - 1
        self.tree[i] = 0
        while i > 1:
            i >>= 1
            left, right = self.tree[i << 1], self.tree[(i << 1) + 1]
            self.tree[i] = left if left >= right else right

    def search(self, val: int) -> int:
        i = 1
        while i < self.tree_size:
            i = i << 1 if self.tree[i << 1] >= val else (i << 1) + 1
        return self.tree[i]


def _empty_packed_table(table: pa.Table) -> pa.Table:
    cols = [pa.array([], type=field.type) for field in table.schema]
    names = list(table.column_names)
    if "seq_lengths" not in names:
        seq_val_type = pa.int64() if cols and pa.types.is_large_list(cols[0].type) else pa.int32()
        cols.append(pa.array([], type=pa.list_(seq_val_type)))
        names.append("seq_lengths")
    return pa.Table.from_arrays(cols, names=names)


def _pack_bfd_arrow(examples: pa.Table, seq_length: int, overflow: str) -> pa.Table:
    columns = [column.chunks[0] for column in examples.combine_chunks().columns]
    _check_packable_columns(columns)
    lengths = pc.list_value_length(columns[0])
    non_empty_mask = pc.greater(lengths, 0)
    columns = [pc.filter(column, non_empty_mask) for column in columns]
    lengths = pc.filter(lengths, non_empty_mask)
    if len(lengths) == 0:
        return _empty_packed_table(examples)

    if overflow == "truncate":
        columns = [pc.list_slice(column, 0, seq_length) for column in columns]
    elif overflow == "split":
        np_lengths = lengths.to_numpy()
        num_fragments = np.ceil(np_lengths / seq_length).astype(int)
        offsets_dtype = columns[0].offsets.type.to_pandas_dtype()
        offsets = np.arange(np.sum(num_fragments) + 1, dtype=offsets_dtype) * seq_length
        diff = np.zeros_like(offsets)
        diff[np.cumsum(num_fragments)] = -np_lengths % seq_length
        offsets -= np.cumsum(diff)
        columns = [
            type(column).from_arrays(offsets.astype(column.offsets.type.to_pandas_dtype()), column.values)
            for column in columns
        ]
    else:
        raise ValueError(f"Invalid `on_seq_length_overflow`: {overflow}. Use 'truncate' or 'split'.")

    examples = pa.Table.from_arrays(columns, names=examples.column_names)
    lengths = pc.list_value_length(columns[0])
    examples = examples.append_column("seq_lengths", lengths)
    sorted_pairs = pc.make_struct(lengths, np.arange(len(examples))).sort("descending", by=0)

    segment_tree = _SegmentTree(seq_length)
    segment_tree.add(seq_length)
    space_to_bin: dict[int, deque[dict[str, Any]]] = defaultdict(deque)
    bins: list[dict[str, Any]] = []
    for length, idx in zip(sorted_pairs.field(0).to_numpy(), sorted_pairs.field(1).to_numpy(), strict=True):
        space = segment_tree.search(length)
        if space < seq_length:
            bin_entry = space_to_bin[space].popleft()
        else:
            bin_entry = {"ids": [], "length": 0}
            bins.append(bin_entry)
        bin_entry["ids"].append(idx)
        bin_entry["length"] += length
        if space < seq_length and not space_to_bin[space]:
            segment_tree.remove(space)
        rem = space - length
        space_to_bin[rem].append(bin_entry)
        if rem > 0:
            segment_tree.add(rem)

    take_ids = pa.array([id_ for bin_entry in bins for id_ in bin_entry["ids"]], type=pa.int64())
    examples = pc.take(examples, take_ids)
    offsets = np.cumsum([0] + [bin_entry["length"] for bin_entry in bins])
    seq_lengths_flat = examples["seq_lengths"].chunks[0]
    examples = examples.drop_columns("seq_lengths")
    seq_lengths = pa.ListArray.from_arrays(
        np.cumsum([0] + [len(bin_entry["ids"]) for bin_entry in bins], dtype=np.int32), seq_lengths_flat
    )
    packed_cols = []
    for column in examples.columns:
        chunk = column.chunks[0]
        dtype = chunk.offsets.type.to_pandas_dtype()
        packed_cols.append(type(chunk).from_arrays(offsets.astype(dtype), chunk.values))
    return pa.Table.from_arrays(packed_cols + [seq_lengths], names=examples.column_names + ["seq_lengths"])


def _pack_wrapped_raw(examples: pa.Table, seq_length: int) -> pa.Table:
    columns = [column.chunks[0] for column in examples.combine_chunks().columns]
    _check_packable_columns(columns)
    values = [column.flatten() for column in columns]
    num_elements = len(values[0])
    offsets_dtype = columns[0].offsets.type.to_pandas_dtype()
    offsets = np.concatenate((np.arange(0, num_elements, seq_length, dtype=offsets_dtype), [num_elements]))
    packed_cols = [
        type(column).from_arrays(offsets.astype(column.offsets.type.to_pandas_dtype()), column_values)
        for column, column_values in zip(columns, values, strict=True)
    ]
    return pa.Table.from_arrays(packed_cols, names=examples.column_names)


def pack_wrapped_with_document_lengths(examples: pa.Table, seq_length: int) -> pa.Table:
    """TRL's wrapped pack plus the ``seq_lengths`` its chunks lack, cut at document and chunk boundaries."""
    packed = _pack_wrapped_raw(examples, seq_length)
    document_ends = np.cumsum(pc.list_value_length(examples["input_ids"]).to_numpy(zero_copy_only=False))
    total = int(document_ends[-1]) if len(document_ends) else 0
    chunk_starts = np.arange(0, total, seq_length)
    cuts = np.unique(np.concatenate(([0], document_ends, chunk_starts, [total])))
    pieces = np.diff(cuts).astype(np.int32)
    row_of_piece = cuts[:-1] // seq_length
    offsets = np.concatenate(([0], np.cumsum(np.bincount(row_of_piece, minlength=len(chunk_starts))))).astype(np.int32)
    lengths = pa.ListArray.from_arrays(offsets, pa.array(pieces, type=pa.int32()))
    return packed.append_column("seq_lengths", lengths)


def pack_arrow_table(table: pa.Table, seq_length: int, strategy: str = "bfd") -> pa.Table:
    """Pack an Arrow batch matching TRL's ``pack_dataset`` per-batch output without importing ``trl``."""
    if strategy not in PACK_STRATEGIES:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(PACK_STRATEGIES)}.")
    if table.num_rows == 0:
        return _empty_packed_table(table)
    if strategy == "bfd":
        return _pack_bfd_arrow(table, seq_length, "truncate")
    if strategy == "bfd_split":
        return _pack_bfd_arrow(table, seq_length, "split")
    return pack_wrapped_with_document_lengths(table, seq_length)


def run_standalone_window_slice(window_table: pa.Table, spec: dict[str, Any]) -> pa.Table:
    """Execute one standalone text-tokenization or sequence-packing window on an Arrow slice."""
    if spec["mode"] == "pack_only":
        return pack_arrow_table(window_table, spec["max_length"], spec["pack_strategy"])
    texts = window_table.column("text").to_pylist()
    table = encode_fast_text_table(
        texts,
        backend_json=spec["backend_json"],
        encode_special_tokens=spec["encode_special_tokens"],
        max_length=spec["max_length"],
        eos_id=spec["eos_id"],
        append_eos=spec["append_eos"],
        truncate=spec["truncate"],
        include_attention_mask=spec["include_attention_mask"],
        use_int32=spec["use_int32"],
    )
    pack_strategy = spec["pack_strategy"]
    if pack_strategy is not None:
        table = pack_arrow_table(table, spec["max_length"], pack_strategy)
    return table


def loaded_heavy_modules() -> list[str]:
    """Heavy training/bootstrap packages loaded in the current worker process (expected empty)."""
    return sorted(name for name in ("halo", "torch", "transformers", "trl", "datasets") if name in sys.modules)


def _worker_main(argv: list[str]) -> int:
    spec = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    if spec["mode"] == "tokenize_text":
        resolve_worker_fast_tokenizer(spec["backend_json"], encode_special_tokens=spec["encode_special_tokens"])
    sys.stdout.write(f"READY {','.join(loaded_heavy_modules())}\n")
    sys.stdout.flush()

    first_line = sys.stdin.readline().strip()
    if not first_line:
        return 0
    if not first_line.startswith("OPEN "):
        raise RuntimeError(f"Expected OPEN header from parent, got {first_line!r}")
    header = json.loads(first_line[5:])
    in_ipc_path = header["in_ipc"]
    out_dir = Path(header["out_dir"])

    with pa.memory_map(in_ipc_path, "r") as mmap:
        source_table = pa.ipc.open_file(mmap).read_all()
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            window_idx_s, start_s, length_s = line.split()
            window_idx, start, length = int(window_idx_s), int(start_s), int(length_s)
            out_table = run_standalone_window_slice(source_table.slice(start, length), spec)
            out_path = out_dir / f"out-{window_idx}.arrow"
            with pa.OSFile(str(out_path), "wb") as sink, pa.ipc.new_file(sink, out_table.schema) as writer:
                writer.write_table(out_table)
            sys.stdout.write(f"DONE {window_idx}\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker_main(sys.argv))
