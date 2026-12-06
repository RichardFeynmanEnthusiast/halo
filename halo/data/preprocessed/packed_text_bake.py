"""Fused Parquet page decoding, gigatoken encoding, in-worker BFD packing, and zero-copy Arrow IPC stream output."""

import fcntl
import gc
import json
import logging
import mmap
import os
import shutil
import signal
import sys
import uuid
from array import array
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory
from threading import Thread, active_count, main_thread
from threading import enumerate as enumerate_threads
from typing import Any

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features, Sequence, Split, Value
from datasets.table import InMemoryTable
from tokenizers import Tokenizer

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.pipeline.text_window_worker import SegmentTree
from halo.data.preprocessed.local_tokenizer import LocalTokenizer
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.parquet_pages import (
    ParquetRowWindow,
    ParquetTextPages,
    ParquetWorkerCache,
    build_parquet_row_windows,
    decode_parquet_slices,
    scan_parquet_text_pages,
)
from halo.data.sources.local_parquet import LocalParquetDataset

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

_BATCH_PIPE_BYTES = 65_536
_PAGE_ALIGN = 4096
_HEADER_BYTES = 64
_MIN_WORKER_ARENA_BYTES = 1 << 20
_MAX_TOTAL_ARENA_BYTES = 1 << 30
_DIRECT_GIGATOKEN_MIN_BYTES = 1 << 20
_INT32_BYTES = 4
_MAX_INT32 = int(np.iinfo(np.int32).max)
_MAX_SPECIAL_PROBES = 8
_INITIAL_SCRATCH_WORDS = 1_572_864
_U32 = Struct("<I")
_TASK_ID = Struct("=I")
_WORKER_RESULT = Struct("=II")
_PACKED_SLOT = Struct("=IqIII")
_TOKEN_SLOT = Struct("=IqII")
_EQUIVALENCE_PROBES = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "Cyrillic ᲀ boundary probe",
)
_PACKED_INT32_FEATURES = Features({"input_ids": Sequence(Value("int32")), "seq_lengths": Sequence(Value("int32"))})
_LIST_INT32_TYPE = pa.list_(pa.int32())
_LIST_INT8_TYPE = pa.list_(pa.int8())


@dataclass(frozen=True)
class _WorkerEncoderSpec:
    tokenizer: Tokenizer | None
    gigatoken_encoder: Any | None
    max_length: int
    eos_id: int | None
    append_eos: bool
    truncate: bool
    split_special_tokens: bool


def find_gigatoken_encoder(tokenizer_json_path: Path, *, split_special_tokens: bool) -> Any | None:
    """Load a raw ``gigatoken.Tokenizer`` once in the parent when installed and compatible with special matching."""
    if gigatoken is None or split_special_tokens:
        return None
    try:
        return gigatoken.Tokenizer(str(tokenizer_json_path))
    except Exception:
        return None


def _gigatoken_arrays(encoded: Any) -> tuple[np.ndarray, np.ndarray]:
    layout = encoded.layout
    offsets, content = layout.offsets, layout.content
    raw_offsets = offsets.data if hasattr(offsets, "data") else np.asarray(offsets, dtype=np.int64)
    raw_content = content.data if hasattr(content, "data") else np.asarray(content)
    content_i32 = (
        raw_content.view(np.int32) if raw_content.dtype == np.uint32 else np.asarray(raw_content, dtype=np.int32)
    )
    return np.asarray(raw_offsets, dtype=np.int64), content_i32


def _is_bytelevel_pre_tokenizer(pre_tokenizer: Any) -> bool:
    if not isinstance(pre_tokenizer, dict):
        return False
    kind = pre_tokenizer.get("type")
    if kind == "ByteLevel":
        return not pre_tokenizer.get("add_prefix_space")
    if kind != "Sequence":
        return False
    steps = pre_tokenizer.get("pretokenizers")
    if not isinstance(steps, list) or not steps:
        return False
    last = steps[-1]
    if not isinstance(last, dict) or last.get("type") != "ByteLevel" or last.get("add_prefix_space"):
        return False
    return all(
        isinstance(step, dict)
        and step.get("type") == "Split"
        and not step.get("invert")
        and step.get("behavior") == "Isolated"
        and isinstance(step.get("pattern"), dict)
        and "Regex" in step["pattern"]
        for step in steps[:-1]
    )


def supports_header_gigatoken_encoder(
    gigatoken_encoder: Any, tokenizer_json_path: Path, header: dict[str, Any], added: dict[int, Any]
) -> bool:
    """Verify a large normalizer-free ByteLevel BPE ``tokenizer.json`` without loading ``Tokenizer.from_file``."""
    try:
        if tokenizer_json_path.stat().st_size <= _DIRECT_GIGATOKEN_MIN_BYTES:
            return False
    except OSError:
        return False
    if (
        header.get("truncation") is not None
        or header.get("padding") is not None
        or header.get("normalizer") is not None
    ):
        return False
    model = header.get("model")
    if (
        not isinstance(model, dict)
        or model.get("type") != "BPE"
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
        or model.get("byte_fallback")
        or model.get("dropout")
        or not _is_bytelevel_pre_tokenizer(header.get("pre_tokenizer"))
    ):
        return False
    if max(added, default=0) > _MAX_INT32 or getattr(gigatoken_encoder, "vocab_size", 0) > _MAX_INT32:
        return False
    if hasattr(gigatoken_encoder, "__len__") and len(gigatoken_encoder) > _MAX_INT32:
        return False

    special_entries = [
        (tok_id, added[tok_id]) for tok_id in sorted(added) if added[tok_id].special and added[tok_id].content
    ]
    if any(tok.lstrip or tok.rstrip or tok.single_word or tok.normalized for _, tok in special_entries):
        return False
    exact_specials = [(tok_id, tok.content) for tok_id, tok in special_entries[:_MAX_SPECIAL_PROBES]]
    probes = [*(content for _, content in exact_specials), *_EQUIVALENCE_PROBES]
    try:
        raw_offsets, content_i32 = _gigatoken_arrays(gigatoken_encoder.encode_batch(probes, parallel=False))
    except Exception:
        return False
    if len(raw_offsets) != len(probes) + 1 or len(content_i32) == 0 or int(content_i32.max()) > _MAX_INT32:
        return False
    for index, (expected_id, _) in enumerate(exact_specials):
        start, end = int(raw_offsets[index]), int(raw_offsets[index + 1])
        if end - start != 1 or int(content_i32[start]) != expected_id:
            return False
    base = len(exact_specials)
    return all(
        int(raw_offsets[base + idx + 1]) > int(raw_offsets[base + idx]) for idx in range(len(_EQUIVALENCE_PROBES))
    )


def supports_gigatoken_encoder(gigatoken_encoder: Any, backend: Tokenizer, sample: str | None) -> bool:
    """Check that ``gigatoken_encoder`` matches ``backend.encode`` without starting Rayon before ``os.fork()``."""
    if backend.get_vocab_size(with_added_tokens=True) > _MAX_INT32:
        return False
    probes = list(_EQUIVALENCE_PROBES)
    added = backend.get_added_tokens_decoder()
    specials = [added[key].content for key in sorted(added) if added[key].special]
    if specials:
        probes.append(" text between ".join(specials[:_MAX_SPECIAL_PROBES]))
    if sample:
        probes.append(sample)
    backend.no_truncation()
    backend.no_padding()
    backend.encode_special_tokens = False
    try:
        raw_offsets, content_i32 = _gigatoken_arrays(gigatoken_encoder.encode_batch(probes, parallel=False))
    except Exception:
        return False
    if len(raw_offsets) != len(probes) + 1:
        return False
    # Single `.encode` avoids initializing tokenizers' global Rayon pool in the parent before fork.
    return all(
        content_i32[int(raw_offsets[idx]) : int(raw_offsets[idx + 1])].tolist()
        == backend.encode(text, add_special_tokens=False).ids
        for idx, text in enumerate(probes)
    )


def _stop_idle_tqdm_monitors() -> None:
    """Stop any idle ``tqdm.TMonitor`` daemon thread so ``os.fork()`` runs with a single Python thread."""
    main = main_thread()
    others = [th for th in enumerate_threads() if th is not main]
    if not others or any(type(th).__name__ != "TMonitor" or not hasattr(th, "exit") for th in others):
        return
    if any(hasattr(th, "get_instances") and th.get_instances() for th in others):
        return
    for th in others:
        th.exit()
        tqdm_cls = getattr(th, "tqdm_cls", None)
        if tqdm_cls is not None and getattr(tqdm_cls, "monitor", None) is th:
            tqdm_cls.monitor = None


def supports_text_fork(workers: int) -> bool:
    """Fork multiple workers only on Linux and from a single Python thread."""
    if sys.platform != "linux" or workers <= 1:
        return False
    if active_count() > 1:
        _stop_idle_tqdm_monitors()
    return active_count() == 1


@contextmanager
def _single_thread_tokenizer_env() -> Iterator[None]:
    prev_rayon = os.environ.get("RAYON_NUM_THREADS")
    prev_tok = os.environ.get("TOKENIZERS_PARALLELISM")
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        yield
    finally:
        if prev_rayon is None:
            os.environ.pop("RAYON_NUM_THREADS", None)
        else:
            os.environ["RAYON_NUM_THREADS"] = prev_rayon
        if prev_tok is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = prev_tok


def _resolve_raw_encoder_spec(
    tokenizer: LocalTokenizer,
    pages: ParquetTextPages,
    config: PreprocessingConfig,
    *,
    truncate: bool,
    preloaded_gigatoken: Any | None = None,
    preinspected_header: tuple[dict[str, Any], dict[int, Any], int | None] | None = None,
) -> _WorkerEncoderSpec | None:
    if not tokenizer.supports_raw_tokenizer:
        return None
    json_path = tokenizer.tokenizer_json_path
    inspected = tokenizer.inspect_raw_tokenizer_header() if preinspected_header is None else preinspected_header
    gigatoken_encoder = (
        preloaded_gigatoken
        if preloaded_gigatoken is not None
        else (
            find_gigatoken_encoder(json_path, split_special_tokens=tokenizer.split_special_tokens)
            if config.tokenizer_backend in ("hf", "gigatoken")
            else None
        )
    )
    if (
        gigatoken_encoder is not None
        and inspected is not None
        and not (config.append_eos and tokenizer.eos_token is not None and inspected[2] is None)
        and supports_header_gigatoken_encoder(gigatoken_encoder, json_path, inspected[0], inspected[1])
    ):
        eos_id = inspected[2] if config.append_eos else None
        return _WorkerEncoderSpec(
            tokenizer=None,
            gigatoken_encoder=gigatoken_encoder,
            max_length=config.max_length,
            eos_id=eos_id,
            append_eos=config.append_eos,
            truncate=truncate,
            split_special_tokens=tokenizer.split_special_tokens,
        )

    if config.tokenizer_backend == "gigatoken" and gigatoken_encoder is None:
        return None
    try:
        backend = Tokenizer.from_file(str(json_path))
    except Exception:
        return None
    vocab_size = backend.get_vocab_size(with_added_tokens=True)
    if vocab_size > _MAX_INT32:
        return None
    if inspected is None and not tokenizer.supports_raw_backend(backend):
        return None
    tokenizer.record_vocab_size(vocab_size)
    eos_id = tokenizer.resolve_eos_token_id(backend) if config.append_eos else None
    if config.append_eos and tokenizer.eos_token is not None and eos_id is None:
        return None
    if gigatoken_encoder is not None and not supports_gigatoken_encoder(
        gigatoken_encoder, backend, pages.first_nonempty_sample()
    ):
        if config.tokenizer_backend == "gigatoken":
            return None
        gigatoken_encoder = None
    return _WorkerEncoderSpec(
        tokenizer=None if gigatoken_encoder is not None else backend,
        gigatoken_encoder=gigatoken_encoder,
        max_length=config.max_length,
        eos_id=eos_id,
        append_eos=config.append_eos,
        truncate=truncate,
        split_special_tokens=tokenizer.split_special_tokens,
    )


def _align_page(size: int) -> int:
    return ((max(size, 1) + _PAGE_ALIGN - 1) // _PAGE_ALIGN) * _PAGE_ALIGN


def _allocate_shared_arena(
    total_bytes: int, rows: int, workers: int, num_tasks: int, slot_size: int
) -> tuple[mmap.mmap, int, int]:
    slot_bytes = _align_page(_HEADER_BYTES + num_tasks * slot_size)
    raw_share = (total_bytes + rows * 16) // max(1, workers)
    worker_bytes = _align_page(
        min(max(_MIN_WORKER_ARENA_BYTES, 2 * raw_share), _MAX_TOTAL_ARENA_BYTES // max(1, workers))
    )
    arena = mmap.mmap(-1, slot_bytes + max(1, workers) * worker_bytes, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
    return arena, slot_bytes, worker_bytes


def _allocate_arena_words(
    arena: mmap.mmap, cursor: int, arena_end: int, words: int
) -> tuple[np.ndarray, int, int | None]:
    byte_size = words * _INT32_BYTES
    if cursor + byte_size <= arena_end:
        return np.frombuffer(arena, dtype=np.int32, count=words, offset=cursor), cursor + byte_size, cursor
    return np.empty(words, dtype=np.int32), cursor, None


def _spill_words(dst: np.ndarray, spill_path: Path) -> int:
    with memoryview(dst) as view, view.cast("B") as byte_view, spill_path.open("ab") as spill:
        position = -1 - spill.tell()
        spill.write(byte_view)
    return position


def _prepare_worker_encoder(spec: _WorkerEncoderSpec) -> None:
    if spec.gigatoken_encoder is None:
        if spec.tokenizer is None:
            raise RuntimeError("Packed text worker received neither gigatoken nor tokenizers backend")
        spec.tokenizer.no_truncation()
        spec.tokenizer.no_padding()
        spec.tokenizer.encode_special_tokens = spec.split_special_tokens


def _encode_flat_tokens(texts: list[str], spec: _WorkerEncoderSpec) -> tuple[np.ndarray, np.ndarray]:
    if spec.gigatoken_encoder is not None:
        return _gigatoken_arrays(spec.gigatoken_encoder.encode_batch(texts, parallel=False))
    assert spec.tokenizer is not None
    encodings = spec.tokenizer.encode_batch_fast(texts, add_special_tokens=False)
    offsets = array("q", [0])
    flat_ids = array("i")
    append_off = offsets.append
    extend_ids = flat_ids.extend
    running = 0
    for enc in encodings:
        ids = enc.ids
        extend_ids(ids)
        running += len(ids)
        append_off(running)
    return (
        np.frombuffer(offsets, dtype=np.int64).copy(),
        np.frombuffer(flat_ids, dtype=np.int32).copy(),
    )


def _pack_bfd_into_words(
    raw_offsets: np.ndarray,
    content_i32: np.ndarray,
    seq_length: int,
    eos_id: int,
    alloc_fn: Callable[[int], tuple[np.ndarray, int, int | None]],
) -> tuple[np.ndarray | None, int, int | None, int, int, int]:
    """Pack one ``PACK_BATCH_ROWS`` window with exact TRL BFD order into the buffer returned by ``alloc_fn``."""
    n_docs = len(raw_offsets) - 1
    if n_docs <= 0:
        return None, 0, 0, 0, 0, 0

    base = int(raw_offsets[0])
    rel_starts = raw_offsets[:-1] - base
    raw_lens = raw_offsets[1:] - raw_offsets[:-1]
    copy_lens = np.minimum(raw_lens, seq_length)
    has_eos = raw_lens < seq_length
    doc_lens = (copy_lens + has_eos).astype(np.int32)

    order = np.argsort(-doc_lens, kind="stable")
    sorted_lens = doc_lens[order].tolist()
    sorted_indices = order.tolist()

    segment_tree = SegmentTree(seq_length)
    segment_tree.add(seq_length)
    space_to_bin: dict[int, deque[list[int]]] = defaultdict(deque)
    bins_ids: list[list[int]] = []
    bins_lens: list[int] = []

    for length, doc_idx in zip(sorted_lens, sorted_indices, strict=True):
        space = segment_tree.search(length)
        if space < seq_length:
            entry = space_to_bin[space].popleft()
            bin_pos = entry[0]
            bins_ids[bin_pos].append(doc_idx)
            bins_lens[bin_pos] += length
        else:
            bin_pos = len(bins_ids)
            bins_ids.append([doc_idx])
            bins_lens.append(length)
            entry = [bin_pos]
        if space < seq_length and not space_to_bin[space]:
            segment_tree.remove(space)
        rem = space - length
        space_to_bin[rem].append(entry)
        if rem > 0:
            segment_tree.add(rem)

    num_bins = len(bins_ids)
    total_tokens = sum(bins_lens)
    take_order = [doc_idx for doc_ids in bins_ids for doc_idx in doc_ids]
    bin_doc_counts = [len(doc_ids) for doc_ids in bins_ids]

    words = (num_bins + 1) + total_tokens + (num_bins + 1) + n_docs
    dst, cursor, position = alloc_fn(words)

    p0 = num_bins + 1
    p1 = p0 + total_tokens
    p2 = p1 + (num_bins + 1)

    id_offs = dst[:p0]
    flat_ids = dst[p0:p1]
    seq_offs = dst[p1:p2]
    flat_seq_lens = dst[p2:]

    id_offs[0] = 0
    np.cumsum(np.asarray(bins_lens, dtype=np.int32), dtype=np.int32, out=id_offs[1:])
    seq_offs[0] = 0
    np.cumsum(np.asarray(bin_doc_counts, dtype=np.int32), dtype=np.int32, out=seq_offs[1:])

    perm = np.asarray(take_order, dtype=np.int64)
    flat_seq_lens[:] = doc_lens[perm]

    starts_list = rel_starts[perm].tolist()
    raw_lens_list = raw_lens[perm].tolist()
    src = content_i32[base:]
    write_pos = 0
    for s_off, r_len in zip(starts_list, raw_lens_list, strict=True):
        if r_len < seq_length:
            if r_len:
                flat_ids[write_pos : write_pos + r_len] = src[s_off : s_off + r_len]
                write_pos += r_len
            flat_ids[write_pos] = eos_id
            write_pos += 1
        else:
            flat_ids[write_pos : write_pos + seq_length] = src[s_off : s_off + seq_length]
            write_pos += seq_length

    return dst, cursor, position, num_bins, total_tokens, n_docs


def _pack_bfd_window_into_arena(
    raw_offsets: np.ndarray,
    content_i32: np.ndarray,
    seq_length: int,
    eos_id: int,
    arena: mmap.mmap,
    cursor: int,
    arena_end: int,
    spill_path: Path,
) -> tuple[int, int, int, int, int]:
    """Pack one ``PACK_BATCH_ROWS`` window with exact TRL BFD order directly into ``arena``."""
    dst, cursor, position, num_bins, total_tokens, n_docs = _pack_bfd_into_words(
        raw_offsets,
        content_i32,
        seq_length,
        eos_id,
        lambda words: _allocate_arena_words(arena, cursor, arena_end, words),
    )
    if dst is None:
        return cursor, 0, 0, 0, 0
    if position is None:
        position = _spill_words(dst, spill_path)
    return cursor, position, num_bins, total_tokens, n_docs


def _pack_bfd_window_to_batch(
    raw_offsets: np.ndarray,
    content_i32: np.ndarray,
    seq_length: int,
    eos_id: int,
    scratch: np.ndarray,
    schema: pa.Schema,
) -> tuple[pa.RecordBatch | None, np.ndarray, int]:
    """Pack one ``PACK_BATCH_ROWS`` window into reusable ``scratch`` and wrap as a zero-copy ``RecordBatch``."""
    holder = [scratch]

    def alloc_scratch(words: int) -> tuple[np.ndarray, int, int]:
        buf = holder[0]
        if len(buf) < words:
            buf = np.empty(max(words, len(buf) * 2), dtype=np.int32)
            holder[0] = buf
        return buf[:words], words, 0

    dst, _, _, num_bins, total_tokens, num_docs = _pack_bfd_into_words(
        raw_offsets, content_i32, seq_length, eos_id, alloc_scratch
    )
    scratch = holder[0]
    if dst is None or num_bins == 0:
        return None, scratch, 0

    b_id_offs = (num_bins + 1) * _INT32_BYTES
    b_id_vals = total_tokens * _INT32_BYTES
    b_seq_offs = (num_bins + 1) * _INT32_BYTES
    b_seq_vals = num_docs * _INT32_BYTES

    raw_buf = pa.py_buffer(dst)
    id_vals = pa.Array.from_buffers(pa.int32(), total_tokens, [None, raw_buf.slice(b_id_offs, b_id_vals)])
    seq_vals = pa.Array.from_buffers(
        pa.int32(), num_docs, [None, raw_buf.slice(b_id_offs + b_id_vals + b_seq_offs, b_seq_vals)]
    )
    id_col = pa.ListArray.from_buffers(
        _LIST_INT32_TYPE, num_bins, [None, raw_buf.slice(0, b_id_offs)], children=[id_vals]
    )
    seq_col = pa.ListArray.from_buffers(
        _LIST_INT32_TYPE, num_bins, [None, raw_buf.slice(b_id_offs + b_id_vals, b_seq_offs)], children=[seq_vals]
    )
    return pa.RecordBatch.from_arrays([id_col, seq_col], schema=schema), scratch, num_bins


def _partition_contiguous_windows(windows: tuple[ParquetRowWindow, ...], workers: int) -> list[tuple[int, int]]:
    """Split ``0..len(windows)`` into ``min(workers, len(windows))`` non-empty contiguous byte-balanced spans."""
    total = len(windows)
    count = min(max(1, workers), total)
    if count == 1:
        return [(0, total)]
    weights = [max(1, win.estimated_bytes) for win in windows]
    low, high = max(weights), sum(weights)
    while low < high:
        mid = (low + high) // 2
        spans_used = 1
        acc = 0
        for weight in weights:
            if acc + weight > mid:
                spans_used += 1
                acc = weight
            else:
                acc += weight
        if spans_used <= count:
            high = mid
        else:
            low = mid + 1

    reversed_spans: list[tuple[int, int]] = []
    end = total
    rem = count - 1
    acc = 0
    for idx in range(total - 1, -1, -1):
        weight = weights[idx]
        if idx < rem or (acc > 0 and acc + weight > low and idx >= rem):
            reversed_spans.append((idx + 1, end))
            end = idx + 1
            rem -= 1
            acc = weight
        else:
            acc += weight
            if idx == rem and rem > 0:
                reversed_spans.append((idx, end))
                end = idx
                rem -= 1
                acc = 0
    if end > 0:
        reversed_spans.append((0, end))
    reversed_spans.reverse()
    return reversed_spans


def _write_tokenized_slice_into_arena(
    raw_offsets: np.ndarray,
    content_i32: np.ndarray,
    cap: int | None,
    eos_id: int | None,
    arena: mmap.mmap,
    cursor: int,
    arena_end: int,
    spill_path: Path,
) -> tuple[int, int, int, int]:
    """Write unpacked ``input_ids`` offsets and values for one Parquet slice directly into ``arena``."""
    n_in = len(raw_offsets) - 1
    if n_in <= 0:
        return cursor, 0, 0, 0
    base = int(raw_offsets[0])
    starts = raw_offsets[:-1] - base
    lengths = raw_offsets[1:] - raw_offsets[:-1]
    src = content_i32[base:]

    if cap is None or int(lengths.max()) <= cap:
        raw_tokens = int(raw_offsets[n_in]) - base
        if eos_id is not None:
            total_tokens = raw_tokens + n_in
            dst, cursor, position = _allocate_arena_words(arena, cursor, arena_end, n_in + 1 + total_tokens)
            offs, ids = dst[: n_in + 1], dst[n_in + 1 :]
            offs[:] = (raw_offsets - base) + np.arange(n_in + 1, dtype=np.int64)
            if raw_tokens == 0:
                ids.fill(eos_id)
            else:
                ends = offs[1:] - 1
                mask = np.ones(total_tokens, dtype=bool)
                mask[ends] = False
                ids[mask] = src[:raw_tokens]
                ids[ends] = eos_id
            if position is None:
                position = _spill_words(dst, spill_path)
            return cursor, position, total_tokens, n_in

        kept_lens = lengths[lengths > 0]
        n_out = len(kept_lens)
        if n_out == 0:
            return cursor, 0, 0, 0
        dst, cursor, position = _allocate_arena_words(arena, cursor, arena_end, n_out + 1 + raw_tokens)
        offs, ids = dst[: n_out + 1], dst[n_out + 1 :]
        offs[0] = 0
        np.cumsum(kept_lens, dtype=np.int32, out=offs[1:])
        ids[:] = src[:raw_tokens]
        if position is None:
            position = _spill_words(dst, spill_path)
        return cursor, position, raw_tokens, n_out

    kept = np.minimum(lengths, cap)
    if eos_id is None:
        valid = kept > 0
        starts = starts[valid]
        kept = kept[valid]
    n_out = len(kept)
    if n_out == 0:
        return cursor, 0, 0, 0
    out_lens = kept + (1 if eos_id is not None else 0)
    total_tokens = int(out_lens.sum())
    dst, cursor, position = _allocate_arena_words(arena, cursor, arena_end, n_out + 1 + total_tokens)
    offs, ids = dst[: n_out + 1], dst[n_out + 1 :]
    offs[0] = 0
    np.cumsum(out_lens, dtype=np.int32, out=offs[1:])
    write_pos = 0
    for s_off, k_len in zip(starts.tolist(), kept.tolist(), strict=True):
        if k_len:
            ids[write_pos : write_pos + k_len] = src[s_off : s_off + k_len]
            write_pos += k_len
        if eos_id is not None:
            ids[write_pos] = eos_id
            write_pos += 1
    if position is None:
        position = _spill_words(dst, spill_path)
    return cursor, position, total_tokens, n_out


def _fit_pipe_capacity(fd: int) -> int:
    get_sz = getattr(fcntl, "F_GETPIPE_SZ", None)
    if get_sz is None:
        return 16_384
    capacity = fcntl.fcntl(fd, get_sz)
    set_sz = getattr(fcntl, "F_SETPIPE_SZ", None)
    if set_sz is not None and capacity < _BATCH_PIPE_BYTES:
        with suppress(PermissionError, OSError):
            capacity = fcntl.fcntl(fd, set_sz, _BATCH_PIPE_BYTES)
    return min(capacity, _BATCH_PIPE_BYTES)


@contextmanager
def _queue_ordered_task_ids(ordered_ids: list[int]) -> Iterator[int]:
    work, sender = os.pipe()
    try:
        try:
            max_tasks = max(1, _fit_pipe_capacity(sender) // _TASK_ID.size)
            if len(ordered_ids) > max_tasks:
                raise ValueError(f"Task count {len(ordered_ids)} exceeds pipe capacity {max_tasks}")
            payload = array("I", ordered_ids).tobytes()
            os.set_blocking(work, False)
            os.set_blocking(sender, False)
            if os.write(sender, payload) != len(payload):
                raise RuntimeError("Could not queue all Parquet worker task IDs")
        finally:
            os.close(sender)
        yield work
    finally:
        os.close(work)


def _reap_workers(pending: Iterable[int]) -> None:
    for pid in pending:
        with suppress(ChildProcessError):
            if os.waitpid(pid, os.WNOHANG)[0] == 0:
                with suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)


def _run_fork_worker_pool(
    workers: int,
    ordered_ids: list[int],
    arena: mmap.mmap,
    slot_bytes: int,
    worker_bytes: int,
    spill_paths: list[Path],
    spec: _WorkerEncoderSpec,
    run_worker_task: Callable[[int, int, mmap.mmap, int, int, Path, ParquetWorkerCache], tuple[int, bool]],
    on_workers_running: Callable[[], None] | None = None,
) -> bool:
    """Run ``ordered_ids`` across ``workers`` forked processes; returns ``False`` if ``abort_flag`` was tripped."""
    with _queue_ordered_task_ids(ordered_ids) as work:
        pending: set[int] = set()
        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            for worker_idx, spill_path in enumerate(spill_paths[:workers]):
                arena_start = slot_bytes + worker_idx * worker_bytes
                arena_end = arena_start + worker_bytes
                pid = os.fork()
                if pid == 0:
                    code = 1
                    try:
                        os.environ["RAYON_NUM_THREADS"] = "1"
                        os.environ["TOKENIZERS_PARALLELISM"] = "false"
                        _prepare_worker_encoder(spec)
                        cache = ParquetWorkerCache(dict_pages={})
                        cursor = arena_start
                        while True:
                            if _U32.unpack_from(arena, 0)[0] != 0:
                                code = 0
                                break
                            try:
                                raw_id = os.read(work, _TASK_ID.size)
                            except BlockingIOError:
                                code = 0
                                break
                            if not raw_id:
                                code = 0
                                break
                            (task_id,) = _TASK_ID.unpack(raw_id)
                            cursor, ok = run_worker_task(
                                worker_idx, task_id, arena, cursor, arena_end, spill_path, cache
                            )
                            if not ok:
                                _U32.pack_into(arena, 0, 1)
                                code = 0
                                break
                    except BaseException as exc:
                        os.write(2, f"Packed text worker {worker_idx}: {type(exc).__name__}: {exc}\n".encode())
                    finally:
                        os._exit(code)
                pending.add(pid)

            if on_workers_running is not None:
                on_workers_running()

            for pid in tuple(pending):
                _, status = os.waitpid(pid, 0)
                pending.remove(pid)
                if status:
                    raise RuntimeError(
                        f"Packed text worker {pid} exited with status {os.waitstatus_to_exitcode(status)}"
                    )
        finally:
            try:
                _reap_workers(pending)
            finally:
                if gc_enabled:
                    gc.enable()
    return _U32.unpack_from(arena, 0)[0] == 0


def _collect_packed_table_from_arena(arena: mmap.mmap, num_windows: int, spill_paths: list[Path]) -> pa.Table:
    """Build an in-memory ``pa.Table`` of zero-copy ``ListArray`` chunks over ``arena``."""
    with (
        memoryview(arena) as full_view,
        full_view[_HEADER_BYTES : _HEADER_BYTES + num_windows * _PACKED_SLOT.size] as slot_view,
    ):
        slots = list(_PACKED_SLOT.iter_unpack(slot_view))

    arena_buffer = pa.py_buffer(arena)
    spills: dict[int, pa.Buffer] = {}
    id_chunks: list[pa.Array] = []
    seq_chunks: list[pa.Array] = []
    for worker_tag, position, num_bins, total_tokens, num_docs in slots:
        if not worker_tag:
            raise RuntimeError("A packed text worker left a window unfinished")
        if not num_bins:
            continue
        worker_idx = worker_tag - 1
        buf = arena_buffer
        if position < 0:
            if worker_idx not in spills:
                with pa.memory_map(str(spill_paths[worker_idx])) as source:
                    spills[worker_idx] = source.read_buffer()
            buf = spills[worker_idx]
            position = -1 - position

        b_id_offs = (num_bins + 1) * _INT32_BYTES
        b_id_vals = total_tokens * _INT32_BYTES
        b_seq_offs = (num_bins + 1) * _INT32_BYTES
        b_seq_vals = num_docs * _INT32_BYTES

        id_vals = pa.Array.from_buffers(pa.int32(), total_tokens, [None, buf.slice(position + b_id_offs, b_id_vals)])
        seq_vals = pa.Array.from_buffers(
            pa.int32(), num_docs, [None, buf.slice(position + b_id_offs + b_id_vals + b_seq_offs, b_seq_vals)]
        )
        id_chunks.append(
            pa.ListArray.from_buffers(
                _LIST_INT32_TYPE, num_bins, [None, buf.slice(position, b_id_offs)], children=[id_vals]
            )
        )
        seq_chunks.append(
            pa.ListArray.from_buffers(
                _LIST_INT32_TYPE,
                num_bins,
                [None, buf.slice(position + b_id_offs + b_id_vals, b_seq_offs)],
                children=[seq_vals],
            )
        )
    if not id_chunks:
        raise ValueError("Cannot pack the train split: it has no rows.")
    return pa.Table.from_arrays(
        [
            pa.chunked_array(id_chunks, type=_LIST_INT32_TYPE),
            pa.chunked_array(seq_chunks, type=_LIST_INT32_TYPE),
        ],
        names=["input_ids", "seq_lengths"],
    )


def _collect_tokenized_table_from_arena(
    arena: mmap.mmap, num_tasks: int, spill_paths: list[Path], *, include_attention_mask: bool
) -> pa.Table:
    with (
        memoryview(arena) as full_view,
        full_view[_HEADER_BYTES : _HEADER_BYTES + num_tasks * _TOKEN_SLOT.size] as slot_view,
    ):
        slots = list(_TOKEN_SLOT.iter_unpack(slot_view))

    max_tokens = 0
    nonempty = False
    for worker_tag, _, tokens, rows in slots:
        if not worker_tag:
            raise RuntimeError("A text tokenizer worker left a slice unfinished")
        if rows:
            nonempty = True
            if tokens > max_tokens:
                max_tokens = tokens
    if not nonempty:
        cols = [pa.array([], type=_LIST_INT32_TYPE)]
        names = ["input_ids"]
        if include_attention_mask:
            cols.append(pa.array([], type=_LIST_INT8_TYPE))
            names.append("attention_mask")
        return pa.Table.from_arrays(cols, names=names)

    arena_buffer = pa.py_buffer(arena)
    ones = pa.py_buffer(np.ones(max_tokens, dtype=np.int8)) if include_attention_mask else None
    spills: dict[int, pa.Buffer] = {}
    id_chunks: list[pa.Array] = []
    mask_chunks: list[pa.Array] = []
    for worker_tag, position, tokens, rows in slots:
        if not rows:
            continue
        worker_idx = worker_tag - 1
        buf = arena_buffer
        if position < 0:
            if worker_idx not in spills:
                with pa.memory_map(str(spill_paths[worker_idx])) as source:
                    spills[worker_idx] = source.read_buffer()
            buf = spills[worker_idx]
            position = -1 - position
        off_bytes = (rows + 1) * _INT32_BYTES
        offsets = buf.slice(position, off_bytes)
        ids = buf.slice(position + off_bytes, tokens * _INT32_BYTES)
        id_vals = pa.Array.from_buffers(pa.int32(), tokens, [None, ids])
        id_chunks.append(pa.ListArray.from_buffers(_LIST_INT32_TYPE, rows, [None, offsets], children=[id_vals]))
        if ones is not None:
            mask_vals = pa.Array.from_buffers(pa.int8(), tokens, [None, ones.slice(0, tokens)])
            mask_chunks.append(pa.ListArray.from_buffers(_LIST_INT8_TYPE, rows, [None, offsets], children=[mask_vals]))
    if include_attention_mask:
        return pa.Table.from_arrays(
            [
                pa.chunked_array(id_chunks, type=_LIST_INT32_TYPE),
                pa.chunked_array(mask_chunks, type=_LIST_INT8_TYPE),
            ],
            names=["input_ids", "attention_mask"],
        )
    return pa.Table.from_arrays([pa.chunked_array(id_chunks, type=_LIST_INT32_TYPE)], names=["input_ids"])


def _open_pages_and_encoder_spec(
    parquet_path: str,
    total_rows: int,
    tokenizer: LocalTokenizer,
    config: PreprocessingConfig,
    *,
    truncate: bool,
    warm_vocab: bool,
) -> tuple[ParquetTextPages | None, _WorkerEncoderSpec | None]:
    """Overlap Parquet page indexing and vocab-size scan with ``gigatoken.Tokenizer`` Rust JSON loading."""
    can_overlap_gigatoken = (
        gigatoken is not None
        and tokenizer.supports_raw_tokenizer
        and not tokenizer.split_special_tokens
        and config.tokenizer_backend in ("hf", "gigatoken")
    )
    pages_box: list[ParquetTextPages | None] = [None]
    header_box: list[tuple[dict[str, Any], dict[int, Any], int | None] | None] = [None]
    error_box: list[BaseException] = []

    def run_side_prep() -> None:
        try:
            scanned = scan_parquet_text_pages(parquet_path, config.text_field)
            pages_box[0] = scanned
            if scanned is None:
                return
            inspected = tokenizer.inspect_raw_tokenizer_header()
            header_box[0] = inspected
            if warm_vocab and inspected is not None:
                tokenizer.resolve_vocab_size()
        except BaseException as exc:
            error_box.append(exc)

    preloaded_gt: Any | None = None
    if can_overlap_gigatoken:
        helper = Thread(target=run_side_prep)
        helper.start()
        try:
            preloaded_gt = find_gigatoken_encoder(tokenizer.tokenizer_json_path, split_special_tokens=False)
        finally:
            helper.join()
        if error_box:
            if pages_box[0] is not None:
                pages_box[0].close()
            raise error_box[0]
        pages = pages_box[0]
    else:
        pages = scan_parquet_text_pages(parquet_path, config.text_field)

    if pages is None:
        return None, None
    try:
        if pages.num_rows != total_rows:
            raise ValueError(f"{parquet_path} changed its row count after its footer was read")
        spec = _resolve_raw_encoder_spec(
            tokenizer,
            pages,
            config,
            truncate=truncate,
            preloaded_gigatoken=preloaded_gt,
            preinspected_header=header_box[0],
        )
        if spec is None:
            pages.close()
            return None, None
        return pages, spec
    except BaseException:
        pages.close()
        raise


def _stream_worker_windows_to_arrow(
    pages: ParquetTextPages,
    windows: tuple[ParquetRowWindow, ...],
    win_start: int,
    win_end: int,
    spec: _WorkerEncoderSpec,
    arrow_path: str,
    schema: pa.Schema,
    status_map: mmap.mmap | None,
) -> tuple[bool, int]:
    """Decode, tokenize, BFD-pack, and stream ``windows[win_start:win_end]`` directly into ``arrow_path``."""
    assert spec.eos_id is not None
    cache = ParquetWorkerCache(dict_pages={})
    scratch = np.empty(_INITIAL_SCRATCH_WORDS, dtype=np.int32)
    packed_rows = 0
    ok = True
    with pa.OSFile(arrow_path, "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
        for window_id in range(win_start, win_end):
            if status_map is not None and _U32.unpack_from(status_map, 0)[0] != 0:
                ok = False
                break
            win = windows[window_id]
            texts = decode_parquet_slices(pages, win.slices, cache)
            if len(texts) != win.expected_rows:
                if status_map is not None:
                    _U32.pack_into(status_map, 0, 1)
                ok = False
                break
            raw_offsets, content_i32 = _encode_flat_tokens(texts, spec)
            batch, scratch, num_bins = _pack_bfd_window_to_batch(
                raw_offsets, content_i32, spec.max_length, spec.eos_id, scratch, schema
            )
            if batch is not None:
                writer.write_batch(batch)
                packed_rows += num_bins
    if not ok:
        Path(arrow_path).unlink(missing_ok=True)
    return ok, packed_rows


def _bake_packed_parquet_windows_to_disk(
    dataset: LocalParquetDataset,
    tokenizer: LocalTokenizer,
    config: PreprocessingConfig,
    output_dir: str,
    split_name: str,
) -> int | None:
    """Stream packed Parquet windows straight to ``output_dir/<split>/data-*-of-*.arrow`` across forked workers."""
    if (
        dataset.is_materialized
        or not config.append_eos
        or config.packing_strategy != "bfd"
        or config.train_on_completions_only
    ):
        return None

    total_rows = len(dataset)
    if total_rows == 0:
        raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

    pages, spec = _open_pages_and_encoder_spec(
        dataset.parquet_path, total_rows, tokenizer, config, truncate=False, warm_vocab=True
    )
    if pages is None or spec is None:
        return None

    status_map: mmap.mmap | None = None
    try:
        if spec.eos_id is None:
            return None
        windows = build_parquet_row_windows(pages, PACK_BATCH_ROWS)
        if not windows:
            return None

        workers = min(resolve_map_num_proc(config.num_proc), len(windows))
        effective_workers = workers if (supports_text_fork(workers) and len(windows) > 1) else 1
        spans = _partition_contiguous_windows(windows, effective_workers)
        shard_count = len(spans)

        split_dir = os.path.join(output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        filenames = [f"data-{idx:05d}-of-{shard_count:05d}.arrow" for idx in range(shard_count)]
        arrow_paths = [os.path.join(split_dir, name) for name in filenames]
        schema = _PACKED_INT32_FEATURES.arrow_schema
        fingerprint = uuid.uuid4().hex[:16]
        info = DatasetInfo(features=_PACKED_INT32_FEATURES)

        op_label = f"[packing the {split_name} split] Main (rank 0)"
        logger.info(f"Tokenizing {split_name} split ({total_rows} examples)...")
        logger.info(f"{op_label}...")

        if shard_count > 1:
            status_bytes = _align_page(_HEADER_BYTES + shard_count * _WORKER_RESULT.size)
            status_map = mmap.mmap(-1, status_bytes, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
            pending: set[int] = set()
            gc_enabled = gc.isenabled()
            gc.disable()
            try:
                for worker_idx, (win_start, win_end) in enumerate(spans):
                    pid = os.fork()
                    if pid == 0:
                        code = 1
                        try:
                            os.environ["RAYON_NUM_THREADS"] = "1"
                            os.environ["TOKENIZERS_PARALLELISM"] = "false"
                            _prepare_worker_encoder(spec)
                            ok_worker, rows_worker = _stream_worker_windows_to_arrow(
                                pages,
                                windows,
                                win_start,
                                win_end,
                                spec,
                                arrow_paths[worker_idx],
                                schema,
                                status_map,
                            )
                            if ok_worker:
                                _WORKER_RESULT.pack_into(
                                    status_map, _HEADER_BYTES + worker_idx * _WORKER_RESULT.size, 1, rows_worker
                                )
                            code = 0
                        except BaseException as exc:
                            os.write(2, f"Packed text worker {worker_idx}: {type(exc).__name__}: {exc}\n".encode())
                        finally:
                            os._exit(code)
                    pending.add(pid)

                _warm_vocab_size(tokenizer)
                info.write_to_directory(split_dir)
                (Path(output_dir) / "dataset_dict.json").write_text(
                    json.dumps({"splits": [split_name]}), encoding="utf-8"
                )

                for pid in tuple(pending):
                    _, status = os.waitpid(pid, 0)
                    pending.remove(pid)
                    if status:
                        raise RuntimeError(
                            f"Packed text worker {pid} exited with status {os.waitstatus_to_exitcode(status)}"
                        )
            finally:
                try:
                    _reap_workers(pending)
                finally:
                    if gc_enabled:
                        gc.enable()

            if _U32.unpack_from(status_map, 0)[0] != 0:
                shutil.rmtree(split_dir, ignore_errors=True)
                (Path(output_dir) / "dataset_dict.json").unlink(missing_ok=True)
                return None

            total_packed_rows = 0
            for worker_idx in range(shard_count):
                done_tag, rows_worker = _WORKER_RESULT.unpack_from(
                    status_map, _HEADER_BYTES + worker_idx * _WORKER_RESULT.size
                )
                if not done_tag:
                    raise RuntimeError(f"Packed text worker {worker_idx} left its shard unfinished")
                total_packed_rows += rows_worker
        else:
            with _single_thread_tokenizer_env():
                _prepare_worker_encoder(spec)
                ok_single, total_packed_rows = _stream_worker_windows_to_arrow(
                    pages, windows, 0, len(windows), spec, arrow_paths[0], schema, None
                )
            if not ok_single:
                shutil.rmtree(split_dir, ignore_errors=True)
                return None
            _warm_vocab_size(tokenizer)
            info.write_to_directory(split_dir)
            (Path(output_dir) / "dataset_dict.json").write_text(json.dumps({"splits": [split_name]}), encoding="utf-8")

        if total_packed_rows == 0:
            shutil.rmtree(split_dir, ignore_errors=True)
            (Path(output_dir) / "dataset_dict.json").unlink(missing_ok=True)
            raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

        logger.info(f"{op_label} completed")
        report_rejected_rows(
            total_rows,
            total_rows,
            f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        )
        (Path(split_dir) / "state.json").write_text(
            json.dumps(
                {
                    "_data_files": [{"filename": name} for name in filenames],
                    "_fingerprint": fingerprint,
                    "_format_columns": None,
                    "_format_kwargs": {},
                    "_format_type": None,
                    "_output_all_columns": False,
                    "_split": split_name,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return total_packed_rows
    finally:
        pages.close()
        if status_map is not None:
            status_map.close()


def _execute_packed_parquet_windows_in_memory(
    dataset: LocalParquetDataset,
    tokenizer: LocalTokenizer,
    config: PreprocessingConfig,
    split_name: str,
) -> Dataset | None:
    """Run fused Parquet-page decode + tokenize + BFD pack into an in-memory Arrow ``Dataset``."""
    if (
        dataset.is_materialized
        or not config.append_eos
        or config.packing_strategy != "bfd"
        or config.train_on_completions_only
    ):
        return None

    total_rows = len(dataset)
    if total_rows == 0:
        raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

    pages, spec = _open_pages_and_encoder_spec(
        dataset.parquet_path, total_rows, tokenizer, config, truncate=False, warm_vocab=True
    )
    if pages is None or spec is None:
        return None

    arena: mmap.mmap | None = None
    keep_arena_open = False
    try:
        if spec.eos_id is None:
            return None
        windows = build_parquet_row_windows(pages, PACK_BATCH_ROWS)
        if not windows:
            return None

        workers = min(resolve_map_num_proc(config.num_proc), len(windows))
        ordered_ids = sorted(range(len(windows)), key=lambda idx: -windows[idx].estimated_bytes)
        if len(ordered_ids) > (_BATCH_PIPE_BYTES // _TASK_ID.size):
            return None

        op_label = f"[packing the {split_name} split] Main (rank 0)"
        logger.info(f"Tokenizing {split_name} split ({total_rows} examples)...")
        logger.info(f"{op_label}...")

        effective_workers = workers if (supports_text_fork(workers) and len(windows) > 1) else 1
        arena, slot_bytes, worker_bytes = _allocate_shared_arena(
            pages.total_uncompressed_bytes,
            pages.num_rows,
            effective_workers,
            len(windows),
            _PACKED_SLOT.size,
        )

        def run_window(
            worker_idx: int,
            window_id: int,
            shared_arena: mmap.mmap,
            cursor: int,
            arena_end: int,
            spill_path: Path,
            cache: ParquetWorkerCache,
        ) -> tuple[int, bool]:
            win: ParquetRowWindow = windows[window_id]
            texts = decode_parquet_slices(pages, win.slices, cache)
            if len(texts) != win.expected_rows:
                return cursor, False
            raw_offsets, content_i32 = _encode_flat_tokens(texts, spec)
            assert spec.eos_id is not None
            cursor, position, num_bins, total_tokens, num_docs = _pack_bfd_window_into_arena(
                raw_offsets,
                content_i32,
                spec.max_length,
                spec.eos_id,
                shared_arena,
                cursor,
                arena_end,
                spill_path,
            )
            _PACKED_SLOT.pack_into(
                shared_arena,
                _HEADER_BYTES + window_id * _PACKED_SLOT.size,
                worker_idx + 1,
                position,
                num_bins,
                total_tokens,
                num_docs,
            )
            return cursor, True

        with TemporaryDirectory(prefix="halo-pack-") as spill_dir:
            spills = [Path(spill_dir) / str(w) for w in range(effective_workers)]
            if effective_workers > 1:
                ok = _run_fork_worker_pool(
                    effective_workers,
                    ordered_ids,
                    arena,
                    slot_bytes,
                    worker_bytes,
                    spills,
                    spec,
                    run_window,
                    on_workers_running=lambda: _warm_vocab_size(tokenizer),
                )
            else:
                ok = True
                arena_end = slot_bytes + worker_bytes
                with _single_thread_tokenizer_env():
                    _prepare_worker_encoder(spec)
                    cache = ParquetWorkerCache(dict_pages={})
                    cursor = slot_bytes
                    for window_id in range(len(windows)):
                        cursor, step_ok = run_window(0, window_id, arena, cursor, arena_end, spills[0], cache)
                        if not step_ok:
                            ok = False
                            break
                if ok:
                    _warm_vocab_size(tokenizer)

            if not ok:
                return None

            logger.info(f"{op_label} completed")
            report_rejected_rows(
                total_rows,
                total_rows,
                f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
            )
            table = _collect_packed_table_from_arena(arena, len(windows), spills)
            keep_arena_open = True
            return Dataset(
                InMemoryTable(table),
                info=DatasetInfo(features=_PACKED_INT32_FEATURES),
                split=Split(split_name),
                fingerprint=uuid.uuid4().hex[:16],
            )
    finally:
        pages.close()
        if arena is not None and not keep_arena_open:
            arena.close()


def _warm_vocab_size(tokenizer: LocalTokenizer) -> None:
    tokenizer.resolve_vocab_size()


def bake_packed_parquet_split_to_disk(
    dataset: Any,
    tokenizer: Any,
    config: PreprocessingConfig,
    output_dir: str,
    split_name: str = "train",
) -> int | None:
    """Bake a single-shard packed ``mode='text'`` Parquet split straight to ``output_dir``; return packed row count."""
    if not (isinstance(dataset, LocalParquetDataset) and isinstance(tokenizer, LocalTokenizer)):
        return None
    return _bake_packed_parquet_windows_to_disk(dataset, tokenizer, config, output_dir, split_name)


def bake_packed_parquet_split_in_memory(
    dataset: Any,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset | None:
    """Bake a packed ``mode='text'`` Parquet split into a zero-copy in-memory ``Dataset``."""
    if not (isinstance(dataset, LocalParquetDataset) and isinstance(tokenizer, LocalTokenizer)):
        return None
    return _execute_packed_parquet_windows_in_memory(dataset, tokenizer, config, split_name)


def tokenize_local_parquet_dataset(
    dataset: Any,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str,
    *,
    include_attention_mask: bool,
) -> Dataset | None:
    """Tokenize a ``LocalParquetDataset`` with ``LocalTokenizer`` via forked page streaming into ``MAP_SHARED``."""
    if not (isinstance(dataset, LocalParquetDataset) and isinstance(tokenizer, LocalTokenizer)):
        return None
    if dataset.is_materialized:
        return None
    total_rows = len(dataset)
    if total_rows == 0:
        return None

    pages, spec = _open_pages_and_encoder_spec(
        dataset.parquet_path, total_rows, tokenizer, config, truncate=not config.pack_sequences, warm_vocab=False
    )
    if pages is None or spec is None:
        return None

    arena: mmap.mmap | None = None
    keep_arena_open = False
    try:
        slices = pages.slices
        if not slices:
            return None
        cap = None if not spec.truncate else max(0, spec.max_length - int(spec.eos_id is not None))
        workers = min(resolve_map_num_proc(config.num_proc), len(slices))
        num_tasks = min(len(slices), _BATCH_PIPE_BYTES // _TASK_ID.size)
        effective_workers = workers if (supports_text_fork(workers) and num_tasks > 1) else 1

        arena, slot_bytes, worker_bytes = _allocate_shared_arena(
            pages.total_uncompressed_bytes,
            pages.num_rows,
            effective_workers,
            num_tasks,
            _TOKEN_SLOT.size,
        )

        def run_slice_task(
            worker_idx: int,
            task_id: int,
            shared_arena: mmap.mmap,
            cursor: int,
            arena_end: int,
            spill_path: Path,
            cache: ParquetWorkerCache,
        ) -> tuple[int, bool]:
            s_start = (task_id * len(slices)) // num_tasks
            s_end = ((task_id + 1) * len(slices)) // num_tasks
            texts = decode_parquet_slices(pages, slices[s_start:s_end], cache)
            if not texts:
                _TOKEN_SLOT.pack_into(
                    shared_arena, _HEADER_BYTES + task_id * _TOKEN_SLOT.size, worker_idx + 1, 0, 0, 0
                )
                return cursor, True
            raw_offsets, content_i32 = _encode_flat_tokens(texts, spec)
            cursor, position, tokens, kept_rows = _write_tokenized_slice_into_arena(
                raw_offsets,
                content_i32,
                cap,
                spec.eos_id,
                shared_arena,
                cursor,
                arena_end,
                spill_path,
            )
            _TOKEN_SLOT.pack_into(
                shared_arena,
                _HEADER_BYTES + task_id * _TOKEN_SLOT.size,
                worker_idx + 1,
                position,
                tokens,
                kept_rows,
            )
            return cursor, True

        op_label = f"[map operation (tokenizing {split_name})] Main (rank 0)"
        logger.info(f"{op_label}...")
        with TemporaryDirectory(prefix="halo-tok-") as spill_dir:
            spills = [Path(spill_dir) / str(w) for w in range(effective_workers)]
            ordered_ids = list(range(num_tasks))
            if effective_workers > 1:
                _run_fork_worker_pool(
                    effective_workers,
                    ordered_ids,
                    arena,
                    slot_bytes,
                    worker_bytes,
                    spills,
                    spec,
                    run_slice_task,
                )
            else:
                arena_end = slot_bytes + worker_bytes
                with _single_thread_tokenizer_env():
                    _prepare_worker_encoder(spec)
                    cache = ParquetWorkerCache(dict_pages={})
                    cursor = slot_bytes
                    for task_id in ordered_ids:
                        cursor, _ = run_slice_task(0, task_id, arena, cursor, arena_end, spills[0], cache)

            logger.info(f"{op_label} completed")
            table = _collect_tokenized_table_from_arena(
                arena, num_tasks, spills, include_attention_mask=include_attention_mask
            )
            if table.num_rows == 0:
                return None
            keep_arena_open = True
            report_rejected_rows(
                total_rows,
                table.num_rows,
                f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
            )
            features = Features(
                {
                    "input_ids": Sequence(Value("int32")),
                    **({"attention_mask": Sequence(Value("int8"))} if include_attention_mask else {}),
                }
            )
            return Dataset(
                InMemoryTable(table),
                info=DatasetInfo(features=features),
                split=Split(split_name),
                fingerprint=uuid.uuid4().hex[:16],
            )
    finally:
        pages.close()
        if arena is not None and not keep_arena_open:
            arena.close()
