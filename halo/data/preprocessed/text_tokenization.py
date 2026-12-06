"""Encode raw text in forked page-streaming workers or isolated, memory-mapped Arrow shards."""

import fcntl
import gc
import json
import mmap
import os
import shutil
import signal
import sys
from array import array
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory
from threading import Thread, active_count
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from halo.data.pipeline.text_tokenizer_worker import TEXT_TOKEN_SCHEMA, finish_text_ids
from halo.data.preprocessed.parquet_pages import ParquetPageSlice, ParquetTextPages, decode_parquet_page

try:
    import gigatoken
except ImportError:
    gigatoken = None

_WORKER_SCRIPT = Path(__file__).resolve().parents[1] / "pipeline" / "text_tokenizer_worker.py"
_FORK_BATCH_ROWS = 256
_MIN_FORK_ROWS = 2000
_BATCH_PIPE_BYTES = 65536
_PAGE_ALIGN = 4096
_MIN_WORKER_ARENA_BYTES = 4096
_MAX_TOTAL_ARENA_BYTES = 1 << 30
_DIRECT_GIGATOKEN_MIN_BYTES = 1 << 20
_BATCH_ID = Struct("=I")
_BATCH_SLOT = Struct("=IqII")
_INT32_BYTES = 4
_MAX_INT32 = int(np.iinfo(np.int32).max)
_MAX_SPECIAL_PROBES = 8
_CORPUS_PROBE_CHARS = 256
_ID_LIST_TYPE = TEXT_TOKEN_SCHEMA.field("input_ids").type
_MASK_LIST_TYPE = TEXT_TOKEN_SCHEMA.field("attention_mask").type
_EQUIVALENCE_PROBES = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)


@dataclass(frozen=True)
class _Utf8Chunk:
    offsets: memoryview
    values: memoryview
    validity: memoryview | None
    offset: int

    def append_texts(self, texts: list[str], start: int, end: int) -> None:
        offsets, values, validity = self.offsets, self.values, self.validity
        for row in range(self.offset + start, self.offset + end):
            first, last = offsets[row], offsets[row + 1]
            if first != last and (validity is None or validity[row >> 3] & (1 << (row & 7))):
                texts.append(str(values[first:last], "utf-8"))


@dataclass(frozen=True)
class _EncoderSpec:
    tokenizer: Tokenizer | None
    gigatoken_encoder: Any | None
    cap: int | None
    eos_id: int | None
    split_special_tokens: bool


@contextmanager
def _run_in_thread(fn: Callable[..., Any], *args: Any) -> Iterator[Future[Any]]:
    result: Future[Any] = Future()

    def run() -> None:
        try:
            result.set_result(fn(*args))
        except BaseException as exc:
            result.set_exception(exc)

    worker = Thread(target=run)
    worker.start()
    try:
        yield result
    finally:
        worker.join()


def _read_parquet_column(path: str, column: str) -> pa.ChunkedArray:
    return pq.read_table(path, columns=[column], memory_map=True, use_threads=False)[column]


@contextmanager
def open_parquet_text(path: str, column: str) -> Iterator[Future[pa.ChunkedArray]]:
    """Start a one-column read whose thread joins at context exit."""
    with _run_in_thread(_read_parquet_column, path, column) as result:
        yield result


@contextmanager
def open_raw_tokenizer(path: str) -> Iterator[Future[Tokenizer]]:
    """Load a local ``tokenizer.json`` on a helper thread that joins at context exit."""
    with _run_in_thread(Tokenizer.from_file, path) as result:
        yield result


def find_gigatoken_encoder(tokenizer_json_path: Path, *, split_special_tokens: bool) -> Any | None:
    """Load a raw ``gigatoken.Tokenizer`` when installed and compatible with special-token matching."""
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
    return np.asarray(raw_offsets, dtype=np.int64), raw_content


def _as_int32_tokens(raw_content: np.ndarray) -> np.ndarray:
    if raw_content.dtype == np.uint32:
        return raw_content.view(np.int32)
    return np.asarray(raw_content, dtype=np.int32)


def _first_nonempty_sample(texts: pa.ChunkedArray | str | None) -> str | None:
    if texts is None or isinstance(texts, str):
        return texts[:_CORPUS_PROBE_CHARS] if texts else None
    if not (pa.types.is_string(texts.type) or pa.types.is_large_string(texts.type)):
        return None
    for chunk in texts.chunks:
        for index in range(min(len(chunk), 64)):
            value = chunk[index].as_py()
            if value:
                return value[:_CORPUS_PROBE_CHARS]
    return None


def _is_bytelevel_pre_tokenizer(pre_tokenizer: Any) -> bool:
    if not isinstance(pre_tokenizer, dict):
        return False
    kind = pre_tokenizer.get("type")
    if kind == "ByteLevel":
        return True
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
    exact_specials = [
        (tok_id, added[tok_id].content)
        for tok_id in sorted(added)
        if added[tok_id].special
        and added[tok_id].content
        and not added[tok_id].lstrip
        and not added[tok_id].rstrip
        and not added[tok_id].single_word
        and not added[tok_id].normalized
    ][:_MAX_SPECIAL_PROBES]
    probes = [*(content for _, content in exact_specials), *_EQUIVALENCE_PROBES]
    try:
        raw_offsets, raw_content = _gigatoken_arrays(gigatoken_encoder.encode_batch(probes, parallel=False))
    except Exception:
        return False
    if len(raw_offsets) != len(probes) + 1 or len(raw_content) == 0 or int(raw_content.max()) > _MAX_INT32:
        return False
    content_i32 = _as_int32_tokens(raw_content)
    for index, (expected_id, _) in enumerate(exact_specials):
        start, end = int(raw_offsets[index]), int(raw_offsets[index + 1])
        if end - start != 1 or int(content_i32[start]) != expected_id:
            return False
    base = len(exact_specials)
    return all(
        int(raw_offsets[base + idx + 1]) > int(raw_offsets[base + idx]) for idx in range(len(_EQUIVALENCE_PROBES))
    )


def supports_gigatoken_encoder(
    gigatoken_encoder: Any, backend: Tokenizer, texts: pa.ChunkedArray | str | None
) -> bool:
    """Check that ``gigatoken_encoder`` emits the exact raw token IDs of ``backend`` on probes."""
    if backend.get_vocab_size(with_added_tokens=True) > _MAX_INT32:
        return False
    probes = list(_EQUIVALENCE_PROBES)
    added = backend.get_added_tokens_decoder()
    specials = [added[key].content for key in sorted(added) if added[key].special]
    if specials:
        probes.append(" text between ".join(specials[:_MAX_SPECIAL_PROBES]))
    sample = _first_nonempty_sample(texts)
    if sample is not None:
        probes.append(sample)
    backend.no_truncation()
    backend.no_padding()
    backend.encode_special_tokens = False
    try:
        raw_offsets, raw_content = _gigatoken_arrays(gigatoken_encoder.encode_batch(probes, parallel=False))
    except Exception:
        return False
    if len(raw_offsets) != len(probes) + 1:
        return False
    content_i32 = _as_int32_tokens(raw_content)
    expected = backend.encode_batch_fast(probes, add_special_tokens=False)
    return all(
        content_i32[int(raw_offsets[index]) : int(raw_offsets[index + 1])].tolist() == encoding.ids
        for index, encoding in enumerate(expected)
    )


def supports_text_fork(workers: int) -> bool:
    """Fork multiple workers only on Linux and from a single Python thread."""
    return sys.platform == "linux" and workers > 1 and active_count() == 1


def _utf8_chunks(texts: pa.ChunkedArray) -> tuple[list[_Utf8Chunk], list[int], int]:
    chunks, starts, total_bytes = [], [0], 0
    offset_type = "q" if pa.types.is_large_string(texts.type) else "i"
    for chunk in texts.chunks:
        if not len(chunk):
            continue
        validity, offsets, values = chunk.buffers()
        offsets = memoryview(offsets).cast(offset_type)
        total_bytes += offsets[chunk.offset + len(chunk)] - offsets[chunk.offset]
        chunks.append(
            _Utf8Chunk(offsets, memoryview(values), None if validity is None else memoryview(validity), chunk.offset)
        )
        starts.append(starts[-1] + len(chunk))
    return chunks, starts, total_bytes


def _read_text_batch(chunks: list[_Utf8Chunk], starts: list[int], start: int, end: int) -> list[str]:
    texts: list[str] = []
    index = bisect_right(starts, start) - 1
    while start < end:
        stop = min(end, starts[index + 1])
        chunks[index].append_texts(texts, start - starts[index], stop - starts[index])
        start = stop
        index += 1
    return texts


def _align_page(size: int) -> int:
    return ((max(size, 1) + _PAGE_ALIGN - 1) // _PAGE_ALIGN) * _PAGE_ALIGN


def _allocate_shared_arena(total_bytes: int, rows: int, workers: int, num_tasks: int) -> tuple[mmap.mmap, int, int]:
    slot_bytes = _align_page(num_tasks * _BATCH_SLOT.size)
    raw_share = (total_bytes + rows * 8) // workers
    worker_bytes = _align_page(min(max(_MIN_WORKER_ARENA_BYTES, 2 * raw_share), _MAX_TOTAL_ARENA_BYTES // workers))
    arena = mmap.mmap(-1, slot_bytes + workers * worker_bytes, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
    return arena, slot_bytes, worker_bytes


def _allocate_batch_words(
    arena: mmap.mmap, cursor: int, arena_end: int, words: int
) -> tuple[np.ndarray, int, int | None]:
    size = words * _INT32_BYTES
    if cursor + size <= arena_end:
        return np.frombuffer(arena, dtype=np.int32, count=words, offset=cursor), cursor + size, cursor
    return np.empty(words, dtype=np.int32), cursor, None


def _spill_batch_bytes(spill_path: Path, payload: memoryview) -> int:
    with spill_path.open("ab") as spill:
        position = -1 - spill.tell()
        spill.write(payload)
    return position


def _finish_batch_buffer(
    dst: np.ndarray, cursor: int, position: int | None, spill_path: Path, tokens: int, rows: int
) -> tuple[int, int, int, int]:
    if position is None:
        with memoryview(dst) as view, view.cast("B") as byte_view:
            position = _spill_batch_bytes(spill_path, byte_view)
    return cursor, position, tokens, rows


def _write_gigatoken_batch(
    texts: list[str],
    encoder: Any,
    cap: int | None,
    eos_id: int | None,
    arena: mmap.mmap,
    cursor: int,
    arena_end: int,
    spill_path: Path,
) -> tuple[int, int, int, int]:
    raw_offsets, raw_content = _gigatoken_arrays(encoder.encode_batch(texts, parallel=False))
    n_in = len(raw_offsets) - 1
    if n_in <= 0:
        return cursor, 0, 0, 0
    content_i32 = _as_int32_tokens(raw_content)
    starts = raw_offsets[:-1]
    lengths = raw_offsets[1:] - starts
    if cap is None or int(lengths.max()) <= cap:
        base = int(raw_offsets[0])
        raw_tokens = int(raw_offsets[n_in]) - base
        if eos_id is not None:
            total_tokens = raw_tokens + n_in
            dst, cursor, position = _allocate_batch_words(arena, cursor, arena_end, n_in + 1 + total_tokens)
            offs, ids = dst[: n_in + 1], dst[n_in + 1 :]
            offs[:] = raw_offsets - base + np.arange(n_in + 1, dtype=np.int64)
            if raw_tokens == 0:
                ids.fill(eos_id)
            else:
                ends = offs[1:] - 1
                mask = np.ones(total_tokens, dtype=bool)
                mask[ends] = False
                ids[mask] = content_i32[base : base + raw_tokens]
                ids[ends] = eos_id
            return _finish_batch_buffer(dst, cursor, position, spill_path, total_tokens, n_in)

        kept_lens = lengths[lengths > 0]
        n_out = len(kept_lens)
        if n_out == 0:
            return cursor, 0, 0, 0
        dst, cursor, position = _allocate_batch_words(arena, cursor, arena_end, n_out + 1 + raw_tokens)
        offs = dst[: n_out + 1]
        offs[0] = 0
        np.cumsum(kept_lens, dtype=np.int32, out=offs[1:])
        dst[n_out + 1 :] = content_i32[base : base + raw_tokens]
        return _finish_batch_buffer(dst, cursor, position, spill_path, raw_tokens, n_out)

    kept = np.minimum(lengths, cap)
    final = kept + int(eos_id is not None)
    if eos_id is None:
        valid = final > 0
        starts, kept, final = starts[valid], kept[valid], final[valid]
    n_out = len(final)
    if n_out == 0:
        return cursor, 0, 0, 0
    total_tokens = int(final.sum())
    dst, cursor, position = _allocate_batch_words(arena, cursor, arena_end, n_out + 1 + total_tokens)
    offs, ids = dst[: n_out + 1], dst[n_out + 1 :]
    offs[0] = 0
    np.cumsum(final, dtype=np.int32, out=offs[1:])
    nonempty = kept > 0
    if np.any(nonempty):
        s_nz, k_nz = starts[nonempty], kept[nonempty]
        m_kept = int(k_nz.sum())
        steps = np.ones(m_kept, dtype=np.int64)
        steps[0] = s_nz[0]
        if len(s_nz) > 1:
            steps[np.cumsum(k_nz)[:-1]] = s_nz[1:] - (s_nz[:-1] + k_nz[:-1] - 1)
        gathered = content_i32[np.cumsum(steps)]
        if eos_id is None:
            ids[:] = gathered
        else:
            ends = offs[1:] - 1
            mask = np.ones(total_tokens, dtype=bool)
            mask[ends] = False
            ids[mask] = gathered
            ids[ends] = eos_id
    elif eos_id is not None:
        ids.fill(eos_id)
    return _finish_batch_buffer(dst, cursor, position, spill_path, total_tokens, n_out)


def _write_tokenizers_batch(
    texts: list[str],
    tokenizer: Tokenizer,
    cap: int | None,
    eos_id: int | None,
    arena: mmap.mmap,
    cursor: int,
    arena_end: int,
    spill_path: Path,
) -> tuple[int, int, int, int]:
    offsets, ids = array("i", [0]), array("i")
    for encoding in tokenizer.encode_batch_fast(texts, add_special_tokens=False):
        row = finish_text_ids(encoding.ids, cap, eos_id)
        if row:
            ids.fromlist(row)
            offsets.append(len(ids))
    rows = len(offsets) - 1
    if not rows:
        return cursor, 0, 0, 0
    with (
        memoryview(offsets) as off_mv,
        off_mv.cast("B") as offset_bytes,
        memoryview(ids) as id_mv,
        id_mv.cast("B") as token_bytes,
    ):
        size = offset_bytes.nbytes + token_bytes.nbytes
        if cursor + size <= arena_end:
            position = cursor
            arena[cursor : cursor + offset_bytes.nbytes] = offset_bytes
            arena[cursor + offset_bytes.nbytes : cursor + size] = token_bytes
            return cursor + size, position, len(ids), rows
        with spill_path.open("ab") as spill:
            position = -1 - spill.tell()
            spill.write(offset_bytes)
            spill.write(token_bytes)
        return cursor, position, len(ids), rows


def _prepare_worker_backend(spec: _EncoderSpec) -> None:
    if spec.gigatoken_encoder is None:
        if spec.tokenizer is None:
            raise RuntimeError("Text tokenizer worker received neither gigatoken nor tokenizers backend")
        spec.tokenizer.no_truncation()
        spec.tokenizer.no_padding()
        spec.tokenizer.encode_special_tokens = spec.split_special_tokens


def _encode_texts_into_slot(
    texts: list[str],
    spec: _EncoderSpec,
    arena: mmap.mmap,
    cursor: int,
    arena_end: int,
    spill_path: Path,
) -> tuple[int, int, int, int]:
    if not texts:
        return cursor, 0, 0, 0
    if spec.gigatoken_encoder is not None:
        return _write_gigatoken_batch(
            texts, spec.gigatoken_encoder, spec.cap, spec.eos_id, arena, cursor, arena_end, spill_path
        )
    return _write_tokenizers_batch(texts, spec.tokenizer, spec.cap, spec.eos_id, arena, cursor, arena_end, spill_path)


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


def _decode_task_slices(
    pages: ParquetTextPages,
    task_slices: tuple[ParquetPageSlice, ...],
    dict_cache: dict[int, list[str]],
    codec: pa.Codec | None,
) -> list[str]:
    if len(task_slices) == 1:
        return decode_parquet_page(pages, task_slices[0], dict_cache, codec)
    texts: list[str] = []
    for page_slice in task_slices:
        texts.extend(decode_parquet_page(pages, page_slice, dict_cache, codec))
    return texts


def _collect_fork_batches(arena: mmap.mmap, num_tasks: int, spill_paths: list[Path]) -> pa.Table:
    with memoryview(arena) as full_view, full_view[: num_tasks * _BATCH_SLOT.size] as slot_view:
        unpacked = list(_BATCH_SLOT.iter_unpack(slot_view))
    max_tokens = 0
    nonempty = False
    for worker_tag, _, tokens, rows in unpacked:
        if not worker_tag:
            raise RuntimeError("A text tokenizer worker left a batch unfinished")
        if rows:
            nonempty = True
            if tokens > max_tokens:
                max_tokens = tokens
    if not nonempty:
        return TEXT_TOKEN_SCHEMA.empty_table()

    arena_buffer = pa.py_buffer(arena)
    ones = pa.py_buffer(np.ones(max_tokens, dtype=np.int8))
    spills: dict[int, pa.Buffer] = {}
    id_chunks: list[pa.Array] = []
    mask_chunks: list[pa.Array] = []
    for worker_tag, position, tokens, rows in unpacked:
        if not rows:
            continue
        worker = worker_tag - 1
        buffer = arena_buffer
        if position < 0:
            if worker not in spills:
                with pa.memory_map(str(spill_paths[worker])) as source:
                    spills[worker] = source.read_buffer()
            buffer = spills[worker]
            position = -1 - position
        offsets = buffer.slice(position, (rows + 1) * _INT32_BYTES)
        ids = buffer.slice(position + offsets.size, tokens * _INT32_BYTES)
        id_values = pa.Array.from_buffers(pa.int32(), tokens, [None, ids])
        mask_values = pa.Array.from_buffers(pa.int8(), tokens, [None, ones.slice(0, tokens)])
        id_chunks.append(pa.ListArray.from_buffers(_ID_LIST_TYPE, rows, [None, offsets], children=[id_values]))
        mask_chunks.append(pa.ListArray.from_buffers(_MASK_LIST_TYPE, rows, [None, offsets], children=[mask_values]))
    return pa.Table.from_arrays(
        [
            pa.chunked_array(id_chunks, type=_ID_LIST_TYPE),
            pa.chunked_array(mask_chunks, type=_MASK_LIST_TYPE),
        ],
        schema=TEXT_TOKEN_SCHEMA,
    )


def _reap_workers(pending: Iterable[int]) -> None:
    """Kill unfinished workers and reap every child still owned by this operation."""
    for pid in pending:
        with suppress(ChildProcessError):
            if os.waitpid(pid, os.WNOHANG)[0] == 0:
                with suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)


def _run_fork_loop(
    workers: int,
    arena: mmap.mmap,
    slot_bytes: int,
    worker_bytes: int,
    spill_paths: list[Path],
    work: int,
    spec: _EncoderSpec,
    read_task_texts: Callable[[int, Any], list[str]],
    make_worker_state: Callable[[], Any],
) -> None:
    pending = set()
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        for worker, spill_path in enumerate(spill_paths[:workers]):
            arena_start = slot_bytes + worker * worker_bytes
            arena_end = arena_start + worker_bytes
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    os.environ["RAYON_NUM_THREADS"] = "1"
                    os.environ["TOKENIZERS_PARALLELISM"] = "false"
                    _prepare_worker_backend(spec)
                    state = make_worker_state()
                    cursor = arena_start
                    while True:
                        try:
                            packed_id = os.read(work, _BATCH_ID.size)
                        except BlockingIOError:
                            code = 0
                            break
                        if not packed_id:
                            code = 0
                            break
                        (task_id,) = _BATCH_ID.unpack(packed_id)
                        texts = read_task_texts(task_id, state)
                        cursor, position, tokens, rows = _encode_texts_into_slot(
                            texts, spec, arena, cursor, arena_end, spill_path
                        )
                        # A zero worker tag marks an unwritten slot after all children exit.
                        _BATCH_SLOT.pack_into(arena, task_id * _BATCH_SLOT.size, worker + 1, position, tokens, rows)
                except BaseException as exc:
                    os.write(2, f"Text tokenizer worker {worker}: {type(exc).__name__}: {exc}\n".encode())
                finally:
                    os._exit(code)
            pending.add(pid)
        for pid in tuple(pending):
            _, status = os.waitpid(pid, 0)
            pending.remove(pid)
            if status:
                raise RuntimeError(
                    f"Text tokenizer worker {pid} exited with status {os.waitstatus_to_exitcode(status)}"
                )
    finally:
        try:
            _reap_workers(pending)
        finally:
            if gc_enabled:
                gc.enable()


def _fit_pipe_capacity(fd: int) -> int:
    get_sz = getattr(fcntl, "F_GETPIPE_SZ", None)
    if get_sz is None:
        return 16384
    capacity = fcntl.fcntl(fd, get_sz)
    set_sz = getattr(fcntl, "F_SETPIPE_SZ", None)
    if set_sz is not None and capacity < _BATCH_PIPE_BYTES:
        with suppress(PermissionError, OSError):
            capacity = fcntl.fcntl(fd, set_sz, _BATCH_PIPE_BYTES)
    return min(capacity, _BATCH_PIPE_BYTES)


@contextmanager
def _queue_task_ids(desired_tasks: int) -> Iterator[tuple[int, int]]:
    work, sender = os.pipe()
    try:
        try:
            max_tasks = max(1, _fit_pipe_capacity(sender) // _BATCH_ID.size)
            num_tasks = min(desired_tasks, max_tasks)
            jobs = array("I", range(num_tasks)).tobytes()
            os.set_blocking(work, False)
            os.set_blocking(sender, False)
            if os.write(sender, jobs) != len(jobs):
                raise RuntimeError("Could not queue every text tokenizer batch")
        finally:
            os.close(sender)
        yield work, num_tasks
    finally:
        os.close(work)


def _run_in_process_tasks(
    num_tasks: int,
    total_bytes: int,
    rows: int,
    spec: _EncoderSpec,
    read_task_texts: Callable[[int, Any], list[str]],
    make_worker_state: Callable[[], Any],
) -> pa.Table:
    arena, slot_bytes, worker_bytes = _allocate_shared_arena(total_bytes, rows, 1, num_tasks)
    arena_end = slot_bytes + worker_bytes
    with TemporaryDirectory(prefix="halo-text-") as directory:
        spill_path = Path(directory) / "0"
        with _single_thread_tokenizer_env():
            _prepare_worker_backend(spec)
            state = make_worker_state()
            cursor = slot_bytes
            for task_id in range(num_tasks):
                texts = read_task_texts(task_id, state)
                cursor, position, tokens, kept_rows = _encode_texts_into_slot(
                    texts, spec, arena, cursor, arena_end, spill_path
                )
                _BATCH_SLOT.pack_into(arena, task_id * _BATCH_SLOT.size, 1, position, tokens, kept_rows)
        return _collect_fork_batches(arena, num_tasks, [spill_path])


def build_forked_page_table(
    pages: ParquetTextPages,
    tokenizer: Tokenizer | None,
    *,
    workers: int,
    cap: int | None,
    eos_id: int | None,
    split_special_tokens: bool,
    gigatoken_encoder: Any | None = None,
) -> pa.Table:
    """Stream indexed Parquet pages across forked workers directly into zero-copy Arrow buffers."""
    if not pages.num_rows or not pages.slices:
        return TEXT_TOKEN_SCHEMA.empty_table()
    spec = _EncoderSpec(tokenizer, gigatoken_encoder, cap, eos_id, split_special_tokens)
    all_slices = pages.slices
    uses_snappy = "SNAPPY" in pages.row_group_compressions

    def make_state() -> tuple[dict[int, list[str]], pa.Codec | None]:
        return {}, pa.Codec("snappy") if uses_snappy else None

    if workers <= 1 or pages.num_rows < _MIN_FORK_ROWS or len(all_slices) <= 1:
        return _run_in_process_tasks(
            len(all_slices),
            pages.total_uncompressed_bytes,
            pages.num_rows,
            spec,
            lambda task_id, state: decode_parquet_page(pages, all_slices[task_id], state[0], state[1]),
            make_state,
        )

    total_slices = len(all_slices)
    with _queue_task_ids(total_slices) as (work, num_tasks):
        grouped = [
            all_slices[(idx * total_slices) // num_tasks : ((idx + 1) * total_slices) // num_tasks]
            for idx in range(num_tasks)
        ]
        effective_workers = min(workers, num_tasks)
        arena, slot_bytes, worker_bytes = _allocate_shared_arena(
            pages.total_uncompressed_bytes, pages.num_rows, effective_workers, num_tasks
        )
        with TemporaryDirectory(prefix="halo-text-") as directory:
            spills = [Path(directory) / str(worker) for worker in range(effective_workers)]
            _run_fork_loop(
                effective_workers,
                arena,
                slot_bytes,
                worker_bytes,
                spills,
                work,
                spec,
                lambda task_id, state: _decode_task_slices(pages, grouped[task_id], state[0], state[1]),
                make_state,
            )
            return _collect_fork_batches(arena, num_tasks, spills)


def build_forked_text_table(
    texts: pa.ChunkedArray,
    tokenizer: Tokenizer | None,
    *,
    workers: int,
    cap: int | None,
    eos_id: int | None,
    split_special_tokens: bool,
    gigatoken_encoder: Any | None = None,
) -> pa.Table | None:
    """Encode local UTF-8 text in shared buffers, or leave unsupported Arrow types to the caller."""
    if not (pa.types.is_string(texts.type) or pa.types.is_large_string(texts.type)):
        return None
    if not len(texts):
        return TEXT_TOKEN_SCHEMA.empty_table()
    chunks, starts, total_bytes = _utf8_chunks(texts)
    rows = len(texts)
    spec = _EncoderSpec(tokenizer, gigatoken_encoder, cap, eos_id, split_special_tokens)
    if workers <= 1:
        num_batches = (rows + _FORK_BATCH_ROWS - 1) // _FORK_BATCH_ROWS
        return _run_in_process_tasks(
            num_batches,
            total_bytes,
            rows,
            spec,
            lambda batch_id, _: _read_text_batch(
                chunks, starts, batch_id * _FORK_BATCH_ROWS, min((batch_id + 1) * _FORK_BATCH_ROWS, rows)
            ),
            lambda: None,
        )

    desired_batches = (rows + _FORK_BATCH_ROWS - 1) // _FORK_BATCH_ROWS
    with _queue_task_ids(desired_batches) as (work, num_batches):
        effective_workers = min(workers, num_batches)
        arena, slot_bytes, worker_bytes = _allocate_shared_arena(total_bytes, rows, effective_workers, num_batches)
        with TemporaryDirectory(prefix="halo-text-") as directory:
            spills = [Path(directory) / str(worker) for worker in range(effective_workers)]
            _run_fork_loop(
                effective_workers,
                arena,
                slot_bytes,
                worker_bytes,
                spills,
                work,
                spec,
                lambda batch_id, _: _read_text_batch(
                    chunks, starts, (batch_id * rows) // num_batches, ((batch_id + 1) * rows) // num_batches
                ),
                lambda: None,
            )
            return _collect_fork_batches(arena, num_batches, spills)


def _worker_scratch_dir(footprint: int) -> str | None:
    """Prefer tmpfs when it can hold the projected input and output."""
    shm = "/dev/shm"
    if os.path.isdir(shm) and os.access(shm, os.W_OK) and shutil.disk_usage(shm).free >= footprint:
        return shm
    return None


def _text_shards(texts: pa.ChunkedArray, workers: int):
    """Split consecutive rows by cumulative UTF-8 byte count, retaining at least one row per worker."""
    rows = len(texts)
    cumulative = np.arange(1, rows + 1, dtype=np.int64)
    if pa.types.is_string(texts.type) or pa.types.is_large_string(texts.type):
        lengths = pc.fill_null(pc.binary_length(texts), 0).to_numpy()
        cumulative += np.cumsum(lengths, dtype=np.int64)
    targets = np.linspace(0, cumulative[-1], workers + 1)[1:]
    ends = np.searchsorted(cumulative, targets) + 1
    start = 0
    for index, end in enumerate(ends):
        end = max(start + 1, min(int(end), rows - workers + index + 1))
        yield texts.slice(start, end - start)
        start = end


def _encode_text_shards(
    texts: pa.ChunkedArray, workers: int, scratch: Path, tokenizer_file: Path, options: str
) -> pa.Table:
    pending = {}
    outputs = []
    env = {
        **os.environ,
        "RAYON_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    try:
        for index, shard in enumerate(_text_shards(texts, workers)):
            source = scratch / f"text-{index}.arrow"
            output = scratch / f"tokens-{index}.arrow"
            table = pa.table({"text": shard})
            with pa.ipc.new_stream(str(source), table.schema) as writer:
                writer.write_table(table)
            argv = [
                sys.executable,
                "-I",
                "-B",
                str(_WORKER_SCRIPT),
                str(tokenizer_file),
                str(source),
                str(output),
                options,
            ]
            pending[os.posix_spawn(sys.executable, argv, env)] = output
            outputs.append(output)

        for pid in tuple(pending):
            _, status = os.waitpid(pid, 0)
            output = pending.pop(pid)
            if status:
                code = os.waitstatus_to_exitcode(status)
                raise RuntimeError(f"Text tokenizer worker {pid} for {output.name} exited with status {code}")
    finally:
        _reap_workers(pending)

    tables = []
    for output in outputs:
        # Arrow buffers retain their mappings after close and unlink.
        with pa.memory_map(str(output)) as source, pa.ipc.open_stream(source) as reader:
            tables.append(reader.read_all())
    return pa.concat_tables(tables)


def build_tokenized_text_table(
    texts: pa.ChunkedArray,
    tokenizer: Tokenizer,
    *,
    workers: int,
    cap: int | None,
    eos_id: int | None,
    split_special_tokens: bool,
) -> pa.Table:
    """Encode a text column with one isolated worker per shard and return its Arrow buffers in source order."""
    if not len(texts):
        return TEXT_TOKEN_SCHEMA.empty_table()
    snapshot = tokenizer.to_str().encode("utf-8")
    # Budget for the input, the snapshot and the output, allowing expansion by the tokenizer.
    footprint = 6 * texts.nbytes + 16 * len(texts) + len(snapshot)
    options = json.dumps((cap, eos_id, split_special_tokens))
    with TemporaryDirectory(prefix="halo-text-", dir=_worker_scratch_dir(footprint)) as directory:
        scratch = Path(directory)
        tokenizer_file = scratch / "tokenizer.json"
        tokenizer_file.write_bytes(snapshot)
        return _encode_text_shards(texts, min(workers, len(texts)), scratch, tokenizer_file, options)
