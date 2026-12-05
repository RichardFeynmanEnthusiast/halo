"""Encode raw text in forked batches or isolated, memory-mapped Arrow shards."""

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
from collections.abc import Iterable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory
from threading import Thread, active_count

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from halo.data.pipeline.text_tokenizer_worker import TEXT_TOKEN_SCHEMA, finish_text_ids

_WORKER_SCRIPT = Path(__file__).resolve().parents[1] / "pipeline" / "text_tokenizer_worker.py"
_FORK_BATCH_ROWS = 64
_BATCH_PIPE_BYTES = 32768
_BATCH_ID = Struct("=I")
_BATCH_SLOT = Struct("=IqII")
_INT32_BYTES = 4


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
class _ForkBatches:
    chunks: list[_Utf8Chunk]
    starts: list[int]
    batch_rows: int
    tokenizer: Tokenizer
    cap: int | None
    eos_id: int | None
    split_special_tokens: bool


@contextmanager
def open_parquet_text(path: str, column: str) -> Iterator[Future[pa.ChunkedArray]]:
    """Start a one-column read whose thread joins at context exit."""
    result: Future[pa.ChunkedArray] = Future()

    def read() -> None:
        try:
            result.set_result(pq.read_table(path, columns=[column], memory_map=True, use_threads=False)[column])
        except BaseException as exc:
            result.set_exception(exc)

    reader = Thread(target=read)
    reader.start()
    try:
        yield result
    finally:
        reader.join()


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
    texts = []
    index = bisect_right(starts, start) - 1
    while start < end:
        stop = min(end, starts[index + 1])
        chunks[index].append_texts(texts, start - starts[index], stop - starts[index])
        start = stop
        index += 1
    return texts


def _encode_fork_batches(
    worker: int,
    work: int,
    arena: mmap.mmap,
    slots: mmap.mmap,
    spill_path: Path,
    batches: _ForkBatches,
) -> None:
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tokenizer = batches.tokenizer
    tokenizer.no_truncation()
    tokenizer.no_padding()
    tokenizer.encode_special_tokens = batches.split_special_tokens
    cursor = 0
    while True:
        try:
            packed_id = os.read(work, _BATCH_ID.size)
        except BlockingIOError:
            return
        if not packed_id:
            return
        (batch_id,) = _BATCH_ID.unpack(packed_id)
        start = batch_id * batches.batch_rows
        end = min(start + batches.batch_rows, batches.starts[-1])
        texts = _read_text_batch(batches.chunks, batches.starts, start, end)
        offsets, ids = array("i", [0]), array("i")
        for encoding in tokenizer.encode_batch_fast(texts, add_special_tokens=False):
            row = finish_text_ids(encoding.ids, batches.cap, batches.eos_id)
            if row:
                ids.fromlist(row)
                offsets.append(len(ids))

        offset_bytes, token_bytes = memoryview(offsets).cast("B"), memoryview(ids).cast("B")
        size = offset_bytes.nbytes + token_bytes.nbytes
        if cursor + size <= len(arena):
            position = cursor
            arena[cursor : cursor + offset_bytes.nbytes] = offset_bytes
            arena[cursor + offset_bytes.nbytes : cursor + size] = token_bytes
            cursor += size
        else:
            with spill_path.open("ab") as spill:
                position = -1 - spill.tell()
                spill.write(offset_bytes)
                spill.write(token_bytes)
        # A zero worker tag marks an unwritten slot after all children exit.
        _BATCH_SLOT.pack_into(slots, batch_id * _BATCH_SLOT.size, worker + 1, position, len(ids), len(offsets) - 1)


def _collect_fork_batches(arenas: list[mmap.mmap], slots: mmap.mmap, spill_paths: list[Path]) -> pa.Table:
    buffers = [pa.py_buffer(arena) for arena in arenas]
    spills = {}
    batches = []
    max_tokens = max((slot[2] for slot in _BATCH_SLOT.iter_unpack(slots)), default=0)
    ones = pa.py_buffer(np.ones(max_tokens, dtype=np.int8))
    for worker_tag, position, tokens, rows in _BATCH_SLOT.iter_unpack(slots):
        if not worker_tag:
            raise RuntimeError("A text tokenizer worker left a batch unfinished")
        if not rows:
            continue
        worker = worker_tag - 1
        buffer = buffers[worker]
        if position < 0:
            if worker not in spills:
                with pa.memory_map(str(spill_paths[worker])) as source:
                    spills[worker] = source.read_buffer()
            buffer = spills[worker]
            position = -1 - position
        offsets = buffer.slice(position, (rows + 1) * _INT32_BYTES)
        ids = buffer.slice(position + offsets.size, tokens * _INT32_BYTES)
        columns = [
            pa.ListArray.from_buffers(field.type, rows, [None, offsets], children=[values])
            for field, values in zip(
                TEXT_TOKEN_SCHEMA,
                (
                    pa.Array.from_buffers(pa.int32(), tokens, [None, ids]),
                    pa.Array.from_buffers(pa.int8(), tokens, [None, ones.slice(0, tokens)]),
                ),
                strict=True,
            )
        ]
        batches.append(pa.record_batch(columns, schema=TEXT_TOKEN_SCHEMA))
    return pa.Table.from_batches(batches, schema=TEXT_TOKEN_SCHEMA)


def _run_fork_workers(
    arenas: list[mmap.mmap], slots: mmap.mmap, spill_paths: list[Path], work: int, batches: _ForkBatches
) -> None:
    pending = set()
    gc.freeze()
    try:
        for worker, (arena, spill_path) in enumerate(zip(arenas, spill_paths, strict=True)):
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    _encode_fork_batches(worker, work, arena, slots, spill_path, batches)
                    code = 0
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
            gc.unfreeze()


def _fit_pipe_capacity(fd: int) -> int:
    capacity = fcntl.fcntl(fd, fcntl.F_GETPIPE_SZ)
    if capacity < _BATCH_PIPE_BYTES:
        with suppress(PermissionError):
            capacity = fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, _BATCH_PIPE_BYTES)
    return min(capacity, _BATCH_PIPE_BYTES)


@contextmanager
def _queue_text_batches(rows: int) -> Iterator[tuple[int, int, int]]:
    work, sender = os.pipe()
    try:
        try:
            max_batches = _fit_pipe_capacity(sender) // _BATCH_ID.size
            batch_rows = max(_FORK_BATCH_ROWS, (rows + max_batches - 1) // max_batches)
            num_batches = (rows + batch_rows - 1) // batch_rows
            jobs = array("I", range(num_batches)).tobytes()
            os.set_blocking(work, False)
            os.set_blocking(sender, False)
            if os.write(sender, jobs) != len(jobs):
                raise RuntimeError("Could not queue every text tokenizer batch")
        finally:
            os.close(sender)
        yield work, batch_rows, num_batches
    finally:
        os.close(work)


def build_forked_text_table(
    texts: pa.ChunkedArray,
    tokenizer: Tokenizer,
    *,
    workers: int,
    cap: int | None,
    eos_id: int | None,
    split_special_tokens: bool,
) -> pa.Table | None:
    """Encode local UTF-8 text in shared buffers, or leave unsupported Arrow types to the caller."""
    if not (pa.types.is_string(texts.type) or pa.types.is_large_string(texts.type)):
        return None
    if not len(texts):
        return TEXT_TOKEN_SCHEMA.empty_table()
    chunks, starts, total_bytes = _utf8_chunks(texts)
    with _queue_text_batches(len(texts)) as (work, batch_rows, num_batches):
        workers = min(workers, num_batches)
        # Reserve two int32 token slots per UTF-8 byte per worker share. Only written pages take RAM.
        arena_size = _INT32_BYTES * (2 * (total_bytes + len(texts)) // workers + num_batches)
        flags = mmap.MAP_SHARED | mmap.MAP_ANONYMOUS
        arenas = [mmap.mmap(-1, arena_size, flags=flags) for _ in range(workers)]
        batches = _ForkBatches(chunks, starts, batch_rows, tokenizer, cap, eos_id, split_special_tokens)
        with (
            mmap.mmap(-1, num_batches * _BATCH_SLOT.size, flags=flags) as slots,
            TemporaryDirectory(prefix="halo-text-") as directory,
        ):
            spills = [Path(directory) / str(worker) for worker in range(workers)]
            _run_fork_workers(arenas, slots, spills, work, batches)
            return _collect_fork_batches(arenas, slots, spills)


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


def _reap_workers(pending: Iterable[int]) -> None:
    """Kill unfinished workers and reap every child still owned by this operation."""
    for pid in pending:
        with suppress(ChildProcessError):
            if os.waitpid(pid, os.WNOHANG)[0] == 0:
                with suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)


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
