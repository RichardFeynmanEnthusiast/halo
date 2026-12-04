"""Partition raw text and collect memory-mapped Arrow token shards."""

import json
import os
import shutil
import signal
import sys
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from tokenizers import Tokenizer

from halo.data.pipeline.text_tokenizer_worker import TEXT_TOKEN_SCHEMA

_WORKER_SCRIPT = Path(__file__).resolve().parents[1] / "pipeline" / "text_tokenizer_worker.py"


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


def _reap_workers(pending: dict[int, Path]) -> None:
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
