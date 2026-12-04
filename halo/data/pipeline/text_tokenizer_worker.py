"""Encode one Arrow text shard in a standalone Rust-tokenizer worker."""

import json
import sys

import pyarrow as pa
from tokenizers import Tokenizer

TEXT_TOKEN_SCHEMA = pa.schema({"input_ids": pa.list_(pa.int32()), "attention_mask": pa.list_(pa.int8())})
_MASK_VALUE = pa.scalar(1, type=pa.int8())
_BATCH_ROWS = 512


def finish_text_ids(ids: list[int], cap: int | None, eos_id: int | None) -> list[int]:
    """Apply the document cap before appending the optional terminator."""
    if cap is not None and len(ids) > cap:
        ids = ids[:cap]
    return ids if eos_id is None else ids + [eos_id]


def _tokenize_batch(
    batch: pa.RecordBatch, tokenizer: Tokenizer, cap: int | None, eos_id: int | None
) -> pa.RecordBatch:
    texts = [text for text in batch.column(0).to_pylist() if isinstance(text, str) and text]
    encodings = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
    rows = (finish_text_ids(encoding.ids, cap, eos_id) for encoding in encodings)
    ids = pa.array([row for row in rows if row], type=TEXT_TOKEN_SCHEMA.field("input_ids").type)
    mask = pa.ListArray.from_arrays(ids.offsets, pa.repeat(_MASK_VALUE, len(ids.values)))
    return pa.record_batch([ids, mask], schema=TEXT_TOKEN_SCHEMA)


def main(tokenizer_path: str, input_path: str, output_path: str, options: str) -> None:
    """Read one text shard and write its accepted token rows as an Arrow stream."""
    cap, eos_id, split_special_tokens = json.loads(options)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    # The HF call clears backend truncation and padding and passes the wrapper's split setting.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    tokenizer.encode_special_tokens = split_special_tokens
    with (
        pa.memory_map(input_path) as source,
        pa.ipc.open_stream(source) as reader,
        pa.ipc.new_stream(output_path, TEXT_TOKEN_SCHEMA) as writer,
    ):
        for batch in reader:
            for start in range(0, batch.num_rows, _BATCH_ROWS):
                writer.write_batch(_tokenize_batch(batch.slice(start, _BATCH_ROWS), tokenizer, cap, eos_id))


if __name__ == "__main__":
    main(*sys.argv[1:])
