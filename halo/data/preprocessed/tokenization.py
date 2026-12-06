"""Offline tokenization of a corpus: text and VLM rows to input_ids, attention_mask and baked labels."""

import contextlib
import functools
import logging
import uuid
from collections.abc import Callable
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import Dataset, DatasetInfo, Features, Sequence, Value
from datasets.table import InMemoryTable
from jinja2 import TemplateError
from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError
from transformers import AutoConfig, PreTrainedTokenizer

from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SpanBounds,
    build_training_labels,
    mask_batch_to_completion_spans,
    resolve_span_bounds,
)
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS, reject_unsupported_media_parts, resolve_json_value
from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    coordinated_filter,
    coordinated_map,
    is_scratch_map_scope,
    prewarm_standalone_workers,
    resolve_map_num_proc,
    run_scratch_arrow_shards,
)
from halo.data.pipeline.rejected_rows import is_valid_example, report_rejected_rows
from halo.data.pipeline.text_rows import (
    build_chat_batch_processor,
    build_text_batch_processor,
    encode_text_batch_table,
    resolve_fast_backend,
    text_render_kwargs,
    uses_int32_token_ids,
)
from halo.data.pipeline.text_window_worker import pack_arrow_table
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.preprocessed.local_tokenizer import LocalTokenizer
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.packed_text_bake import (
    bake_packed_parquet_split_in_memory,
    tokenize_local_parquet_dataset,
)
from halo.data.sources.local_parquet import LocalParquetDataset
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.data.vlm_render import (
    VLM_GRID_COLUMNS,
    VLM_OUTPUT_FEATURES,
    render_vlm_training_text,
    resolve_image_token_ids,
    run_vlm_processor,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import find_generation_config
from halo.model_loading.tokenizer_backend import (
    install_processor_backend,
    resolve_tokenizer_backend,
)
from halo.model_loading.tokenizer_setup import (
    record_special_token_id,
    reject_unrendered_reasoning_effort,
    resolve_tokenizer,
)

logger = logging.getLogger(__name__)

# Per-row data failures, dropped with a warning. Image errors are named rather than ``OSError``, so a full disk aborts.
_VLM_ROW_DATA_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    FileNotFoundError,
    UnidentifiedImageError,
    DecompressionBombError,
    TemplateError,
)

# Rows the fully-masked-labels refusal probes at each end of a baked split.
_LABEL_PROBE_ROWS = 64

_TOKENIZE_DROP_CAUSE = (
    "a wrong field name (check conversation_field / text_field) or an "
    "assistant_message_template that does not match the rendered assistant turn"
)


def _completion_only_labels(
    input_ids: list[int],
    tokenizer: PreTrainedTokenizer,
    assistant_template: str,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    extra_ignore_token_ids: tuple[int, ...] = (),
    span_policy: dict[str, bool] = PADDED_SPAN_POLICY,
    span_bounds: SpanBounds | None = None,
) -> list[int]:
    """By the span rule every runtime collator labels through, so a baked row masks exactly like an untouched one;
    ``span_policy`` is that collator's, ``extra_ignore_token_ids`` (image tokens) are masked on top."""
    ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
    batch = {"input_ids": ids, "labels": ids.clone()}
    batch = mask_batch_to_completion_spans(
        batch,
        response_token_ids,
        eos_token_ids,
        train_on_last_assistant_only=False,
        response_prompt_template=assistant_template,
        tokenizer=tokenizer,
        span_policy=span_policy,
        extra_ignore_token_ids=extra_ignore_token_ids,
        span_bounds=span_bounds,
    )
    return batch["labels"][0].tolist()


def resolve_label_eos_token_ids(config: PreprocessingConfig, tokenizer: PreTrainedTokenizer) -> frozenset[int]:
    """The bake's turn terminators, which close a row's last assistant turn and end a completion span: what
    :func:`~halo.data.turn_markers.resolve_eos_token_ids` reads off the checkpoint's model and generation configs, as
    a run reads them off its model once it has recorded an ``eos_token`` override on both. An unreadable model config
    raises: GLM-4's turn terminators are listed only there."""
    hf_config = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    generation_config = find_generation_config(config.model_name_or_path)
    if config.eos_token:
        for level in (hf_config, generation_config):
            if level is not None:
                record_special_token_id(level, "eos_token_id", tokenizer.eos_token_id)
    return resolve_eos_token_ids(tokenizer, hf_config, generation_config)


def _check_non_empty_split(
    original_len: int,
    filtered_len: int,
    config: PreprocessingConfig,
    split_name: str,
    *,
    stage: str,
    cause: str,
    context: str,
) -> None:
    """Refuses a split that lost every row: a config error, and ``cause`` names the ones that apply to ``stage``."""
    if original_len > 0 and filtered_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during {stage} "
            f"({original_len} → 0). The usual cause is {cause}, not max_length={config.max_length}. "
            f"Inspect one raw example against the config."
        )

    report_rejected_rows(original_len, filtered_len, context)


def _drop_rejected_rows(
    tokenized: Dataset,
    config: PreprocessingConfig,
    split_name: str,
    *,
    stage: str,
    cause: str,
    context: str,
) -> Dataset:
    """Refuses a split that lost every row: a config error, and ``cause`` names the ones that apply to ``stage``."""
    original_len = len(tokenized)
    tokenized = coordinated_filter(
        tokenized,
        is_valid_example,
        desc=f"filtering {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
    )
    _check_non_empty_split(original_len, len(tokenized), config, split_name, stage=stage, cause=cause, context=context)
    return tokenized


def _reject_fully_masked_labels(tokenized: Dataset, split_name: str) -> None:
    """A mistyped assistant template masks everything without tripping the ``input_ids`` filters. Head and tail are
    probed, since an ordered dataset may open with legitimately masked rows."""
    total = len(tokenized)
    if total == 0 or "labels" not in tokenized.column_names:
        return
    indices = list(range(min(total, _LABEL_PROBE_ROWS)))
    if total > _LABEL_PROBE_ROWS:
        indices += list(range(max(total - _LABEL_PROBE_ROWS, _LABEL_PROBE_ROWS), total))
    probe = tokenized.select(indices)
    if all(all(v == LABEL_IGNORE_INDEX for v in row) for row in probe["labels"]):
        raise ValueError(
            f"Every probed label in '{split_name}' ({len(probe)} rows from head and tail) is "
            f"the ignore index ({LABEL_IGNORE_INDEX}): the assistant_message_template never "
            f"matched a rendered assistant turn, so this dataset would train ZERO tokens. "
            f"Check the template against the tokenizer's chat template before re-preprocessing."
        )


def _batch_processor(
    config: PreprocessingConfig,
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int] | None,
    *,
    include_attention_mask: bool,
) -> Callable:
    """Batched text/chat processor dropping rejected rows inline and omitting ``attention_mask`` when packing."""
    if config.mode == "text":
        return build_text_batch_processor(
            tokenizer=tokenizer,
            max_length=config.max_length,
            text_field=config.text_field,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
            include_attention_mask=include_attention_mask,
        )
    return build_chat_batch_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        eos_token_ids=eos_token_ids,
        include_attention_mask=include_attention_mask,
        **text_render_kwargs(config),
    )


def _filter_non_empty_texts(dataset: Dataset, text_field: str) -> pa.Array | pa.ChunkedArray:
    """Keep only valid, non-empty string rows across string, large_string, string_view, and dictionary columns."""
    if text_field not in dataset.column_names or len(dataset) == 0:
        return pa.array([], type=pa.large_string())
    col = dataset.data.column(text_field)
    typ = col.type
    if pa.types.is_dictionary(typ):
        value_type = typ.value_type
        if (
            pa.types.is_string(value_type)
            or pa.types.is_large_string(value_type)
            or pa.types.is_string_view(value_type)
        ):
            raw_chunks = col.chunks if isinstance(col, pa.ChunkedArray) else [col]
            decoded_type = pa.large_string() if pa.types.is_string_view(value_type) else value_type
            chunks = [
                (
                    pa.DictionaryArray.from_arrays(chunk.indices, chunk.dictionary.cast(pa.large_string()))
                    if pa.types.is_string_view(value_type)
                    else chunk
                ).dictionary_decode()
                for chunk in raw_chunks
            ]
            col = pa.chunked_array(chunks, type=decoded_type)
            typ = col.type
    elif pa.types.is_string_view(typ):
        col = col.cast(pa.large_string())
        typ = col.type
    indices = getattr(dataset, "_indices", None)
    if indices is not None:
        col = col.take(indices.column(0))
    if pa.types.is_string(typ) or pa.types.is_large_string(typ):
        mask = pc.and_kleene(pc.is_valid(col), pc.greater(pc.binary_length(col), 0))
        return col if pc.all(mask, skip_nulls=False).as_py() is True else pc.filter(col, mask)
    return pa.array([text for text in col.to_pylist() if isinstance(text, str) and text], type=pa.large_string())


def _text_window_ranges(total_rows: int) -> list[tuple[int, int]]:
    return [(start, min(PACK_BATCH_ROWS, total_rows - start)) for start in range(0, total_rows, PACK_BATCH_ROWS)]


def _process_text_window(window_table: pa.Table, state: tuple[dict[str, Any], str | None]) -> pa.Table:
    encode_kwargs, pack_strategy = state
    table = encode_text_batch_table(window_table.column("text").to_pylist(), **encode_kwargs)
    if pack_strategy is not None:
        return pack_arrow_table(table, encode_kwargs["max_length"], pack_strategy)
    return table


def _dataset_from_arrow_table(table: pa.Table, features: Features | None = None) -> Dataset:
    if features is None:
        features = Features({field.name: Sequence(Value(str(field.type.value_type))) for field in table.schema})
    return Dataset(
        InMemoryTable(table),
        info=DatasetInfo(features=features),
        fingerprint=uuid.uuid4().hex[:16],
    )


def _lpt_window_order(filtered_col: pa.Array | pa.ChunkedArray, windows: list[tuple[int, int]]) -> list[int]:
    """Longest-Processing-Time-First window order by UTF-8 byte sum; output tables still reassemble in ``0..N-1``."""
    byte_lengths = pc.binary_length(filtered_col).to_numpy(zero_copy_only=False)
    return sorted(
        range(len(windows)),
        key=lambda idx: -int(byte_lengths[windows[idx][0] : windows[idx][0] + windows[idx][1]].sum()),
    )


def _run_scratch_text_windows(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str,
    *,
    operation_name: str,
    include_attention_mask: bool,
    pack_strategy: str | None,
) -> pa.Table:
    use_int32 = uses_int32_token_ids(tokenizer)
    original_len = len(dataset)
    context = f"tokenization of '{split_name}' (rows over max_length={config.max_length})"
    truncate = pack_strategy is None and not config.pack_sequences
    num_proc = resolve_map_num_proc(config.num_proc)
    use_fast, backend_json, encode_special_tokens = resolve_fast_backend(tokenizer)
    standalone_spec = (
        {
            "mode": "tokenize_text",
            "backend_json": backend_json,
            "encode_special_tokens": encode_special_tokens,
            "max_length": config.max_length,
            "eos_id": tokenizer.eos_token_id,
            "append_eos": config.append_eos,
            "truncate": truncate,
            "include_attention_mask": include_attention_mask,
            "use_int32": use_int32,
            "pack_strategy": pack_strategy,
        }
        if use_fast and backend_json is not None
        else None
    )
    window_count_hint = (original_len + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS
    workers_hint = min(num_proc, window_count_hint) if window_count_hint > 1 else 0
    estimated_bytes = int(getattr(dataset.data, "nbytes", 0))

    with (
        prewarm_standalone_workers(workers_hint, standalone_spec, estimated_bytes)
        if standalone_spec is not None and workers_hint > 1
        else contextlib.nullcontext(None)
    ) as prewarmed:
        filtered_col = _filter_non_empty_texts(dataset, config.text_field)
        kept_len = len(filtered_col)
        if kept_len == 0:
            _check_non_empty_split(
                original_len, 0, config, split_name, stage="tokenization", cause=_TOKENIZE_DROP_CAUSE, context=context
            )
            empty_table = encode_text_batch_table(
                [],
                max_length=config.max_length,
                eos_id=None,
                append_eos=False,
                truncate=False,
                include_attention_mask=include_attention_mask,
                use_int32=use_int32,
            )
            if pack_strategy is not None:
                empty_table = pack_arrow_table(empty_table, config.max_length, pack_strategy)
            run_scratch_arrow_shards(
                operation_name,
                empty_table,
                [],
                num_proc=num_proc,
                standalone_spec={"mode": "pack_only", "max_length": config.max_length, "pack_strategy": "bfd"},
            )
            return empty_table

        source_table = pa.table({"text": filtered_col})
        windows = _text_window_ranges(kept_len)
        if standalone_spec is not None:
            dispatch_order = _lpt_window_order(filtered_col, windows) if len(windows) > 1 and num_proc > 1 else None
            tables = run_scratch_arrow_shards(
                operation_name,
                source_table,
                windows,
                num_proc=num_proc,
                standalone_spec=standalone_spec,
                dispatch_order=dispatch_order,
                prewarmed_workers=prewarmed,
            )
        else:
            encode_kwargs = {
                "backend_json": None,
                "encode_special_tokens": encode_special_tokens,
                "tokenizer": tokenizer,
                "max_length": config.max_length,
                "eos_id": tokenizer.eos_token_id,
                "append_eos": config.append_eos,
                "truncate": truncate,
                "include_attention_mask": include_attention_mask,
                "use_int32": use_int32,
                "texts_pre_filtered": True,
            }
            tables = run_scratch_arrow_shards(
                operation_name,
                source_table,
                windows,
                _process_text_window,
                num_proc=num_proc,
                worker_state=(encode_kwargs, pack_strategy),
            )
    combined = pa.concat_tables(tables)
    reported_kept = kept_len if pack_strategy is not None else combined.num_rows
    _check_non_empty_split(
        original_len,
        reported_kept,
        config,
        split_name,
        stage="tokenization",
        cause=_TOKENIZE_DROP_CAUSE,
        context=context,
    )
    return combined


def _bake_labels(
    tokenized: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    eos_token_ids: frozenset[int] | None,
) -> Dataset:
    """Baked for good (the artifact's collators only pad): completion-only under the span policy of the collator that
    would have masked them, else none. Stored at ``input_ids``' integer width, which inference would widen."""
    if not config.train_on_completions_only:
        return tokenized
    marker = config.assistant_message_template
    response_token_ids = tokenize_response_template(marker, tokenizer)
    span_bounds = resolve_span_bounds(tokenizer, marker, eos_token_ids)
    span_policy = PACKED_SPAN_POLICY if config.pack_sequences else PADDED_SPAN_POLICY
    return coordinated_map(
        tokenized,
        lambda x: {
            "labels": _completion_only_labels(
                x["input_ids"],
                tokenizer,
                marker,
                response_token_ids,
                eos_token_ids=eos_token_ids,
                span_bounds=span_bounds,
                span_policy=span_policy,
            )
        },
        desc=f"masking completions in {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        features=Features({**tokenized.features, "labels": tokenized.features["input_ids"]}),
        # Two artifacts of one corpus can differ by the span policy alone.
        cache_key_extras={
            "completion_only": True,
            "assistant_template": marker,
            "eos_token_ids": sorted(eos_token_ids),
            "span_policy": span_policy,
        },
    )


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
    include_attention_mask: bool | None = None,
) -> Dataset:
    """Input_ids and optional attention_mask (omitted when packing unless requested), plus labels under
    ``train_on_completions_only``; resolves unset terminators. Refuses ``reasoning_effort_field`` under a template
    that renders no level, as run setup does, since a run training the baked rows renders none of them."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    if config.mode == "text" and isinstance(dataset, LocalParquetDataset) and isinstance(tokenizer, LocalTokenizer):
        mask_flag = (not config.pack_sequences) if include_attention_mask is None else include_attention_mask
        fast_tokenized = tokenize_local_parquet_dataset(
            dataset, tokenizer, config, split_name, include_attention_mask=mask_flag
        )
        if fast_tokenized is not None:
            fast_tokenized = _bake_labels(fast_tokenized, tokenizer, config, split_name, eos_token_ids)
            _reject_fully_masked_labels(fast_tokenized, split_name)
            return fast_tokenized

    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if config.mode != "text" and eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)

    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")
    original_len = len(dataset)
    num_proc = resolve_map_num_proc(config.num_proc)
    if include_attention_mask is None:
        include_attention_mask = not config.pack_sequences
    use_int32 = uses_int32_token_ids(tokenizer)
    dtype = "int32" if use_int32 else "int64"
    features = Features(
        {
            "input_ids": Sequence(Value(dtype)),
            **({"attention_mask": Sequence(Value(dtype))} if include_attention_mask else {}),
        }
    )
    if config.mode == "text" and is_scratch_map_scope():
        table = _run_scratch_text_windows(
            dataset,
            tokenizer,
            config,
            split_name,
            operation_name=f"map operation (tokenizing {split_name})",
            include_attention_mask=include_attention_mask,
            pack_strategy=None,
        )
        tokenized = _dataset_from_arrow_table(table, features)
    else:
        tokenized = coordinated_map(
            dataset,
            _batch_processor(config, tokenizer, eos_token_ids, include_attention_mask=include_attention_mask),
            desc=f"tokenizing {split_name}",
            num_proc=num_proc,
            batched=True,
            features=features,
            # Every source column goes, as at runtime: a source `labels` column would otherwise be baked as targets.
            remove_columns=list(dataset.column_names),
            cache_key_extras={
                "include_attention_mask": include_attention_mask,
                **(text_render_kwargs(config) if config.mode != "text" else {}),
            },
        )
        _check_non_empty_split(
            original_len,
            len(tokenized),
            config,
            split_name,
            stage="tokenization",
            cause=_TOKENIZE_DROP_CAUSE,
            context=f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        )
    tokenized = _bake_labels(tokenized, tokenizer, config, split_name, eos_token_ids)
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized


def bake_packed_text_split(
    split_data: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """Single-pool batched tokenization and packing in memory, preserving ``PACK_BATCH_ROWS`` pack boundaries."""
    pack_arrow_table(pa.table({}), config.max_length, config.packing_strategy)
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    if isinstance(split_data, LocalParquetDataset) and isinstance(tokenizer, LocalTokenizer):
        fast_packed = bake_packed_parquet_split_in_memory(split_data, tokenizer, config, split_name)
        if fast_packed is not None:
            return fast_packed

    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)

    logger.info(f"Tokenizing {split_name} split ({len(split_data)} examples)...")
    if len(split_data) == 0:
        raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

    op_name = f"packing the {split_name} split"
    add_eos = bool(config.append_eos and tokenizer.eos_token_id is not None)
    if add_eos:
        packed_table = _run_scratch_text_windows(
            split_data,
            tokenizer,
            config,
            split_name,
            operation_name=op_name,
            include_attention_mask=False,
            pack_strategy=config.packing_strategy,
        )
    else:
        tokenized_table = _run_scratch_text_windows(
            split_data,
            tokenizer,
            config,
            split_name,
            operation_name=f"map operation (tokenizing {split_name})",
            include_attention_mask=False,
            pack_strategy=None,
        )
        packed_tables = run_scratch_arrow_shards(
            op_name,
            tokenized_table,
            _text_window_ranges(tokenized_table.num_rows),
            num_proc=resolve_map_num_proc(config.num_proc),
            standalone_spec={
                "mode": "pack_only",
                "max_length": config.max_length,
                "pack_strategy": config.packing_strategy,
            },
        )
        packed_table = pa.concat_tables(packed_tables)

    if packed_table.num_rows == 0:
        raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")
    return _dataset_from_arrow_table(packed_table)


def _vision_columns(result: Any) -> dict[str, Any]:
    """Stored form: float16 ``pixel_values`` bytes with their shape, the patch grid as a list."""
    columns = {}
    if "pixel_values" in result:
        pixel_values = result["pixel_values"]
        if hasattr(pixel_values, "numpy"):
            pixel_values = pixel_values.numpy()
        columns["pixel_values"] = pixel_values.astype("float16").tobytes()
        columns["pixel_values_shape"] = list(pixel_values.shape)
    for column in VLM_GRID_COLUMNS:
        if column in result:
            grid = result[column]
            if hasattr(grid, "numpy"):
                grid = grid.numpy()
            columns[column] = grid.tolist() if hasattr(grid, "tolist") else grid
    return columns


def _vlm_labels(
    input_ids: list[int],
    attention_mask: list[int],
    *,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> list[int]:
    if config.train_on_completions_only:
        return _completion_only_labels(
            input_ids,
            tokenizer,
            config.assistant_message_template,
            response_token_ids,
            extra_ignore_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
    # The runtime builder, given the row's all-ones mask so its pad-value fallback cannot erase a real EOS at pad==eos.
    return build_training_labels(
        torch.tensor(input_ids, dtype=torch.long),
        tokenizer,
        None,
        False,
        extra_ignore_token_ids=image_token_ids,
        attention_mask=torch.tensor(attention_mask, dtype=torch.long),
    ).tolist()


def tokenize_vlm_row(
    example: dict[str, Any],
    *,
    config: PreprocessingConfig,
    processor: Any,
    tokenizer: PreTrainedTokenizer,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> dict[str, Any]:
    """Through the runtime VLM path's own builder and renderer, so it tokenizes as an untouched run renders it, its
    last assistant turn closed against ``eos_token_ids`` alike. An empty, over-length or bad-data row becomes the
    all-None row, Arrow-safe because the map pins ``VLM_OUTPUT_FEATURES``. A media part no collator feeds raises
    instead: dropping it would leave an artifact looking whole with those rows gone."""
    reject_unsupported_media_parts(example.get(config.conversation_field), "A row of this VLM bake")
    try:
        raw_conversation = resolve_json_value(example.get(config.conversation_field))
        if not raw_conversation:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        history, images = build_vlm_history(
            raw_conversation,
            example.get(config.images_field) if config.images_field else None,
            system_prompt=config.system_prompt,
            model_supports_system_role=config.model_supports_system_role,
        )
        # No truncation: cutting expanded image placeholders desyncs text from vision.
        text = render_vlm_training_text(processor, tokenizer, history, eos_token_ids)
        result = run_vlm_processor(processor, [text], [images], padding=False, truncation=False)
        # Text-only rows may drop such extras, being derivable from input_ids alone.
        unsupported = set(result) - set(VLM_OUTPUT_FEATURES)
        if unsupported and images:
            raise NotImplementedError(
                f"Processor emitted vision keys {sorted(unsupported)} the preprocessed VLM schema "
                "cannot store — train this model family through the runtime VLM path instead."
            )
        input_ids, attention_mask = result["input_ids"], result["attention_mask"]
        input_ids = input_ids[0] if input_ids.dim() == 2 else input_ids
        attention_mask = attention_mask[0] if attention_mask.dim() == 2 else attention_mask
        if input_ids.shape[0] > config.max_length:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        output = {
            **dict.fromkeys(VLM_OUTPUT_FEATURES),
            **_vision_columns(result),
            "input_ids": input_ids.tolist(),
            "attention_mask": attention_mask.tolist(),
        }
        output["labels"] = _vlm_labels(
            output["input_ids"],
            output["attention_mask"],
            tokenizer=tokenizer,
            config=config,
            response_token_ids=response_token_ids,
            image_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
        return output
    except _VLM_ROW_DATA_ERRORS as e:
        logger.warning(f"Dropping VLM example ({type(e).__name__}: {e})")
        return dict.fromkeys(VLM_OUTPUT_FEATURES)


def tokenize_vlm_dataset(
    dataset: Dataset,
    processor: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids with expanded placeholders, attention_mask, labels, fp16 ``pixel_values`` and their patch grid;
    resolves unset terminators."""
    unrendered = [knob for knob in (*TEMPLATE_COLUMN_KNOBS, "interleaved_thinking") if getattr(config, knob)]
    if unrendered:
        raise NotImplementedError(
            f"VLM offline preprocessing does not render {unrendered} — the preprocessed tokenization would silently "
            f"diverge from the runtime render. Train these datasets through the runtime VLM path instead."
        )
    logger.info(f"Tokenizing VLM {split_name} split ({len(dataset)} examples)...")

    processor = install_processor_backend(processor, config.tokenizer_backend)
    tokenizer = resolve_tokenizer(processor)
    if eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)
    tokenize_row = functools.partial(
        tokenize_vlm_row,
        config=config,
        processor=processor,
        tokenizer=tokenizer,
        response_token_ids=(
            tokenize_response_template(config.assistant_message_template, tokenizer)
            if config.train_on_completions_only
            else None
        ),
        # Read once from the full vocab; sorted so the key does not depend on set order.
        image_token_ids=tuple(sorted(resolve_image_token_ids(tokenizer, processor))),
        eos_token_ids=eos_token_ids,
        span_bounds=(
            resolve_span_bounds(tokenizer, config.assistant_message_template, eos_token_ids, template_owner=processor)
            if config.train_on_completions_only
            else None
        ),
    )
    tokenized = coordinated_map(
        dataset,
        tokenize_row,
        desc=f"tokenizing VLM {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        remove_columns=[col for col in dataset.column_names if col not in VLM_OUTPUT_FEATURES],
        features=VLM_OUTPUT_FEATURES,
        # The key reads ``config`` by type alone, so every field the row reads rides here; the pixel budget lives on
        # the image processor.
        cache_key_extras={
            "max_length": config.max_length,
            "conversation_field": config.conversation_field,
            "system_prompt": config.system_prompt,
            "model_supports_system_role": config.model_supports_system_role,
            "images_field": config.images_field,
            "train_on_completions_only": config.train_on_completions_only,
            "assistant_template": config.assistant_message_template,
            "eos_token_ids": sorted(eos_token_ids),
            "min_pixels": config.min_pixels,
            "max_pixels": config.max_pixels,
        },
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="VLM tokenization",
        cause=(
            "a wrong field name (check conversation_field), a processor that cannot render the "
            "conversations, or an assistant_message_template that does not match the rendered "
            "assistant turn"
        ),
        context=f"VLM tokenization of '{split_name}'",
    )
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized
