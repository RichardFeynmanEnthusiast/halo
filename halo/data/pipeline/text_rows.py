"""Text row processors: the per-row and batched chat render and tokenization maps over a text corpus."""

import contextlib
import functools
import weakref
from collections.abc import Callable
from typing import Any

import pyarrow as pa
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.pipeline.text_window_worker import (
    INT32_MAX,
    build_token_table,
    encode_fast_text_table,
    finish_encoded_rows,
)
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, resolve_tokenizer_probe_texts
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)

_fast_backend_cache: weakref.WeakKeyDictionary[Any, tuple[tuple[int | None, bool], tuple[bool, str | None, bool]]] = (
    weakref.WeakKeyDictionary()
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def uses_int32_token_ids(tokenizer: Any) -> bool:
    """Whether ``tokenizer`` token IDs fit in signed 32-bit Arrow integers."""
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if isinstance(vocab_size, int) and vocab_size > INT32_MAX:
        return False
    with contextlib.suppress(TypeError):
        if len(tokenizer) > INT32_MAX:
            return False
    return True


def resolve_fast_backend(tokenizer: Any) -> tuple[bool, str | None, bool]:
    """Cached ``(supported, normalized_json, encode_special_tokens)`` for ``tokenizer`` without starting Rayon."""
    if type(tokenizer) is GigatokenTokenizerProxy:
        return (False, None, False)
    split_special_tokens = bool(getattr(tokenizer, "split_special_tokens", False))
    try:
        tok_len: int | None = len(tokenizer)
    except TypeError:
        tok_len = None
    state_key = (tok_len, split_special_tokens)
    try:
        cached = _fast_backend_cache.get(tokenizer)
    except TypeError:
        cached = None
    if cached is not None and cached[0] == state_key:
        return cached[1]

    entry: tuple[bool, str | None, bool] = (False, None, False)
    if getattr(tokenizer, "is_fast", False) and getattr(tokenizer, "backend_tokenizer", None) is not None:
        try:
            backend_tok = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
            backend_tok.no_truncation()
            backend_tok.no_padding()
            # ``Tokenizer.to_str()`` does not serialize ``encode_special_tokens``, so carry it explicitly.
            backend_tok.encode_special_tokens = split_special_tokens
            # Probe with single `.encode` so the parent process never initializes Rayon before fork.
            if all(
                backend_tok.encode(text, add_special_tokens=False).ids
                == list(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])
                for text in resolve_tokenizer_probe_texts(tokenizer)
            ):
                entry = (True, backend_tok.to_str(), split_special_tokens)
        except Exception:
            entry = (False, None, False)
    with contextlib.suppress(TypeError):
        _fast_backend_cache[tokenizer] = (state_key, entry)
    return entry


def _encode_fallback_texts(valid_texts: list[str], tokenizer: Any) -> list[list[int]]:
    if isinstance(tokenizer, PreTrainedTokenizerBase) and type(tokenizer) is not GigatokenTokenizerProxy:
        return tokenizer(valid_texts, add_special_tokens=False, truncation=False)["input_ids"]
    return [list(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]) for text in valid_texts]


def encode_text_batch_table(
    texts: list[Any],
    *,
    backend_json: str | None = None,
    encode_special_tokens: bool = False,
    tokenizer: Any = None,
    max_length: int,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    include_attention_mask: bool,
    use_int32: bool = True,
    texts_pre_filtered: bool = False,
) -> pa.Table:
    """Batch-encode raw texts into a typed Arrow table, dropping empty or rejected rows inline."""
    valid_texts = texts if texts_pre_filtered else [t for t in texts if isinstance(t, str) and t]
    if not valid_texts:
        return build_token_table([], use_int32, include_attention_mask)
    if backend_json is not None:
        return encode_fast_text_table(
            valid_texts,
            backend_json=backend_json,
            encode_special_tokens=encode_special_tokens,
            max_length=max_length,
            eos_id=eos_id,
            append_eos=append_eos,
            truncate=truncate,
            include_attention_mask=include_attention_mask,
            use_int32=use_int32,
        )
    return finish_encoded_rows(
        _encode_fallback_texts(valid_texts, tokenizer),
        max_length=max_length,
        eos_id=eos_id,
        append_eos=append_eos,
        truncate=truncate,
        include_attention_mask=include_attention_mask,
        use_int32=use_int32,
    )


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str,
    append_eos: bool,
    truncate: bool = True,
    *,
    include_attention_mask: bool = True,
) -> Callable[[dict[str, Any]], pa.Table]:
    """Batched row map for raw-text documents that drops rejected rows and omits unused masks inline."""
    eos_id = tokenizer.eos_token_id
    use_int32 = uses_int32_token_ids(tokenizer)
    use_fast, backend_json, encode_special_tokens = resolve_fast_backend(tokenizer)
    fallback_tokenizer = None if use_fast else tokenizer

    def process_batch(batch: dict[str, Any]) -> pa.Table:
        return encode_text_batch_table(
            batch[text_field],
            backend_json=backend_json,
            encode_special_tokens=encode_special_tokens,
            tokenizer=fallback_tokenizer,
            max_length=max_length,
            eos_id=eos_id,
            append_eos=append_eos,
            truncate=truncate,
            include_attention_mask=include_attention_mask,
            use_int32=use_int32,
        )

    return process_batch


def build_chat_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
    include_attention_mask: bool = True,
) -> Callable[[dict[str, Any]], pa.Table]:
    """Batched chat map dropping over-length/empty rows inline and omitting ``attention_mask`` when requested."""
    use_int32 = uses_int32_token_ids(tokenizer)
    tokenize_row = functools.partial(
        tokenize_training_row,
        tokenizer=tokenizer,
        eos_token_ids=eos_token_ids,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )

    def process_batch(batch: dict[str, Any]) -> pa.Table:
        columns = list(batch.keys())
        num_rows = len(batch[columns[0]]) if columns else 0
        rows: list[list[int]] = []
        for idx in range(num_rows):
            row = {col: batch[col][idx] for col in columns}
            ids = tokenize_row(row)["input_ids"]
            if ids and len(ids) <= max_length:
                rows.append(ids)
        return build_token_table(rows, use_int32, include_attention_mask)

    return process_batch
