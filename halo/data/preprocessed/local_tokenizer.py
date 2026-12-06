"""Read local tokenizer settings and header metadata before the Hugging Face backend is needed."""

import json
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tokenizers import AddedToken, Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast
from transformers.utils import is_mistral_common_available

from halo.model_loading.tokenizer_setup import set_run_chat_template

_OVERRIDE_FIELDS = ("pad_token", "eos_token", "bos_token", "chat_template")
_RAW_TOKENIZER_CLASSES = frozenset({PreTrainedTokenizerFast.__name__, "PreTrainedTokenizerFast"})
_HEADER_PREFIX_BYTES = 524_288
_JSON_WHITESPACE = " \t\r\n"
_RAW_CONFIG_FIELDS = frozenset(
    {
        "add_bos_token",
        "add_eos_token",
        "add_prefix_space",
        "added_tokens_decoder",
        "backend",
        "chat_template",
        "clean_up_tokenization_spaces",
        "extra_special_tokens",
        "model_input_names",
        "model_max_length",
        "padding_side",
        "processor_class",
        "split_special_tokens",
        "tokenizer_class",
        "truncation_side",
        *PreTrainedTokenizerBase.SPECIAL_TOKENS_ATTRIBUTES,
    }
)
_METADATA_ATTRIBUTES = frozenset(
    {"name_or_path", "bos_token", "eos_token", "pad_token", "eos_token_id", "is_fast", "split_special_tokens"}
)
_LOCAL_ATTRIBUTES = frozenset(
    {
        "__class__",
        "__call__",
        "__len__",
        "__reduce_ex__",
        "materialize",
        "_materialize",
        "tokenizer_json_path",
        "supports_raw_tokenizer",
        "inspect_raw_tokenizer_header",
        "supports_raw_backend",
        "resolve_eos_token_id",
        "resolve_vocab_size",
        "record_vocab_size",
    }
)


def apply_tokenizer_overrides(tokenizer: Any, config: Any) -> None:
    """Apply the bake's overrides and default its padding token to EOS."""
    for name in ("pad_token", "eos_token", "bos_token"):
        if value := getattr(config, name):
            setattr(tokenizer, name, value)
    if config.chat_template:
        set_run_chat_template(tokenizer, config.chat_template)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def _token_content(value: Any) -> Any:
    return value.get("content") if isinstance(value, dict) else value


def _skip_json_ws(raw: str, pos: int, limit: int) -> int:
    while pos < limit and raw[pos] in _JSON_WHITESPACE:
        pos += 1
    return pos


def _parse_json_header_text(raw: str) -> tuple[dict[str, Any], bool] | None:
    decoder = json.JSONDecoder()
    limit = len(raw)
    pos = _skip_json_ws(raw, 0, limit)
    if pos >= limit or raw[pos] != "{":
        return None
    pos = _skip_json_ws(raw, pos + 1, limit)
    header: dict[str, Any] = {}
    while pos < limit and raw[pos] != "}":
        key, pos = decoder.raw_decode(raw, pos)
        pos = _skip_json_ws(raw, pos, limit)
        if pos >= limit or raw[pos] != ":":
            return None
        pos = _skip_json_ws(raw, pos + 1, limit)
        if key == "model" and pos < limit and raw[pos] == "{":
            mpos = _skip_json_ws(raw, pos + 1, limit)
            model_meta: dict[str, Any] = {}
            while mpos < limit and raw[mpos] != "}":
                mkey, mpos = decoder.raw_decode(raw, mpos)
                mpos = _skip_json_ws(raw, mpos, limit)
                if mpos >= limit or raw[mpos] != ":":
                    return None
                mpos = _skip_json_ws(raw, mpos + 1, limit)
                if mkey in ("vocab", "merges"):
                    header["model"] = model_meta
                    return header, True
                mval, mpos = decoder.raw_decode(raw, mpos)
                model_meta[mkey] = mval
                mpos = _skip_json_ws(raw, mpos, limit)
                if mpos < limit and raw[mpos] == ",":
                    mpos = _skip_json_ws(raw, mpos + 1, limit)
            header["model"] = model_meta
            return header, False
        val, pos = decoder.raw_decode(raw, pos)
        header[key] = val
        pos = _skip_json_ws(raw, pos, limit)
        if pos < limit and raw[pos] == ",":
            pos = _skip_json_ws(raw, pos + 1, limit)
    return (header, False) if pos < limit and raw[pos] == "}" else None


def _read_tokenizer_json_header(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("rb") as source:
            prefix = source.read(_HEADER_PREFIX_BYTES)
        if len(prefix) < _HEADER_PREFIX_BYTES:
            parsed = _parse_json_header_text(prefix.decode("utf-8"))
            return None if parsed is None else parsed[0]
        try:
            parsed = _parse_json_header_text(prefix.decode("utf-8", errors="ignore"))
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None and parsed[1] and "added_tokens" in parsed[0]:
            return parsed[0]
        parsed = _parse_json_header_text(path.read_text(encoding="utf-8"))
        return None if parsed is None else parsed[0]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None


def _read_special_tokens_map(map_path: Path) -> dict[str, Any] | None:
    if not map_path.is_file():
        return {}
    try:
        loaded = json.loads(map_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _supports_special_tokens_map_config(special_map: dict[str, Any] | None, config: dict[str, Any]) -> bool:
    if special_map is None:
        return False
    if not special_map:
        return True
    allowed = frozenset(PreTrainedTokenizerBase.SPECIAL_TOKENS_ATTRIBUTES)
    if not (special_map.keys() <= allowed):
        return False
    for key, map_value in special_map.items():
        if key == "additional_special_tokens":
            cfg_list = config.get(key) or []
            if not isinstance(map_value, list) or not isinstance(cfg_list, list):
                return False
            if [_token_content(item) for item in map_value] != [_token_content(item) for item in cfg_list]:
                return False
        else:
            if _token_content(map_value) != _token_content(config.get(key)):
                return False
    return True


def _matches_special_token_entry(entry: Any, by_content: dict[str, AddedToken]) -> bool:
    content = _token_content(entry)
    if not isinstance(content, str) or content not in by_content:
        return False
    actual = by_content[content]
    if not actual.special:
        return False
    if isinstance(entry, dict):
        expected = AddedToken(**{k: v for k, v in entry.items() if k not in ("__type", "special")}, special=True)
        return actual.__getstate__() == expected.__getstate__()
    return True


def _verify_added_tokens(
    config: dict[str, Any], special_map: dict[str, Any] | None, added: dict[int, AddedToken]
) -> bool:
    if special_map is None:
        return False
    for number, token in (config.get("added_tokens_decoder") or {}).items():
        if not isinstance(token, dict):
            return False
        expected = AddedToken(**{key: value for key, value in token.items() if key != "__type"})
        actual = added.get(int(number))
        if actual is None or actual.__getstate__() != expected.__getstate__():
            return False

    by_content = {token.content: token for token in added.values() if token.special}
    extra_raw = config.get("extra_special_tokens")
    if isinstance(extra_raw, dict):
        if extra_raw:
            return False
        extra_list: list[Any] = []
    else:
        extra_list = list(extra_raw or ())

    for name in PreTrainedTokenizerBase.SPECIAL_TOKENS_ATTRIBUTES:
        cfg_val = config.get(name)
        if not cfg_val:
            continue
        if name == "additional_special_tokens" and isinstance(cfg_val, list):
            if not all(_matches_special_token_entry(item, by_content) for item in cfg_val):
                return False
        elif not _matches_special_token_entry(cfg_val, by_content):
            return False
    if not all(_matches_special_token_entry(item, by_content) for item in extra_list):
        return False
    for name, map_val in special_map.items():
        if not map_val:
            continue
        if name == "additional_special_tokens" and isinstance(map_val, list):
            if not all(_matches_special_token_entry(item, by_content) for item in map_val):
                return False
        elif not _matches_special_token_entry(map_val, by_content):
            return False
    return True


def _fast_bpe_vocab_size(raw_bytes: bytes, added: list[Any] | None = None) -> int | None:
    """Decode only ``model.vocab`` and ``added_tokens``, skipping multi-MB ``merges`` arrays when present."""
    model_pos = raw_bytes.find(b'"model"')
    if model_pos < 0:
        return None
    vocab_pos = raw_bytes.find(b'"vocab"', model_pos)
    merges_pos = raw_bytes.find(b'"merges"', vocab_pos if vocab_pos >= 0 else model_pos)
    if vocab_pos < 0 or merges_pos <= vocab_pos:
        return None
    colon_pos = raw_bytes.find(b":", vocab_pos + 7, merges_pos)
    brace_pos = raw_bytes.find(b"{", colon_pos + 1, merges_pos) if colon_pos >= 0 else -1
    if brace_pos < 0:
        return None
    try:
        decoder = json.JSONDecoder()
        if added is None:
            prefix_text = raw_bytes[:model_pos].decode("utf-8")
            added_key = prefix_text.find('"added_tokens"')
            if added_key >= 0:
                bracket_pos = prefix_text.find("[", added_key + 14)
                added = decoder.raw_decode(prefix_text, bracket_pos)[0] if bracket_pos >= 0 else []
            else:
                added = []
        vocab, _ = decoder.raw_decode(raw_bytes[brace_pos:merges_pos].decode("utf-8"), 0)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(vocab, dict) or not isinstance(added, list):
        return None
    extra = sum(1 for entry in added if isinstance(entry, dict) and entry.get("content") not in vocab)
    return len(vocab) + extra


def _compute_raw_vocab_size(tokenizer_json_path: Path) -> int | None:
    try:
        raw_bytes = tokenizer_json_path.read_bytes()
        fast = _fast_bpe_vocab_size(raw_bytes)
        if fast is not None:
            return fast
        raw = json.loads(raw_bytes)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    model = raw.get("model")
    if not isinstance(model, dict):
        return None
    vocab = model.get("vocab")
    added = raw.get("added_tokens") or ()
    if isinstance(vocab, dict):
        extra = sum(1 for entry in added if isinstance(entry, dict) and entry.get("content") not in vocab)
        return len(vocab) + extra
    if isinstance(vocab, list):
        pieces = {item[0] for item in vocab if isinstance(item, list) and item and isinstance(item[0], str)}
        extra = sum(1 for entry in added if isinstance(entry, dict) and entry.get("content") not in pieces)
        return len(pieces) + extra
    return None


def _load_hf_tokenizer(path, trust_remote_code, pad_token, eos_token, bos_token, chat_template):
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
    apply_tokenizer_overrides(
        tokenizer,
        SimpleNamespace(pad_token=pad_token, eos_token=eos_token, bos_token=bos_token, chat_template=chat_template),
    )
    return tokenizer


_load_local_hf_tokenizer = lru_cache(maxsize=4)(_load_hf_tokenizer)


class LocalTokenizer(PreTrainedTokenizerBase):
    """Serve cheap tokenizer settings and delegate full operations to the exact HF class on demand."""

    def __init__(self, name: str, config_path: Path, settings: tuple) -> None:
        with config_path.open(encoding="utf-8") as source:
            config = json.load(source)
        special_map = _read_special_tokens_map(config_path.with_name("special_tokens_map.json"))
        overrides = SimpleNamespace(**dict(zip(_OVERRIDE_FIELDS, settings[1:], strict=True)))
        tokens = SimpleNamespace(**{field: _token_content(config.get(field)) for field in _OVERRIDE_FIELDS[:3]})
        apply_tokenizer_overrides(tokens, overrides)
        object.__setattr__(self, "_local_config", config)
        object.__setattr__(self, "_local_special_map", special_map)
        object.__setattr__(self, "_local_overrides", overrides)
        object.__setattr__(self, "_local_args", (str(config_path.parent), *settings))
        object.__setattr__(self, "_local_tokenizer", None)
        object.__setattr__(self, "_local_vocab_size", None)
        object.__setattr__(
            self,
            "_local_eos_id",
            next(
                (
                    int(number)
                    for number, token in (config.get("added_tokens_decoder") or {}).items()
                    if _token_content(token) == tokens.eos_token
                ),
                None,
            ),
        )
        object.__setattr__(self, "name_or_path", name)
        object.__setattr__(self, "tokenizer_json_path", config_path.with_name("tokenizer.json"))
        for field in _OVERRIDE_FIELDS[:3]:
            object.__setattr__(self, field, getattr(tokens, field))
        object.__setattr__(self, "split_special_tokens", bool(config.get("split_special_tokens", False)))
        object.__setattr__(self, "is_fast", True)

    @property
    def eos_token_id(self) -> int | None:
        if self.eos_token is None:
            return None
        return self._local_eos_id if self._local_eos_id is not None else self.materialize().eos_token_id

    @property
    def supports_raw_tokenizer(self) -> bool:
        config = self._local_config
        extra = config.get("extra_special_tokens")
        overrides = self._local_overrides
        has_token_override = any(getattr(overrides, field) is not None for field in _OVERRIDE_FIELDS[:3])
        return (
            self._local_tokenizer is None
            and not has_token_override
            and config.get("backend", "tokenizers") == "tokenizers"
            and config.get("tokenizer_class") in _RAW_TOKENIZER_CLASSES
            and config.keys() <= _RAW_CONFIG_FIELDS
            and not config.get("add_prefix_space", False)
            and not (isinstance(extra, dict) and bool(extra))
            and _supports_special_tokens_map_config(self._local_special_map, config)
            and not (is_mistral_common_available() and self.tokenizer_json_path.with_name("tekken.json").is_file())
            and not self.tokenizer_json_path.with_name("added_tokens.json").is_file()
        )

    def inspect_raw_tokenizer_header(self) -> tuple[dict[str, Any], dict[int, AddedToken], int | None] | None:
        """Read and verify ``tokenizer.json`` metadata and added tokens without parsing ``vocab`` or ``merges``."""
        header = _read_tokenizer_json_header(self.tokenizer_json_path)
        if header is None:
            return None
        try:
            added = {
                int(entry["id"]): AddedToken(**{key: value for key, value in entry.items() if key != "id"})
                for entry in (header.get("added_tokens") or ())
            }
        except (KeyError, TypeError, ValueError):
            return None
        if not _verify_added_tokens(self._local_config, self._local_special_map, added):
            return None
        if self.eos_token is None:
            eos_id = None
        elif self._local_eos_id is not None:
            eos_id = self._local_eos_id
        else:
            eos_id = next((tok_id for tok_id, tok in added.items() if tok.content == self.eos_token), None)
        return header, added, eos_id

    def supports_raw_backend(self, backend: Tokenizer) -> bool:
        """Check that HF's special-token setup cannot change the serialized matcher."""
        return _verify_added_tokens(self._local_config, self._local_special_map, backend.get_added_tokens_decoder())

    def resolve_eos_token_id(self, backend: Tokenizer) -> int | None:
        if self._local_eos_id is not None:
            return self._local_eos_id
        return backend.token_to_id(self.eos_token) if self.eos_token is not None else None

    def record_vocab_size(self, vocab_size: int) -> None:
        """Record a verified ``tokenizer.json`` vocabulary size without materializing ``AutoTokenizer``."""
        object.__setattr__(self, "_local_vocab_size", int(vocab_size))

    def resolve_vocab_size(self) -> int:
        """Return exact ``len(tokenizer)`` from ``tokenizer.json`` when verified, else materialize it."""
        if self._local_tokenizer is not None:
            return len(self._local_tokenizer)
        if self._local_vocab_size is not None:
            return self._local_vocab_size
        if self.supports_raw_tokenizer and self.inspect_raw_tokenizer_header() is not None:
            computed = _compute_raw_vocab_size(self.tokenizer_json_path)
            if computed is not None:
                object.__setattr__(self, "_local_vocab_size", computed)
                return computed
        return len(self.materialize())

    def materialize(self) -> PreTrainedTokenizerBase:
        if self._local_tokenizer is None:
            object.__setattr__(self, "_local_tokenizer", _load_local_hf_tokenizer(*self._local_args))
        return self._local_tokenizer

    _materialize = materialize

    def __len__(self) -> int:
        return self.resolve_vocab_size()

    def __call__(self, *args, **kwargs):
        return self.materialize()(*args, **kwargs)

    def __reduce_ex__(self, protocol: int):
        return self.materialize().__reduce_ex__(protocol)

    def __getattribute__(self, name: str):
        if name.startswith("_local_") or name in _LOCAL_ATTRIBUTES:
            return object.__getattribute__(self, name)
        if name in _METADATA_ATTRIBUTES and self._local_tokenizer is None:
            return object.__getattribute__(self, name)
        return getattr(self.materialize(), name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.materialize(), name, value)


def load_preparation_tokenizer(config: Any) -> LocalTokenizer | PreTrainedTokenizerBase:
    """Defer loading local fast tokenizer files when remote code is disabled."""
    name = config.model_name_or_path
    settings = (config.trust_remote_code, *(getattr(config, field) for field in _OVERRIDE_FIELDS))
    directory = Path(os.path.abspath(name))
    if directory.is_dir():
        config_path = directory / "tokenizer_config.json"
        if not config.trust_remote_code and config_path.is_file() and (directory / "tokenizer.json").is_file():
            return LocalTokenizer(name, config_path, settings)
        return _load_local_hf_tokenizer(str(directory), *settings)
    return _load_hf_tokenizer(name, *settings)
