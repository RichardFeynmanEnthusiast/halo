"""Read local tokenizer settings before the Hugging Face backend is needed."""

import json
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from tokenizers import AddedToken, Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast
from transformers.utils import is_mistral_common_available

from halo.model_loading.tokenizer_setup import set_run_chat_template

_OVERRIDE_FIELDS = ("pad_token", "eos_token", "bos_token", "chat_template")
_HEADER_PREFIX_BYTES = 524_288
_JSON_WHITESPACE = " \t\r\n"
_RAW_CONFIG_FIELDS = frozenset(
    {
        "added_tokens_decoder",
        "backend",
        "chat_template",
        "clean_up_tokenization_spaces",
        "extra_special_tokens",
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
        "verify_raw_tokenizer",
        "resolve_eos_token_id",
    }
)


def apply_tokenizer_overrides(tokenizer, config) -> None:
    """Apply the bake's overrides and default its padding token to EOS."""
    for name in ("pad_token", "eos_token", "bos_token"):
        if value := getattr(config, name):
            setattr(tokenizer, name, value)
    if config.chat_template:
        set_run_chat_template(tokenizer, config.chat_template)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def _token_content(value):
    return value.get("content") if isinstance(value, dict) else value


def _skip_json_ws(raw: str, pos: int, limit: int) -> int:
    while pos < limit and raw[pos] in _JSON_WHITESPACE:
        pos += 1
    return pos


def _parse_json_header_text(raw: str) -> tuple[dict, bool] | None:
    decoder = json.JSONDecoder()
    limit = len(raw)
    pos = _skip_json_ws(raw, 0, limit)
    if pos >= limit or raw[pos] != "{":
        return None
    pos = _skip_json_ws(raw, pos + 1, limit)
    header: dict = {}
    while pos < limit and raw[pos] != "}":
        key, pos = decoder.raw_decode(raw, pos)
        pos = _skip_json_ws(raw, pos, limit)
        if pos >= limit or raw[pos] != ":":
            return None
        pos = _skip_json_ws(raw, pos + 1, limit)
        if key == "model" and pos < limit and raw[pos] == "{":
            mpos = _skip_json_ws(raw, pos + 1, limit)
            model_meta: dict = {}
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


def _read_tokenizer_json_header(path: Path) -> dict | None:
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


def _verify_added_tokens(config: dict, added: dict[int, AddedToken]) -> bool:
    for number, token in (config.get("added_tokens_decoder") or {}).items():
        if not isinstance(token, dict):
            return False
        expected = AddedToken(**{key: value for key, value in token.items() if key != "__type"})
        actual = added.get(int(number))
        if actual is None or actual.__getstate__() != expected.__getstate__():
            return False
    special = [config[name] for name in PreTrainedTokenizerBase.SPECIAL_TOKENS_ATTRIBUTES if config.get(name)] + (
        config.get("extra_special_tokens") or []
    )
    contents = {token.content for token in added.values() if token.special}
    return all(_token_content(token) in contents for token in special)


def _load_hf_tokenizer(path, trust_remote_code, pad_token, eos_token, bos_token, chat_template):
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
    apply_tokenizer_overrides(
        tokenizer,
        SimpleNamespace(pad_token=pad_token, eos_token=eos_token, bos_token=bos_token, chat_template=chat_template),
    )
    return tokenizer


_load_local_hf_tokenizer = lru_cache(maxsize=4)(_load_hf_tokenizer)


class LocalTokenizer(PreTrainedTokenizerBase):
    """Serve cheap tokenizer settings and delegate operations to the exact HF class."""

    def __init__(self, name: str, config_path: Path, settings: tuple):
        with config_path.open(encoding="utf-8") as source:
            config = json.load(source)
        overrides = SimpleNamespace(**dict(zip(_OVERRIDE_FIELDS, settings[1:], strict=True)))
        tokens = SimpleNamespace(**{name: _token_content(config.get(name)) for name in _OVERRIDE_FIELDS[:3]})
        apply_tokenizer_overrides(tokens, overrides)
        object.__setattr__(self, "_local_config", config)
        object.__setattr__(self, "_local_args", (str(config_path.parent), *settings))
        object.__setattr__(self, "_local_tokenizer", None)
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
        object.__setattr__(self, "split_special_tokens", config.get("split_special_tokens", False))
        object.__setattr__(self, "is_fast", True)

    @property
    def eos_token_id(self) -> int | None:
        if self.eos_token is None:
            return None
        return self._local_eos_id if self._local_eos_id is not None else self.materialize().eos_token_id

    @property
    def supports_raw_tokenizer(self) -> bool:
        config = self._local_config
        return (
            self._local_tokenizer is None
            and config.get("backend", "tokenizers") == "tokenizers"
            and config.get("tokenizer_class") == PreTrainedTokenizerFast.__name__
            and config.keys() <= _RAW_CONFIG_FIELDS
            and not isinstance(config.get("extra_special_tokens"), dict)
            and not (is_mistral_common_available() and self.tokenizer_json_path.with_name("tekken.json").is_file())
            and not any(
                self.tokenizer_json_path.with_name(name).is_file()
                for name in ("added_tokens.json", "special_tokens_map.json")
            )
        )

    def inspect_raw_tokenizer_header(self) -> tuple[dict, dict[int, AddedToken], int | None] | None:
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
        if not _verify_added_tokens(self._local_config, added):
            return None
        if self.eos_token is None:
            eos_id = None
        elif self._local_eos_id is not None:
            eos_id = self._local_eos_id
        else:
            eos_id = next((tok_id for tok_id, tok in added.items() if tok.content == self.eos_token), None)
        return header, added, eos_id

    def verify_raw_tokenizer(self, backend: Tokenizer) -> bool:
        """Check that HF's special-token setup cannot change the serialized matcher."""
        return _verify_added_tokens(self._local_config, backend.get_added_tokens_decoder())

    def resolve_eos_token_id(self, backend: Tokenizer) -> int | None:
        if self._local_eos_id is not None:
            return self._local_eos_id
        return backend.token_to_id(self.eos_token) if self.eos_token is not None else None

    def materialize(self) -> PreTrainedTokenizerBase:
        if self._local_tokenizer is None:
            object.__setattr__(self, "_local_tokenizer", _load_local_hf_tokenizer(*self._local_args))
        return self._local_tokenizer

    _materialize = materialize

    def __len__(self) -> int:
        return len(self.materialize())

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


def load_preparation_tokenizer(config) -> LocalTokenizer | PreTrainedTokenizerBase:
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
