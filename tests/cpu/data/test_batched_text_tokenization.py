#!/usr/bin/env python
"""The in-memory text bake matches row-wise tokenization and keeps Arrow's storage types."""

import os
import signal
from pathlib import Path

import pytest
from datasets import Dataset
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_filter, coordinated_map, scratch_dataset_maps
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import text_tokenization, tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig


@pytest.fixture
def tokenizer():
    model = WordLevel({"<unk>": 0, "</s>": 1, "one": 2, "two": 3, "three": 4, "four": 5}, unk_token="<unk>")
    backend = Tokenizer(model)
    backend.pre_tokenizer = WhitespaceSplit()
    backend.add_special_tokens([AddedToken("<control>", special=True, lstrip=True)])
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="</s>")


@pytest.mark.parametrize(
    ("append_eos", "pack_sequences", "max_length", "split_special_tokens", "has_eos"),
    [
        (True, False, 3, False, True),
        (True, False, 1, False, True),
        (False, False, 3, True, True),
        (True, False, 3, False, False),
        (True, True, 3, False, True),
        (False, True, 3, False, True),
    ],
)
@pytest.mark.skipif(not hasattr(os, "posix_spawn"), reason="The leaf worker path requires POSIX spawn")
def test_batched_text_matches_row_map(
    tokenizer, monkeypatch, tmp_path, append_eos, pack_sequences, max_length, split_special_tokens, has_eos
):
    tokenizer.split_special_tokens = split_special_tokens
    if not has_eos:
        tokenizer.eos_token = None
    dataset = Dataset.from_dict(
        {
            "body": ["one", None, "one   <control>two", "one two three four", "", " \t ", "four"],
            "labels": list(range(7)),
        },
        split="train",
    ).select([4, 1, 3, 0, 2, 5, 6, 2])
    config = PreprocessingConfig(
        model_name_or_path="test/tokenizer",
        mode="text",
        text_field="body",
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        max_length=max_length,
    )
    row = build_text_row_processor(tokenizer, max_length, "body", append_eos, truncate=not pack_sequences)
    with scratch_dataset_maps(str(tmp_path / "legacy")):
        mapped = coordinated_map(dataset, row, remove_columns=dataset.column_names, num_proc=1)
        expected = coordinated_filter(mapped, is_valid_example, num_proc=1)

    def reject_map(*args, **kwargs):
        pytest.fail("Fast raw text should skip both coordinated worker passes")

    worker_pids = []
    worker_dirs = set()
    real_spawn = os.posix_spawn

    def record_spawn(executable, argv, env, **kwargs):
        assert argv[1:3] == ["-I", "-B"]
        assert Path(argv[3]).name == "text_tokenizer_worker.py"
        assert env["RAYON_NUM_THREADS"] == "1"
        assert env["TOKENIZERS_PARALLELISM"] == "false"
        worker_dirs.add(Path(argv[4]).parent)
        pid = real_spawn(executable, argv, env, **kwargs)
        worker_pids.append(pid)
        return pid

    tokenizer.backend_tokenizer.encode_special_tokens = not split_special_tokens
    tokenizer.backend_tokenizer.enable_padding(length=5)
    tokenizer.backend_tokenizer.enable_truncation(max_length=1)
    monkeypatch.setattr(text_tokenization.os, "posix_spawn", record_spawn)
    monkeypatch.setattr(text_tokenization, "_worker_scratch_dir", lambda footprint: str(tmp_path))
    monkeypatch.setattr(tokenization, "coordinated_map", reject_map)
    monkeypatch.setattr(tokenization, "coordinated_filter", reject_map)
    monkeypatch.setattr(tokenization, "available_cpu_count", lambda: 2)
    monkeypatch.setenv("HALO_DATASET_NUM_PROC", "3")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    actual = tokenization.tokenize_dataset(dataset, tokenizer, config)

    assert len(worker_pids) == 2
    for pid in worker_pids:
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
    assert len(worker_dirs) == 1
    assert not next(iter(worker_dirs)).exists()
    assert actual.to_dict() == expected.to_dict()
    assert actual.data.schema.remove_metadata() == expected.data.schema.remove_metadata()
    assert actual.features == expected.features
    assert actual.split == expected.split
    assert actual.cache_files == []
    assert os.environ["TOKENIZERS_PARALLELISM"] == "true"
    assert "RAYON_NUM_THREADS" not in os.environ


@pytest.mark.skipif(not hasattr(os, "posix_spawn"), reason="The leaf worker path requires POSIX spawn")
@pytest.mark.parametrize("spawn_fails", [False, True])
def test_failure_reaps_started_tokenizer_workers(tokenizer, monkeypatch, tmp_path, spawn_fails):
    config = PreprocessingConfig(model_name_or_path="test/tokenizer", mode="text", num_proc=2)
    dataset = Dataset.from_dict({"text": ["one", "two", "three", "four"]})
    real_spawn = os.posix_spawn
    workers = []

    def spawn_test_worker(executable, argv, env, **kwargs):
        if spawn_fails and workers:
            raise OSError("injected tokenizer spawn failure")
        child_code = "raise SystemExit(7)" if not spawn_fails and not workers else "import time; time.sleep(60)"
        pid = real_spawn(executable, [executable, "-I", "-c", child_code], env, **kwargs)
        workers.append((pid, Path(argv[4]).parent))
        return pid

    monkeypatch.setattr(tokenization, "available_cpu_count", lambda: 2)
    monkeypatch.setattr(text_tokenization, "_worker_scratch_dir", lambda footprint: str(tmp_path))
    monkeypatch.setattr(text_tokenization.os, "posix_spawn", spawn_test_worker)
    match = "injected tokenizer spawn failure" if spawn_fails else "exited with status 7"
    try:
        with pytest.raises((OSError, RuntimeError), match=match):
            tokenization.tokenize_dataset(dataset, tokenizer, config)
        assert len(workers) == (1 if spawn_fails else 2)
        for pid, scratch in workers:
            with pytest.raises(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
            assert not scratch.exists()
    finally:
        for pid, _ in workers:
            try:
                if os.waitpid(pid, os.WNOHANG)[0] == 0:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
            except ChildProcessError:
                pass


@pytest.mark.parametrize("texts", [[None, ""], [13, 42], [" ", "\t"]])
def test_batched_text_rejects_split_without_tokens(tokenizer, texts):
    config = PreprocessingConfig(model_name_or_path="test/tokenizer", mode="text", append_eos=False, num_proc=1)

    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped during tokenization"):
        tokenization.tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)


def test_custom_fast_tokenizer_keeps_its_python_row_processing(tokenizer, monkeypatch, tmp_path):
    class RewritingTokenizer(PreTrainedTokenizerFast):
        def __call__(self, text, **kwargs):
            return super().__call__("two" if text == "one" else text, **kwargs)

    def reject_worker(*args, **kwargs):
        pytest.fail("The backend worker would bypass the Python text rewrite")

    custom = RewritingTokenizer(tokenizer_object=tokenizer.backend_tokenizer, eos_token=tokenizer.eos_token)
    config = PreprocessingConfig(model_name_or_path="test/tokenizer", mode="text", num_proc=1)
    monkeypatch.setattr(tokenization, "build_tokenized_text_table", reject_worker)
    with scratch_dataset_maps(str(tmp_path / "legacy")):
        actual = tokenization.tokenize_dataset(Dataset.from_dict({"text": ["one", "three"]}), custom, config)

    assert actual["input_ids"] == [[3, 1], [4, 1]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
