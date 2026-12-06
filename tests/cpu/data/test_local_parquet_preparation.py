"""The offline Parquet loader defers data reads and preserves the eager path for splitting."""

import pyarrow.parquet as pq
import pytest
from datasets import Dataset

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import (
    PrepareDatasetArguments,
    load_input_dataset,
    require_declared_columns,
)


def test_preparation_reads_only_the_footer_until_rows_are_needed(tmp_path, monkeypatch):
    source = tmp_path / "input.parquet"
    Dataset.from_dict({"text": ["one", "two"], "other": [1, 2]}).to_parquet(str(source))
    args = PrepareDatasetArguments(input=f"file://{source}", output=str(tmp_path / "output"))
    read_table = pq.read_table
    table_reads = []

    def record_read(*args, **kwargs):
        table_reads.append(kwargs.get("columns"))
        return read_table(*args, **kwargs)

    monkeypatch.setattr(pq, "read_table", record_read)
    unused = load_input_dataset(args)
    del unused
    assert table_reads == []

    loaded = load_input_dataset(args)
    config = PreprocessingConfig(model_name_or_path="model", mode="text")
    require_declared_columns(loaded, config, args.input)
    train = loaded["train"]
    assert len(train) == 2
    assert train.column_names == ["text", "other"]
    assert table_reads == []

    assert train[0] == {"text": "one", "other": 1}
    assert train[1] == {"text": "two", "other": 2}
    assert table_reads == [None]


def test_preparation_test_size_returns_eager_datasets(tmp_path):
    source = tmp_path / "input.parquet"
    Dataset.from_dict({"text": ["one", "two", "three", "four"]}).to_parquet(str(source))
    args = PrepareDatasetArguments(input=str(source), output=str(tmp_path / "output"), test_size=0.25)

    split = load_input_dataset(args)

    assert type(split["train"]) is type(split["test"]) is Dataset
    assert (len(split["train"]), len(split["test"])) == (3, 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
