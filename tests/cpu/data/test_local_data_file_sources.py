"""A local path classified as a data file loads, the form the rejection-sampling scripts emit; a
``load_from_disk``-only route reads just ``save_to_disk`` directories."""

import json

import pytest
from datasets import ClassLabel, Dataset, Features, Value

from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset
from halo.data.sources.loading import load_dataset_from_source
from halo.data.sources.paths import parse_dataset_source

ROWS = [{"prompt": "a", "label": 0}, {"prompt": "b", "label": 1}, {"prompt": "c", "label": 2}]


def test_jsonl_file_loads_the_rows_it_contains(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in ROWS))

    assert parse_dataset_source(str(path))[0] == "local"
    loaded = load_dataset_from_source(str(path))

    train = loaded["train"] if not isinstance(loaded, Dataset) else loaded
    assert len(train) == len(ROWS), f"expected {len(ROWS)} rows, got {len(train)}"
    assert train["prompt"] == ["a", "b", "c"]


@pytest.mark.parametrize("suffix", [".json", ".parquet", ".csv"])
def test_every_advertised_file_extension_loads(tmp_path, suffix):
    """Each extension `parse_dataset_source` accepts needs a builder, or the claim is false."""
    path = tmp_path / f"samples{suffix}"
    dataset = Dataset.from_list(ROWS)
    if suffix == ".json":
        path.write_text(json.dumps(ROWS))
    elif suffix == ".parquet":
        dataset.to_parquet(str(path))
    else:
        dataset.to_csv(str(path))

    loaded = load_dataset_from_source(str(path))
    train = loaded["train"] if not isinstance(loaded, Dataset) else loaded
    assert len(train) == len(ROWS)


def test_preparation_reads_local_parquet_without_an_arrow_cache(tmp_path):
    path = tmp_path / "samples.parquet"
    features = Features({"text": Value("string"), "label": ClassLabel(names=["yes", "no"])})
    source = Dataset.from_dict({"text": ["hello", None, "", "world"], "label": [0, 1, 1, None]}, features=features)
    source.to_parquet(str(path), batch_size=2)
    args = PrepareDatasetArguments(input=f"file://{path}", output=str(tmp_path / "prepared"))

    loaded = load_input_dataset(args)
    train = loaded["train"]

    assert list(loaded) == ["train"]
    assert train.split == "train"
    assert train.features == features
    assert train[:] == source[:]
    assert train.cache_files == []

    source.select([1, 0, 2, 3]).to_parquet(str(path), batch_size=2)
    replaced = load_input_dataset(args)["train"]
    assert replaced._fingerprint != train._fingerprint
    assert [row["text"] for row in replaced] == [None, "hello", "", "world"]


def test_parquet_glob_keeps_the_disk_backed_loader(tmp_path):
    for idx, row in enumerate(ROWS):
        Dataset.from_list([row]).to_parquet(str(tmp_path / f"samples-{idx}.parquet"))

    loaded = load_dataset_from_source(str(tmp_path / "samples-*.parquet"), keep_local_parquet_in_memory=True)
    assert list(loaded["train"]) == ROWS
    assert loaded["train"].cache_files


def test_saved_directory_still_loads_through_load_from_disk(tmp_path):
    """The file branch must not capture the directory form it shares a source type with."""
    directory = tmp_path / "saved"
    Dataset.from_list(ROWS).save_to_disk(str(directory))

    loaded = load_dataset_from_source(str(directory))
    assert len(loaded) == len(ROWS)


def test_a_missing_data_file_raises_a_named_error(tmp_path):
    """Fail loud and say which forms are legal: a silent empty dataset trains on nothing."""
    with pytest.raises(FileNotFoundError, match="save_to_disk"):
        load_dataset_from_source(str(tmp_path / "absent.jsonl"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
