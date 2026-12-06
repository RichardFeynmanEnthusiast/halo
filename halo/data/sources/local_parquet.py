"""Single-file Parquet input and its footer-backed view for offline preparation."""

import hashlib
import os
from glob import has_magic

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, Split
from datasets.table import InMemoryTable

from halo.data.sources.paths import data_file_builder

_FOOTER_ATTRIBUTES = frozenset(
    {"__class__", "__del__", "__len__", "column_names", "is_materialized", "materialize", "parquet_path"}
)


def is_local_parquet_file(path: str) -> bool:
    """Whether ``path`` names a single existing local Parquet file with no glob or URI syntax."""
    return (
        data_file_builder(path) == "parquet"
        and not has_magic(path)
        and "::" not in path
        and "://" not in path
        and os.path.isfile(path)
    )


def load_local_parquet(path: str) -> Dataset:
    """Read one local Parquet file into memory with a content-derived dataset fingerprint."""
    with pa.memory_map(path) as source:
        fingerprint = hashlib.sha256(source.read_buffer()).hexdigest()
        source.seek(0)
        table = pq.read_table(source, memory_map=True)
    return Dataset(InMemoryTable(table), split=Split.TRAIN, fingerprint=fingerprint)


class LocalParquetDataset(Dataset):
    """Expose the Parquet footer until an operation needs the full Hugging Face dataset."""

    def __init__(self, path: str, source: str) -> None:
        try:
            with pq.ParquetFile(path, memory_map=True) as parquet:
                rows, columns = parquet.metadata.num_rows, parquet.schema_arrow.names
        except (OSError, ValueError) as exc:
            raise FileNotFoundError(f"Could not read the Parquet footer at '{source}': {exc}") from exc
        object.__setattr__(self, "_halo_parquet_path", path)
        object.__setattr__(self, "_halo_rows", rows)
        object.__setattr__(self, "_halo_columns", columns)
        object.__setattr__(self, "_halo_dataset", None)

    @property
    def parquet_path(self) -> str:
        return self._halo_parquet_path

    @property
    def column_names(self) -> list[str]:
        return self._halo_dataset.column_names if self.is_materialized else self._halo_columns.copy()

    @property
    def is_materialized(self) -> bool:
        return self._halo_dataset is not None

    def materialize(self) -> Dataset:
        if not self.is_materialized:
            object.__setattr__(self, "_halo_dataset", load_local_parquet(self._halo_parquet_path))
        return self._halo_dataset

    def __len__(self) -> int:
        return len(self._halo_dataset) if self.is_materialized else self._halo_rows

    def __exit__(self, exc_type, exc_value, traceback):
        if self.is_materialized:
            return self._halo_dataset.__exit__(exc_type, exc_value, traceback)
        return None

    def __getattribute__(self, name: str):
        if name.startswith("_halo_") or name in _FOOTER_ATTRIBUTES:
            return object.__getattribute__(self, name)
        return getattr(self.materialize(), name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.materialize(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(self.materialize(), name)

    def __del__(self) -> None:
        # Dataset.__del__ probes _data, which would read the file just to discard it.
        pass

    def __reduce_ex__(self, protocol: int):
        return self.materialize().__reduce_ex__(protocol)
