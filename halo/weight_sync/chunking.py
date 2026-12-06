"""How the streamed weight sync cuts its chunks. Snapshots stay off pinned host memory, as a chunk that transits the
host is copied out and back over PCIe, and those two copies would set the rate instead of the fabric."""

import functools
from collections.abc import Callable, Iterable

import torch
from torch.distributed.tensor import DTensor

from halo.env import env_positive_int, env_str
from halo.kernels.lowp.block_fp8 import SCALE_SUFFIX

# Read once at import. Smaller GPUs (< 120 GiB) stay on 1 GiB chunks; larger GPUs use fast-start 1.5 GiB then 6 GiB
# unless HALO_WEIGHT_SYNC_CHUNK_MB pins an explicit budget.
_CHUNK_MB_ENV = "HALO_WEIGHT_SYNC_CHUNK_MB"
DEFAULT_CHUNK_BYTES = 1024 * 1024 * 1024
WEIGHT_SYNC_CHUNK_BYTES = env_positive_int(_CHUNK_MB_ENV, DEFAULT_CHUNK_BYTES >> 20) << 20
# A budget the run sets holds on every device.
_BUDGET_PINNED = env_str(_CHUNK_MB_ENV) is not None
# On a sync GPU this large an unpinned budget rises from 1.5 GiB on chunk 0 to 6 GiB on steady chunks: vLLM only
# allocates 256 MiB x 2 packed buffers regardless of chunk size.
LARGE_DEVICE_MEMORY_BYTES = 120 << 30
LARGE_DEVICE_CHUNK_BYTES = 4 << 30
LARGE_DEVICE_FIRST_CHUNK_BYTES = 1536 << 20
LARGE_DEVICE_STEADY_CHUNK_BYTES = 6144 << 20

# A block-FP8 weight and its scale are one co-load group of two, found by dtype and name, as the engine re-derives a
# layer's kernel tensors only once both have landed.
_FP8_PAIR_GROUP = -1
_FP8_PAIR_SIZE = 2


def describe_chunk(chunk: list[tuple[str, torch.Tensor]]) -> tuple[list[str], list[str], list[list[int]]]:
    """``(names, dtype names, shapes)`` of one chunk in wire order, as both engines' update requests declare it."""
    names = [name for name, _ in chunk]
    dtypes = [str(param.dtype).split(".")[-1] for _, param in chunk]
    shapes = [list(param.shape) for _, param in chunk]
    return names, dtypes, shapes


def _co_load_key(name: str, tensor: torch.Tensor, groups: tuple[tuple[str, ...], ...]) -> tuple[int, str] | None:
    """``(group index, module prefix)`` of a parameter one of ``groups`` claims, else ``None``; a block-FP8 weight and
    its ``_scale_inv`` share the group :data:`_FP8_PAIR_GROUP` keyed by the weight's name."""
    if tensor.dtype == torch.float8_e4m3fn:
        return _FP8_PAIR_GROUP, name
    if name.endswith(".weight" + SCALE_SUFFIX):
        return _FP8_PAIR_GROUP, name.removesuffix(SCALE_SUFFIX)
    for index, suffixes in enumerate(groups):
        for suffix in suffixes:
            if name == suffix or name.endswith("." + suffix):
                return index, name[: len(name) - len(suffix)]
    return None


def split_co_loaded(
    chunk: list[tuple[str, torch.Tensor]], groups: tuple[tuple[str, ...], ...]
) -> tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]:
    """``(sendable, held)``, order kept: a co-load group not yet complete in ``chunk`` waits for its partners."""
    keys = [_co_load_key(name, tensor, groups) for name, tensor in chunk]
    members: dict[tuple[int, str], set[str]] = {}
    for (name, _), key in zip(chunk, keys, strict=True):
        if key is not None:
            members.setdefault(key, set()).add(name)
    sendable, held = [], []
    for item, key in zip(chunk, keys, strict=True):
        size = None if key is None else _FP8_PAIR_SIZE if key[0] == _FP8_PAIR_GROUP else len(groups[key[0]])
        complete = key is None or len(members[key]) == size
        (sendable if complete else held).append(item)
    return sendable, held


def declared_co_load_groups(
    groups: tuple[tuple[str, ...], ...], module_names: Iterable[str]
) -> tuple[tuple[str, ...], ...]:
    """Narrowed to what ``module_names`` carries; an MLA block without ``q_lora_rank`` has no ``q_a_proj``."""
    names = set(module_names)

    def declared(suffix: str) -> bool:
        module = suffix.rsplit(".", 1)[0]
        return any(name == module or name.endswith("." + module) for name in names)

    return tuple(tuple(suffix for suffix in group if declared(suffix)) for group in groups)


def resolve_sync_device(device: torch.device | str | int) -> torch.device:
    """The explicit ``cuda:N`` form of ``device``, as ``torch.device("cuda")`` compares unequal to ``cuda:0``."""
    resolved = device if isinstance(device, torch.device) else torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


@functools.cache
def _device_memory_bytes(index: int) -> int:
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.get_device_properties(index).total_memory


def is_large_sync_device(device: torch.device | None) -> bool:
    """Whether ``device`` is a CUDA device with at least :data:`LARGE_DEVICE_MEMORY_BYTES`."""
    if device is None or device.type != "cuda":
        return False
    index = (torch.cuda.current_device() if torch.cuda.is_available() else 0) if device.index is None else device.index
    return _device_memory_bytes(index) >= LARGE_DEVICE_MEMORY_BYTES


def chunk_budget(
    device: torch.device | None,
    budget: int = WEIGHT_SYNC_CHUNK_BYTES,
    *,
    chunks_flushed: int | None = None,
) -> int:
    """The chunk budget on sync device ``device``: ``budget`` on < 120 GiB GPUs or when ``HALO_WEIGHT_SYNC_CHUNK_MB``
    is set; on >= 120 GiB GPUs, ``1.5 GiB`` on chunk 0 and ``6 GiB`` on steady chunks (``4 GiB`` when
    ``chunks_flushed is None``)."""
    if _BUDGET_PINNED or not is_large_sync_device(device):
        return budget
    if chunks_flushed is None:
        return max(budget, LARGE_DEVICE_CHUNK_BYTES)
    if budget != WEIGHT_SYNC_CHUNK_BYTES:
        return budget
    return LARGE_DEVICE_FIRST_CHUNK_BYTES if chunks_flushed == 0 else LARGE_DEVICE_STEADY_CHUNK_BYTES


def snapshot_to_sync_device(
    name: str,
    weights: torch.Tensor,
    *,
    device: torch.device | None,
    buffered_bytes: int,
    budget: int,
    flush: Callable[[], None],
    owned: bool = False,
) -> torch.Tensor:
    """A contiguous copy of ``weights`` on ``device`` (the source's when ``None``), after ``flush`` sent the pending
    chunk if ``weights`` would pass ``budget``. An alias would let the next optimizer step rewrite a buffered weight.
    ``owned`` says the caller made ``weights`` for this push and keeps no other reference, so a contiguous one already
    on ``device`` is its own snapshot. Async, completed by the flush. A param no broadcast can carry raises first, before it can quiesce an engine."""
    if isinstance(weights, DTensor):
        raise TypeError(
            f"Parameter {name!r} is a DTensor: the weight-sync client broadcasts raw local storage but "
            f"describes it with the global shape, so a sharded param would be read past its shard. "
            f"Materialize it first (materialize_dtensor / full_tensor)."
        )
    if weights.ndim == 0:
        raise ValueError(
            f"Parameter {name!r} is 0-dimensional: the broadcast protocols re-view every tensor as bytes, "
            f"which needs a last dimension, and the consumer rebuilds it from the declared shape. "
            f"Give the parameter an explicit shape (e.g. (1,)) in the model."
        )
    if buffered_bytes > 0 and buffered_bytes + weights.nbytes > budget:
        flush()
    if owned and weights.is_contiguous() and (device is None or weights.device == device):
        return weights
    snapshot = torch.empty_like(weights, memory_format=torch.contiguous_format, device=device)
    snapshot.copy_(weights.detach(), non_blocking=True)
    return snapshot
