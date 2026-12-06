"""Index and decode Snappy or uncompressed non-null Parquet UTF-8 pages without materializing an Arrow table."""

import mmap
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from struct import Struct

import pyarrow as pa
import pyarrow.parquet as pq

_OVERSIZED_PAGE_ROWS = 2048
_SUB_PAGE_ROWS = 512
_MIN_PARQUET_OFFSET = 4
_DATA_PAGE_V1 = 0
_DICTIONARY_PAGE = 2
_DATA_PAGE_V2 = 3
_PLAIN_ENCODING = 0
_PLAIN_DICT_ENCODING = 2
_RLE_ENCODING = 3
_RLE_DICT_ENCODING = 8
_SUPPORTED_COMPRESSIONS = frozenset({"SNAPPY", "UNCOMPRESSED"})
_SUPPORTED_DATA_ENCODINGS = frozenset({_PLAIN_ENCODING, _PLAIN_DICT_ENCODING, _RLE_DICT_ENCODING})
_SUPPORTED_DICT_ENCODINGS = frozenset({_PLAIN_ENCODING, _PLAIN_DICT_ENCODING})
_U32 = Struct("<I")


@dataclass(frozen=True)
class ParquetDictPage:
    """Byte range and header metadata of one row group's dictionary page."""

    payload_offset: int
    compressed_size: int
    uncompressed_size: int
    num_values: int
    encoding: int


@dataclass(frozen=True)
class ParquetDataPage:
    """Byte range and header metadata of one Parquet data page."""

    row_group: int
    page_type: int
    payload_offset: int
    compressed_size: int
    uncompressed_size: int
    num_values: int
    encoding: int
    def_levels_byte_length: int
    rep_levels_byte_length: int
    is_compressed: bool


@dataclass(frozen=True)
class ParquetPageSlice:
    """Row sub-range within a single :class:`ParquetDataPage` for fine-grained worker dispatch."""

    page_index: int
    row_start: int
    row_end: int


@dataclass(frozen=True)
class ParquetRowWindow:
    """Contiguous fixed-count Parquet row window mapped onto one or more :class:`ParquetPageSlice` spans."""

    slices: tuple[ParquetPageSlice, ...]
    expected_rows: int
    estimated_bytes: int


@dataclass
class ParquetWorkerCache:
    """Worker-local dictionary and last-decompressed-page cache across adjacent slices."""

    dict_pages: dict[int, list[str]]
    codec: pa.Codec | None = None
    last_page_index: int = -1
    last_raw_buffer: pa.Buffer | bytes | None = None


@dataclass
class ParquetTextPages:
    """Read-only memory mapping and indexed page directory for a non-null UTF-8 Parquet column."""

    mapping: mmap.mmap
    num_rows: int
    total_uncompressed_bytes: int
    max_def_level: int
    row_group_compressions: tuple[str, ...]
    dict_pages: tuple[ParquetDictPage | None, ...]
    pages: tuple[ParquetDataPage, ...]
    slices: tuple[ParquetPageSlice, ...]
    _closed: bool = False

    def __enter__(self) -> "ParquetTextPages":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release the read-only file mapping idempotently."""
        if not self._closed:
            self._closed = True
            self.mapping.close()

    def first_nonempty_sample(self, max_chars: int = 256) -> str | None:
        """Decode at most the earliest non-empty text row for tokenizer equivalence probing."""
        cache = ParquetWorkerCache(dict_pages={})
        for page_index, page in enumerate(self.pages):
            if page.num_values <= 0:
                continue
            probe_end = min(page.num_values, 64)
            texts = decode_parquet_page(self, ParquetPageSlice(page_index, 0, probe_end), cache)
            if texts:
                return texts[0][:max_chars]
            if page.num_values > probe_end:
                texts = decode_parquet_page(self, ParquetPageSlice(page_index, probe_end, page.num_values), cache)
                if texts:
                    return texts[0][:max_chars]
        return None


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    res = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _read_zigzag(buf: memoryview, pos: int) -> tuple[int, int]:
    n, pos = _read_varint(buf, pos)
    return (n >> 1) ^ -(n & 1), pos


def _skip_thrift(buf: memoryview, pos: int, ctype: int) -> int:
    if ctype in (1, 2):
        return pos
    if ctype == 3:
        return pos + 1
    if ctype in (4, 5, 6):
        _, pos = _read_varint(buf, pos)
        return pos
    if ctype == 7:
        return pos + 8
    if ctype == 8:
        ln, pos = _read_varint(buf, pos)
        return pos + ln
    if ctype in (9, 10):
        h = buf[pos]
        pos += 1
        sz, et = (h >> 4) & 0x0F, h & 0x0F
        if sz == 15:
            sz, pos = _read_varint(buf, pos)
        for _ in range(sz):
            pos = _skip_thrift(buf, pos, et)
        return pos
    if ctype == 11:
        sz, pos = _read_varint(buf, pos)
        if sz == 0:
            return pos
        kv = buf[pos]
        pos += 1
        kt, vt = (kv >> 4) & 0x0F, kv & 0x0F
        for _ in range(sz):
            pos = _skip_thrift(buf, pos, kt)
            pos = _skip_thrift(buf, pos, vt)
        return pos
    if ctype == 12:
        while True:
            b = buf[pos]
            pos += 1
            if b == 0:
                return pos
            if (b >> 4) == 0:
                _, pos = _read_zigzag(buf, pos)
            pos = _skip_thrift(buf, pos, b & 0x0F)
    raise ValueError(f"Unsupported Thrift compact type: {ctype}")


def _parse_sub_header(buf: memoryview, pos: int, ptype: int) -> tuple[int, int, int, int, int, int, bool, int]:
    fid = 0
    nvals = enc = def_enc = num_nulls = def_len = rep_len = 0
    is_comp = True
    while True:
        b = buf[pos]
        pos += 1
        if b == 0:
            return nvals, enc, def_enc, num_nulls, def_len, rep_len, is_comp, pos
        delta = (b >> 4) & 0x0F
        ctype = b & 0x0F
        if delta == 0:
            fid, pos = _read_zigzag(buf, pos)
        else:
            fid += delta
        if ptype == _DATA_PAGE_V1:
            if fid == 1 and ctype == 5:
                nvals, pos = _read_zigzag(buf, pos)
            elif fid == 2 and ctype == 5:
                enc, pos = _read_zigzag(buf, pos)
            elif fid == 3 and ctype == 5:
                def_enc, pos = _read_zigzag(buf, pos)
            else:
                pos = _skip_thrift(buf, pos, ctype)
        elif ptype == _DICTIONARY_PAGE:
            if fid == 1 and ctype == 5:
                nvals, pos = _read_zigzag(buf, pos)
            elif fid == 2 and ctype == 5:
                enc, pos = _read_zigzag(buf, pos)
            else:
                pos = _skip_thrift(buf, pos, ctype)
        else:
            if fid == 1 and ctype == 5:
                nvals, pos = _read_zigzag(buf, pos)
            elif fid == 2 and ctype == 5:
                num_nulls, pos = _read_zigzag(buf, pos)
            elif fid == 4 and ctype == 5:
                enc, pos = _read_zigzag(buf, pos)
            elif fid == 5 and ctype == 5:
                def_len, pos = _read_zigzag(buf, pos)
            elif fid == 6 and ctype == 5:
                rep_len, pos = _read_zigzag(buf, pos)
            elif fid == 7 and ctype in (1, 2):
                is_comp = ctype == 1
            else:
                pos = _skip_thrift(buf, pos, ctype)


def _parse_page_header(buf: memoryview, pos: int) -> tuple[int, int, int, int, int, int, int, int, int, bool, int]:
    fid = 0
    ptype = -1
    uncomp = comp = nvals = enc = def_enc = num_nulls = def_len = rep_len = 0
    is_comp = True
    seen_sub = False
    while True:
        b = buf[pos]
        pos += 1
        if b == 0:
            if not seen_sub:
                raise ValueError("Parquet PageHeader omitted its type-specific sub-header")
            return ptype, uncomp, comp, nvals, enc, def_enc, num_nulls, def_len, rep_len, is_comp, pos
        delta = (b >> 4) & 0x0F
        ctype = b & 0x0F
        if delta == 0:
            fid, pos = _read_zigzag(buf, pos)
        else:
            fid += delta
        if fid == 1 and ctype == 5:
            ptype, pos = _read_zigzag(buf, pos)
        elif fid == 2 and ctype == 5:
            uncomp, pos = _read_zigzag(buf, pos)
        elif fid == 3 and ctype == 5:
            comp, pos = _read_zigzag(buf, pos)
        elif fid == 5 and ctype == 12 and ptype == _DATA_PAGE_V1:
            nvals, enc, def_enc, num_nulls, def_len, rep_len, is_comp, pos = _parse_sub_header(buf, pos, _DATA_PAGE_V1)
            seen_sub = True
        elif fid == 7 and ctype == 12 and ptype == _DICTIONARY_PAGE:
            nvals, enc, def_enc, num_nulls, def_len, rep_len, is_comp, pos = _parse_sub_header(
                buf, pos, _DICTIONARY_PAGE
            )
            seen_sub = True
        elif fid == 8 and ctype == 12 and ptype == _DATA_PAGE_V2:
            nvals, enc, def_enc, num_nulls, def_len, rep_len, is_comp, pos = _parse_sub_header(buf, pos, _DATA_PAGE_V2)
            seen_sub = True
        else:
            pos = _skip_thrift(buf, pos, ctype)


def _find_leaf_column_index(pf: pq.ParquetFile, text_field: str) -> int | None:
    try:
        arrow_idx = pf.schema_arrow.get_field_index(text_field)
    except KeyError:
        return None
    if arrow_idx < 0:
        return None
    arrow_type = pf.schema_arrow.field(arrow_idx).type
    if not (pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type)):
        return None
    matches = [idx for idx in range(len(pf.schema)) if pf.schema.column(idx).path == text_field]
    if len(matches) != 1:
        return None
    col_idx = matches[0]
    col_schema = pf.schema.column(col_idx)
    if col_schema.max_repetition_level != 0 or col_schema.physical_type != "BYTE_ARRAY":
        return None
    return col_idx


def _build_page_slices(pages: list[ParquetDataPage]) -> tuple[ParquetPageSlice, ...]:
    slices: list[ParquetPageSlice] = []
    for page_idx, page in enumerate(pages):
        nvals = page.num_values
        if nvals <= 0:
            continue
        if nvals <= _OVERSIZED_PAGE_ROWS:
            slices.append(ParquetPageSlice(page_idx, 0, nvals))
        else:
            for start in range(0, nvals, _SUB_PAGE_ROWS):
                slices.append(ParquetPageSlice(page_idx, start, min(start + _SUB_PAGE_ROWS, nvals)))
    return tuple(slices)


def build_parquet_row_windows(pages: ParquetTextPages, window_rows: int) -> tuple[ParquetRowWindow, ...]:
    """Partition ``pages`` into contiguous ``window_rows``-row windows with estimated uncompressed byte weights."""
    if pages.num_rows <= 0 or window_rows <= 0:
        return ()
    page_starts = [0]
    non_empty_indices: list[int] = []
    for idx, page in enumerate(pages.pages):
        if page.num_values <= 0:
            continue
        non_empty_indices.append(idx)
        page_starts.append(page_starts[-1] + page.num_values)

    windows: list[ParquetRowWindow] = []
    for win_start in range(0, pages.num_rows, window_rows):
        win_end = min(pages.num_rows, win_start + window_rows)
        pos = bisect_right(page_starts, win_start) - 1
        cur = win_start
        spans: list[ParquetPageSlice] = []
        est_bytes = 0
        while cur < win_end:
            p_start = page_starts[pos]
            p_end = page_starts[pos + 1]
            stop = min(win_end, p_end)
            page_idx = non_empty_indices[pos]
            page = pages.pages[page_idx]
            local_start = cur - p_start
            local_end = stop - p_start
            spans.append(ParquetPageSlice(page_idx, local_start, local_end))
            est_bytes += (page.uncompressed_size * (local_end - local_start)) // max(1, page.num_values)
            cur = stop
            pos += 1
        windows.append(ParquetRowWindow(tuple(spans), win_end - win_start, est_bytes))
    return tuple(windows)


def scan_parquet_text_pages(parquet_path: str | Path, text_field: str) -> ParquetTextPages | None:
    """Index every dictionary and data page of a flat non-null UTF-8 column, or ``None`` on unsupported layout."""
    try:
        pf = pq.ParquetFile(parquet_path, memory_map=True)
    except (OSError, ValueError, pa.ArrowInvalid):
        return None
    meta = pf.metadata
    if meta.num_rows <= 0:
        return None
    col_idx = _find_leaf_column_index(pf, text_field)
    if col_idx is None:
        return None
    max_def_level = pf.schema.column(col_idx).max_definition_level

    total_uncomp = 0
    rg_compressions: list[str] = []
    for rg_idx in range(meta.num_row_groups):
        rg = meta.row_group(rg_idx)
        col = rg.column(col_idx)
        stats = col.statistics if col.is_stats_set else None
        if (
            col.compression not in _SUPPORTED_COMPRESSIONS
            or stats is None
            or not stats.has_null_count
            or stats.null_count != 0
            or col.num_values != rg.num_rows
        ):
            return None
        total_uncomp += max(0, col.total_uncompressed_size)
        rg_compressions.append(col.compression)

    try:
        with Path(parquet_path).open("rb") as file_obj:
            mm = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
    except (OSError, ValueError):
        return None

    try:
        file_len = len(mm)
        dict_pages: list[ParquetDictPage | None] = []
        data_pages: list[ParquetDataPage] = []
        total_rows_seen = 0
        with memoryview(mm) as mv:
            for rg_idx in range(meta.num_row_groups):
                rg = meta.row_group(rg_idx)
                if rg.num_rows == 0:
                    dict_pages.append(None)
                    continue
                col = rg.column(col_idx)
                dict_off = col.dictionary_page_offset
                start_off = (
                    dict_off
                    if (col.has_dictionary_page and dict_off is not None and dict_off >= _MIN_PARQUET_OFFSET)
                    else col.data_page_offset
                )
                end_off = start_off + col.total_compressed_size
                if start_off < _MIN_PARQUET_OFFSET or end_off > file_len:
                    mm.close()
                    return None

                pos = start_off
                dict_page: ParquetDictPage | None = None
                rg_rows = 0
                while pos < end_off:
                    (
                        ptype,
                        uncomp,
                        comp,
                        nvals,
                        enc,
                        def_enc,
                        num_nulls,
                        def_len,
                        rep_len,
                        is_comp,
                        payload_start,
                    ) = _parse_page_header(mv, pos)
                    next_pos = payload_start + comp
                    if comp < 0 or uncomp < 0 or nvals < 0 or next_pos > end_off:
                        mm.close()
                        return None
                    if ptype == _DICTIONARY_PAGE:
                        if dict_page is not None or enc not in _SUPPORTED_DICT_ENCODINGS:
                            mm.close()
                            return None
                        dict_page = ParquetDictPage(payload_start, comp, uncomp, nvals, enc)
                    elif ptype == _DATA_PAGE_V1:
                        if (
                            enc not in _SUPPORTED_DATA_ENCODINGS
                            or (max_def_level > 0 and nvals > 0 and def_enc != _RLE_ENCODING)
                            or (enc in (_PLAIN_DICT_ENCODING, _RLE_DICT_ENCODING) and dict_page is None)
                        ):
                            mm.close()
                            return None
                        data_pages.append(
                            ParquetDataPage(rg_idx, ptype, payload_start, comp, uncomp, nvals, enc, 0, 0, True)
                        )
                        rg_rows += nvals
                    elif ptype == _DATA_PAGE_V2:
                        if (
                            enc not in _SUPPORTED_DATA_ENCODINGS
                            or num_nulls != 0
                            or def_len < 0
                            or rep_len < 0
                            or def_len + rep_len > uncomp
                            or def_len + rep_len > comp
                            or (enc in (_PLAIN_DICT_ENCODING, _RLE_DICT_ENCODING) and dict_page is None)
                        ):
                            mm.close()
                            return None
                        data_pages.append(
                            ParquetDataPage(
                                rg_idx, ptype, payload_start, comp, uncomp, nvals, enc, def_len, rep_len, is_comp
                            )
                        )
                        rg_rows += nvals
                    else:
                        mm.close()
                        return None
                    pos = next_pos

                if pos != end_off or rg_rows != rg.num_rows:
                    mm.close()
                    return None
                dict_pages.append(dict_page)
                total_rows_seen += rg_rows

        if total_rows_seen != meta.num_rows:
            mm.close()
            return None
        return ParquetTextPages(
            mapping=mm,
            num_rows=total_rows_seen,
            total_uncompressed_bytes=total_uncomp,
            max_def_level=max_def_level,
            row_group_compressions=tuple(rg_compressions),
            dict_pages=tuple(dict_pages),
            pages=tuple(data_pages),
            slices=_build_page_slices(data_pages),
        )
    except Exception:
        mm.close()
        return None


def _unpack_plain_bytes(
    raw_bytes: bytes, pos: int, row_start: int, row_end: int, *, keep_empty: bool = False
) -> list[str]:
    unpack_u32 = _U32.unpack_from
    for _ in range(row_start):
        (slen,) = unpack_u32(raw_bytes, pos)
        pos += 4 + slen
    texts: list[str] = []
    append = texts.append
    for _ in range(row_end - row_start):
        (slen,) = unpack_u32(raw_bytes, pos)
        pos += 4
        if slen:
            append(raw_bytes[pos : pos + slen].decode("utf-8"))
            pos += slen
        elif keep_empty:
            append("")
    return texts


def _unpack_plain_strings(
    buf: memoryview, pos: int, row_start: int, row_end: int, *, keep_empty: bool = False
) -> list[str]:
    unpack_u32 = _U32.unpack_from
    for _ in range(row_start):
        (slen,) = unpack_u32(buf, pos)
        pos += 4 + slen
    texts: list[str] = []
    append = texts.append
    for _ in range(row_end - row_start):
        (slen,) = unpack_u32(buf, pos)
        pos += 4
        if slen:
            append(str(buf[pos : pos + slen], "utf-8"))
            pos += slen
        elif keep_empty:
            append("")
    return texts


def _decode_rle_dict_indices(buf: memoryview, pos: int, limit: int) -> list[int]:
    bit_width = buf[pos]
    pos += 1
    if bit_width == 0:
        return [0] * limit
    mask = (1 << bit_width) - 1
    byte_width = (bit_width + 7) >> 3
    indices: list[int] = []
    append = indices.append
    extend = indices.extend
    while len(indices) < limit:
        hdr = shift = 0
        while True:
            b = buf[pos]
            pos += 1
            hdr |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        if hdr & 1:
            groups = hdr >> 1
            total_bytes = groups * bit_width
            acc = int.from_bytes(buf[pos : pos + total_bytes], "little")
            pos += total_bytes
            rem = min(groups << 3, limit - len(indices))
            for _ in range(rem):
                append(acc & mask)
                acc >>= bit_width
        else:
            run_len = min(hdr >> 1, limit - len(indices))
            val = int.from_bytes(buf[pos : pos + byte_width], "little")
            pos += byte_width
            extend([val] * run_len)
    return indices


def _decode_dict_strings(
    mv: memoryview, dict_page: ParquetDictPage, compression: str, codec: pa.Codec | None
) -> list[str]:
    sliced = mv[dict_page.payload_offset : dict_page.payload_offset + dict_page.compressed_size]
    if compression == "SNAPPY":
        if codec is None:
            codec = pa.Codec("snappy")
        raw = codec.decompress(sliced, decompressed_size=dict_page.uncompressed_size)
        with memoryview(raw) as dmv:
            return _unpack_plain_strings(dmv, 0, 0, dict_page.num_values, keep_empty=True)
    return _unpack_plain_strings(sliced, 0, 0, dict_page.num_values, keep_empty=True)


def decode_parquet_page(
    pages: ParquetTextPages,
    page_slice: ParquetPageSlice,
    cache: ParquetWorkerCache,
) -> list[str]:
    """Decompress and decode non-empty UTF-8 strings for ``page_slice`` without touching PyArrow's IO pool."""
    page_idx = page_slice.page_index
    page = pages.pages[page_idx]
    row_start, row_end = page_slice.row_start, page_slice.row_end
    if page.num_values <= 0 or row_start >= row_end:
        return []
    rg_idx = page.row_group
    compression = pages.row_group_compressions[rg_idx]
    if compression == "SNAPPY" and cache.codec is None:
        cache.codec = pa.Codec("snappy")

    with memoryview(pages.mapping) as mv:
        if page.encoding in (_PLAIN_DICT_ENCODING, _RLE_DICT_ENCODING) and rg_idx not in cache.dict_pages:
            dict_page = pages.dict_pages[rg_idx]
            if dict_page is None:
                raise ValueError(f"Row group {rg_idx} references a dictionary page that was not indexed")
            cache.dict_pages[rg_idx] = _decode_dict_strings(mv, dict_page, compression, cache.codec)

        poff, pcomp, puncomp = page.payload_offset, page.compressed_size, page.uncompressed_size
        if page.page_type == _DATA_PAGE_V1:
            if cache.last_page_index == page_idx and cache.last_raw_buffer is not None:
                raw = cache.last_raw_buffer
            elif compression == "SNAPPY":
                assert cache.codec is not None
                decompressed = cache.codec.decompress(mv[poff : poff + pcomp], decompressed_size=puncomp)
                raw = decompressed.to_pybytes() if page.encoding == _PLAIN_ENCODING else decompressed
                if row_start > 0 or row_end < page.num_values:
                    cache.last_page_index = page_idx
                    cache.last_raw_buffer = raw
            else:
                raw = bytes(mv[poff : poff + pcomp]) if page.encoding == _PLAIN_ENCODING else mv[poff : poff + pcomp]
            if isinstance(raw, bytes):
                dpos = (4 + _U32.unpack_from(raw, 0)[0]) if pages.max_def_level > 0 else 0
                return _unpack_plain_bytes(raw, dpos, row_start, row_end)
            with memoryview(raw) as pmv:
                dpos = (4 + _U32.unpack_from(pmv, 0)[0]) if pages.max_def_level > 0 else 0
                if page.encoding == _PLAIN_ENCODING:
                    return _unpack_plain_strings(pmv, dpos, row_start, row_end)
                dict_strings = cache.dict_pages[rg_idx]
                indices = _decode_rle_dict_indices(pmv, dpos, row_end)
                return [dict_strings[idx] for idx in indices[row_start:row_end] if dict_strings[idx]]

        skip = page.rep_levels_byte_length + page.def_levels_byte_length
        if cache.last_page_index == page_idx and cache.last_raw_buffer is not None:
            raw = cache.last_raw_buffer
        elif page.is_compressed and compression == "SNAPPY":
            assert cache.codec is not None
            decompressed = cache.codec.decompress(mv[poff + skip : poff + pcomp], decompressed_size=puncomp - skip)
            raw = decompressed.to_pybytes() if page.encoding == _PLAIN_ENCODING else decompressed
            if row_start > 0 or row_end < page.num_values:
                cache.last_page_index = page_idx
                cache.last_raw_buffer = raw
        else:
            sliced = mv[poff + skip : poff + pcomp]
            raw = bytes(sliced) if page.encoding == _PLAIN_ENCODING else sliced
        if isinstance(raw, bytes):
            return _unpack_plain_bytes(raw, 0, row_start, row_end)
        with memoryview(raw) as pmv:
            if page.encoding == _PLAIN_ENCODING:
                return _unpack_plain_strings(pmv, 0, row_start, row_end)
            dict_strings = cache.dict_pages[rg_idx]
            indices = _decode_rle_dict_indices(pmv, 0, row_end)
            return [dict_strings[idx] for idx in indices[row_start:row_end] if dict_strings[idx]]


def decode_parquet_slices(
    pages: ParquetTextPages,
    slices: tuple[ParquetPageSlice, ...],
    cache: ParquetWorkerCache,
) -> list[str]:
    """Decode all non-empty UTF-8 strings across ``slices`` in order."""
    if len(slices) == 1:
        return decode_parquet_page(pages, slices[0], cache)
    texts: list[str] = []
    for page_slice in slices:
        texts.extend(decode_parquet_page(pages, page_slice, cache))
    return texts
