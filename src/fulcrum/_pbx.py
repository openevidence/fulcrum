"""Zero-dependency reader for PBX v1 (.pbx) single-cell files and HTTP(S) Range URLs.

Delegates to ``panbiota_atlas.PbxFile`` when installed; otherwise reads PBX v1
directly using only Python's standard library (``zlib``, ``struct``, ``json``,
``base64``, ``urllib.request``) plus ``numpy`` and ``scipy.sparse`` (with optional
``zstandard`` / ``compression.zstd`` for cell chunks and automatic deflate-raw
gene-shard fallback when Zstandard is unavailable).
"""
from __future__ import annotations

import base64
from collections.abc import Sequence
import json
import math
import os
import struct
import urllib.request
import warnings
import zlib
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from scipy import sparse

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")
HELD_BACK_BLOCKS = frozenset({
    "cell/pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate",
})
_HELD_BACK_OBS_COLS = frozenset({
    "pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate",
})


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, or fails CRC-32 verification."""


def is_pbx_source(obj: Any) -> bool:
    """Return True when ``obj`` is a ``.pbx`` path, URL, ``PbxReader``, or non-empty sequence of them."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not low.startswith(("http://", "https://")) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
        return False
    if isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
        return len(obj) > 0 and all(is_pbx_source(item) for item in obj)
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if codec == CODEC_NONE:
        out = bytes(data)
    elif codec == CODEC_DEFLATE:
        if raw_size < 0 or raw_size > 16 * 1024**3 or raw_size > 1032 * max(len(data), 1) + 65536:
            raise PbxError(f"Invalid or hostile deflate raw_size {raw_size} for {len(data)} compressed bytes")
        try:
            out = zlib.decompress(data, -15, raw_size or 1)
        except zlib.error as exc:
            raise PbxError(f"Corrupt deflate stream: {exc}") from exc
    elif codec == CODEC_ZSTD:
        out = None
        try:
            from compression import zstd as _py_zstd
            out = _py_zstd.decompress(data)
        except Exception:
            pass
        if out is None:
            try:
                import zstandard
            except ImportError as exc:
                raise PbxError(
                    "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                    "(or Python 3.14 `compression.zstd`); install `zstandard` or use `read_counts_csr()` "
                    "which falls back automatically to deflate-raw gene shards."
                ) from exc
            out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    try:
        at, size = int(spec["at"]), int(spec["bytes"])
        shape = tuple(int(d) for d in spec["shape"])
    except Exception as exc:
        raise PbxError(f"Malformed PBX array spec: {exc}") from exc
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"PBX array slice [{at}, {at + size}) out of bounds [0, {len(raw)})")
    if any(d < 0 for d in shape):
        raise PbxError(f"Negative dimension in PBX array shape {shape}")
    n_elem = math.prod(shape) if shape else 1
    if spec["dtype"] == "utf8":
        if len(shape) != 1:
            raise PbxError(f"Invalid utf8 array shape {shape}")
        n = shape[0]
        try:
            out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        except UnicodeDecodeError as exc:
            raise PbxError(f"Invalid UTF-8 in PBX array: {exc}") from exc
        if len(out) != n:
            raise PbxError(f"{spec.get('name', 'utf8')}: decoded {len(out)} strings, expected {n}")
        return out
    dtype_key = spec.get("dtype")
    if dtype_key not in DTYPES:
        raise PbxError(f"Unsupported PBX dtype: {dtype_key!r}")
    dt = np.dtype(DTYPES[dtype_key])
    expected_bytes = n_elem * dt.itemsize
    if size != expected_bytes:
        raise PbxError(f"PBX array byte size {size} != expected {expected_bytes} for shape {shape} and dtype {dtype_key}")
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(shape).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray, *, max_index: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0 or width not in (2, 4):
        raise PbxError(f"Invalid shard geometry: rows={rows}, nnz={nnz}, width={width}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    if q + nnz > b.size:
        raise PbxError(f"Truncated shard payload: need >= {q + nnz} bytes, got {b.size}")
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    if int(sizes.sum(dtype=np.uint64)) != nnz:
        raise PbxError(f"Shard row-size sum {int(sizes.sum(dtype=np.uint64))} != nnz {nnz}")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    index = np.cumsum(gaps, dtype=dt)
    if max_index is not None and index.size and int(index.max()) >= max_index:
        raise PbxError(f"Shard index out of bounds [0, {max_index}): max={int(index.max())}")
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    n_esc = int(np.count_nonzero(codes == ESCAPE))
    esc_bytes = b.size - (q + nnz)
    if esc_bytes != 4 * n_esc:
        raise PbxError(f"Shard escape payload mismatch: {esc_bytes} bytes for {n_esc} escapes")
    if n_esc:
        values[codes == ESCAPE] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, index.astype(np.int32, copy=False), values


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")

    def read(self, offset: int, length: int) -> bytes:
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def close(self) -> None:
        pass


class PbxReader:
    """Lightweight zero-dependency reader for PBX v1 (.pbx) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        self._source = _HttpRangeSource(s) if s.lower().startswith(("http://", "https://")) else _FileSource(s)
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, self.flags, self.n_cells, self.n_genes = int(h[1]), int(h[3]), int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            if self.data_offset < HEADER_LENGTH or self.file_length < self.data_offset:
                raise PbxError(f"Invalid PBX offsets: data_offset={self.data_offset}, file_length={self.file_length}")
            if dir_offset < HEADER_LENGTH or dir_offset + dir_length > self.file_length:
                raise PbxError("PBX directory extends past file_length")
            if isinstance(self._source, _FileSource):
                actual_size = os.path.getsize(self._source.path)
                if actual_size < self.file_length:
                    raise PbxError(f"Truncated PBX file: size {actual_size} < header file_length {self.file_length}")
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            try:
                self.directory: dict[str, Any] = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise PbxError(f"Malformed PBX JSON directory: {exc}") from exc
            if self.n_cells < 0 or self.n_genes < 0:
                raise PbxError(f"Negative PBX dimensions: n_cells={self.n_cells}, n_genes={self.n_genes}")
            self.meta: dict[str, Any] = dict(self.directory.get("meta", {}))
            self.meta.pop("flow", None)
            if isinstance(self.meta.get("tools"), dict):
                self.meta["tools"] = {
                    k: v for k, v in self.meta["tools"].items()
                    if k != "rheon" and not str(k).startswith(_HELD_BACK_PREFIXES)
                }
            def _is_held_back(blk: dict[str, Any]) -> bool:
                nm = str(blk.get("name", ""))
                base = nm.removeprefix("cell/")
                src = str(blk.get("source", ""))
                return (
                    nm in HELD_BACK_BLOCKS
                    or base in _HELD_BACK_OBS_COLS
                    or f"cell/{base}" in HELD_BACK_BLOCKS
                    or nm.startswith(_HELD_BACK_PREFIXES)
                    or base.startswith(_HELD_BACK_PREFIXES)
                    or src.startswith(_HELD_BACK_PREFIXES)
                )
            self.blocks: dict[str, dict[str, Any]] = {
                b["name"]: b
                for b in self.directory.get("blocks", [])
                if isinstance(b, dict) and "name" in b and not _is_held_back(b)
            }
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c:
                d = np.frombuffer(base64.b64decode(c["dictionary"]), "<f4")
                self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or offset + size > self.file_length:
            raise PbxError(f"PBX read [{offset}, {offset + size}) out of bounds [0, {self.file_length})")
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        packed = self._fetch(self.data_offset + int(b["offset"]), int(b["size"]))
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(b["crc"]):
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, int(b["codec"]), int(b["raw"]))
        return {a["name"]: _decode_array(raw, a) for a in b["arrays"]}

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            return list(next(iter(self._read_block("gene/name").values())))
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            return list(next(iter(self._read_block("gene/id").values())))
        return self.gene_names()

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            return list(next(iter(self._read_block("cell/barcode").values())))
        return [str(i) for i in range(self.n_cells)]

    def latent(self) -> np.ndarray | None:
        return next(iter(self._read_block("latent").values())) if "latent" in self.blocks else None

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        starts = t["start"]
        width = int(t["index_width"])
        codec = int(t["codec"])
        if len(starts) < 1 or int(starts[0]) != 0 or int(starts[-1]) != self.n_cells:
            raise PbxError(f"Invalid PBX cell chunk starts: expected 0..{self.n_cells}")
        for i in range(len(starts) - 1):
            a, b = int(starts[i]), int(starts[i + 1])
            if a < 0 or b < a or b > self.n_cells:
                raise PbxError(f"Invalid PBX cell chunk range [{a}, {b}) for n_cells={self.n_cells}")
            nnz_i = int(t["values"][i])
            if nnz_i < 0:
                raise PbxError(f"Negative nnz {nnz_i} in cell chunk {i}")
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, nnz_i, width, self._lut, max_index=self.n_genes)
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx.astype(np.int32, copy=False), vals

    def read_counts_csr(self, *, force_gene_fallback: bool = False) -> sparse.csr_matrix:
        """Return full ``(n_cells, n_genes)`` float32 ``scipy.sparse.csr_matrix``."""
        c = self.directory.get("counts")
        if not c:
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        t_cells = c.get("cells")
        can_use_cells = (
            not force_gene_fallback
            and t_cells is not None
            and (int(t_cells["codec"]) != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            c_width = int(t_cells["index_width"])
            if c_width not in (2, 4):
                raise PbxError(f"Invalid PBX cell index_width: {c_width}")
            c_vals = [int(v) for v in t_cells["values"]]
            c_raws = [int(v) for v in t_cells["raw"]]
            if len(c_vals) != len(c_raws) or any(v < 0 or r < 0 or v * (c_width + 1) > r for v, r in zip(c_vals, c_raws)):
                raise PbxError("Hostile or inconsistent PBX cell chunk nnz vs uncompressed byte size")
            total_nnz = sum(c_vals)
            if total_nnz > self.n_cells * self.n_genes or total_nnz * 8 > 32 * 1024**3:
                raise PbxError(f"Invalid or excessive PBX total_nnz {total_nnz} for shape ({self.n_cells}, {self.n_genes})")
            indptr = np.empty(self.n_cells + 1, dtype=np.int64)
            indptr[0] = 0
            indices = np.empty(total_nnz, dtype=np.int32)
            data = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = sub_val.size
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                indices[pos : pos + nnz] = sub_idx
                data[pos : pos + nnz] = sub_val
                pos += nnz
            return sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))

        # Pure-stdlib deflate-raw gene-shard fallback (zero external dependencies)
        t_genes = c["genes"]
        starts = t_genes["start"]
        width = int(t_genes["index_width"])
        codec = int(t_genes["codec"])
        if width not in (2, 4):
            raise PbxError(f"Invalid PBX gene index_width: {width}")
        g_vals = [int(v) for v in t_genes["values"]]
        g_raws = [int(v) for v in t_genes["raw"]]
        if len(g_vals) != len(g_raws) or any(v < 0 or r < 0 or v * (width + 1) > r for v, r in zip(g_vals, g_raws)):
            raise PbxError("Hostile or inconsistent PBX gene shard nnz vs uncompressed byte size")
        total_nnz = sum(g_vals)
        if total_nnz > self.n_cells * self.n_genes or total_nnz * 8 > 32 * 1024**3:
            raise PbxError(f"Invalid or excessive PBX total_nnz {total_nnz} for shape ({self.n_cells}, {self.n_genes})")
        g_indptr = np.empty(self.n_genes + 1, dtype=np.int64)
        g_indptr[0] = 0
        g_indices = np.empty(total_nnz, dtype=np.int32)
        g_data = np.empty(total_nnz, dtype=np.float32)
        pos = 0
        if len(starts) < 1 or int(starts[0]) != 0 or int(starts[-1]) != self.n_genes:
            raise PbxError(f"Invalid PBX gene shard starts: expected 0..{self.n_genes}")
        for i in range(len(starts) - 1):
            a, b = int(starts[i]), int(starts[i + 1])
            if a < 0 or b < a or b > self.n_genes:
                raise PbxError(f"Invalid PBX gene shard range [{a}, {b}) for n_genes={self.n_genes}")
            nnz_i = int(t_genes["values"][i])
            if nnz_i < 0:
                raise PbxError(f"Negative nnz {nnz_i} in gene shard {i}")
            packed = self._fetch(self.data_offset + int(t_genes["offset"][i]), int(t_genes["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t_genes["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, int(t_genes["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, nnz_i, width, self._lut, max_index=self.n_cells)
            nnz = vals.size
            np.cumsum(sizes, dtype=np.int64, out=g_indptr[a + 1 : b + 1])
            g_indptr[a + 1 : b + 1] += pos
            g_indices[pos : pos + nnz] = idx.astype(np.int32, copy=False)
            g_data[pos : pos + nnz] = vals
            pos += nnz
        return sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()

    def to_anndata(self, *, load_counts: bool = True, force_gene_fallback: bool = False):
        """Materialize as an ``anndata.AnnData``."""
        import anndata as ad
        import pandas as pd

        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                obs[col] = pd.Categorical.from_codes(arr, b["categories"])
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        X = self.read_counts_csr(force_gene_fallback=force_gene_fallback) if load_counts else None
        gnames = self.gene_names()
        if len(set(gnames)) != len(gnames):
            seen_g: set[str] = set()
            dups = sorted({g for g in gnames if g in seen_g or seen_g.add(g)})[:5]
            raise PbxError(f"Duplicate gene/name entries in .pbx file: {dups}")
        gids = self.gene_ids()
        a = ad.AnnData(
            X=X,
            obs=pd.DataFrame(obs, index=pd.Index(self.barcodes(), name="barcode")),
            var=pd.DataFrame({"gene_name": gnames, "gene_id": gids}, index=pd.Index(gnames, name="gene_name")),
            obsm=obsm,
        )
        if "gene/svg" in self.blocks:
            svg = self._read_block("gene/svg")
            a.var["svg_qval"] = svg["qval"]
            svg_cats = self.blocks["gene/svg"].get("categories")
            a.var["svg_category"] = (
                pd.Categorical.from_codes(svg["category"], svg_cats)
                if svg_cats is not None
                else pd.Categorical(svg["category"])
            )
        a.uns["pbx"] = {k: v for k, v in self.meta.items() if isinstance(v, (str, int, float))}
        return a


def _scrub_held_back(adata):
    """Enforce PBX_METHOD_CONTRACT: never expose the 7 held-back legacy blocks or internal prefixes."""
    drop_obs = [c for c in adata.obs.columns if c in _HELD_BACK_OBS_COLS or str(c).startswith(_HELD_BACK_PREFIXES)]
    if drop_obs:
        adata.obs = adata.obs.drop(columns=drop_obs)
    for k in list(adata.obsm.keys()):
        if k in _HELD_BACK_OBS_COLS or k.removeprefix("X_") in _HELD_BACK_OBS_COLS or str(k).startswith(_HELD_BACK_PREFIXES):
            del adata.obsm[k]
    if isinstance(adata.uns.get("pbx"), dict):
        adata.uns["pbx"].pop("flow", None)
        if isinstance(adata.uns["pbx"].get("tools"), dict):
            adata.uns["pbx"]["tools"] = {
                k: v for k, v in adata.uns["pbx"]["tools"].items()
                if k != "rheon" and not str(k).startswith(_HELD_BACK_PREFIXES)
            }
    return adata


def _read_single_pbx(source: Any, *, load_counts: bool = True, force_gene_fallback: bool = False):
    if isinstance(source, PbxReader):
        return _scrub_held_back(source.to_anndata(load_counts=load_counts, force_gene_fallback=force_gene_fallback))
    if not force_gene_fallback:
        for mod_name, fn_name in (("panbiota_pbx", "open_pbx"), ("panbiota_atlas", "PbxFile")):
            try:
                mod = __import__(mod_name)
                opener = getattr(mod, fn_name, None)
                if opener is not None:
                    with opener(os.fspath(source)) as pf:
                        a = pf.to_anndata() if mod_name == "panbiota_pbx" else pf.to_anndata(load_counts=load_counts)
                        if "gene_name" in a.var.columns:
                            g_ext = list(a.var["gene_name"].astype(str))
                            if len(set(g_ext)) != len(g_ext):
                                raise PbxError("Duplicate gene/name entries in .pbx file")
                            a.var["gene_id"] = a.var_names.astype(str)
                            a.var_names = a.var["gene_name"].astype(str)
                        return _scrub_held_back(a)
            except ImportError:
                pass
    with PbxReader(source) as r:
        return _scrub_held_back(r.to_anndata(load_counts=load_counts, force_gene_fallback=force_gene_fallback))


def _source_label(source: Any, idx: int, adata) -> str:
    acc = adata.uns.get("pbx", {}).get("accession") if isinstance(adata.uns.get("pbx"), dict) else None
    if acc:
        return str(acc)
    if isinstance(source, PbxReader):
        return Path(source.path).stem or f"pbx_{idx}"
    s = os.fspath(source).split("?", 1)[0]
    return Path(s).stem or f"pbx_{idx}"


def _align_csr_columns(X: sparse.csr_matrix, src_names: list[str], target_names: list[str]) -> sparse.csr_matrix:
    """Remap CSR columns from ``src_names`` onto ``target_names`` (zero-filling absent targets)."""
    if src_names == target_names:
        return X.tocsr()
    pos = {name: i for i, name in enumerate(target_names)}
    keep_src = [j for j, nm in enumerate(src_names) if nm in pos]
    if not keep_src:
        return sparse.csr_matrix((X.shape[0], len(target_names)), dtype=X.dtype)
    # Build sparse column-permutation matrix P of shape (len(src_names), len(target_names))
    dst_idx = np.array([pos[src_names[j]] for j in keep_src], dtype=np.int32)
    src_idx = np.array(keep_src, dtype=np.int32)
    P = sparse.csr_matrix((np.ones(len(keep_src), dtype=X.dtype), (src_idx, dst_idx)), shape=(len(src_names), len(target_names)))
    return (X @ P).tocsr()


def compute_sparse_pca(X: sparse.spmatrix, n_comps: int = 30) -> np.ndarray:
    """Deterministic zero-extra-dep log1p(1e4-normalized) PCA via ``scipy.sparse.linalg.svds``."""
    from scipy.sparse.linalg import LinearOperator, svds

    X_csr = X.tocsr().astype(np.float64, copy=False)
    n_cells, n_genes = X_csr.shape
    k = min(int(n_comps), n_cells - 1, n_genes - 1)
    if k < 1:
        return np.zeros((n_cells, 0), dtype=np.float32)

    row_sums = np.asarray(X_csr.sum(axis=1)).ravel()
    inv_row = np.where(row_sums > 0.0, 1e4 / np.maximum(row_sums, 1e-12), 0.0)
    X_norm = X_csr.multiply(inv_row[:, None]).tocsr()
    X_norm.data = np.log1p(np.maximum(X_norm.data, 0.0))

    mean = np.asarray(X_norm.mean(axis=0)).ravel()
    X_norm_T = X_norm.T.tocsr()

    def matvec(v):
        return X_norm.dot(v) - float(np.dot(mean, v))

    def rmatvec(u):
        return X_norm_T.dot(u) - mean * float(np.sum(u))

    op = LinearOperator((n_cells, n_genes), matvec=matvec, rmatvec=rmatvec, dtype=np.float64)
    v0 = np.ones(min(n_cells, n_genes), dtype=np.float64)
    u, s, _ = svds(op, k=k, v0=v0)
    order = np.argsort(s)[::-1]
    u, s = u[:, order], s[order]
    # Deterministic sign convention: largest-magnitude entry per component is positive
    for j in range(k):
        idx_max = int(np.argmax(np.abs(u[:, j])))
        if u[idx_max, j] < 0.0:
            u[:, j] = -u[:, j]
    return (u * s[None, :]).astype(np.float32)


def read_pbx(
    source: str | os.PathLike[str] | PbxReader | Sequence[str | os.PathLike[str] | PbxReader],
    *,
    as_anndata: bool = True,
    load_counts: bool = True,
    join: str = "inner",
    force_gene_fallback: bool = False,
    allow_separate_latents: bool = False,
):
    """Load one or more ``.pbx`` files/URLs as an ``AnnData`` (default) or plain dict.

    When given a sequence of ``.pbx`` paths/URLs, aligns genes by ``gene/name``
    (``join='inner'`` intersection with automatic union fallback if disjoint, or
    ``join='outer'``), concatenates ``counts`` CSR, ``latent``/``X_xy``/``spatial``,
    and all ``cell/*`` covariates into ``obs``, and adds ``pbx_source`` if absent.
    """
    import anndata as ad
    import pandas as pd

    if isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray, os.PathLike)):
        sources = list(source)
        if not sources:
            raise ValueError("read_pbx() received an empty sequence of .pbx sources")
        if len(sources) == 1:
            a = _read_single_pbx(sources[0], load_counts=load_counts, force_gene_fallback=force_gene_fallback)
        else:
            parts = [_read_single_pbx(s, load_counts=load_counts, force_gene_fallback=force_gene_fallback) for s in sources]
            name_lists = [list(p.var_names.astype(str)) for p in parts]
            if join == "inner":
                common = set(name_lists[0])
                for nl in name_lists[1:]:
                    common &= set(nl)
                target_genes = [g for g in name_lists[0] if g in common]
                if not target_genes:
                    seen: dict[str, None] = {}
                    for nl in name_lists:
                        for g in nl:
                            seen.setdefault(g, None)
                    target_genes = list(seen.keys())
            elif join == "outer":
                seen = {}
                for nl in name_lists:
                    for g in nl:
                        seen.setdefault(g, None)
                target_genes = list(seen.keys())
            else:
                raise ValueError(f"join must be 'inner' or 'outer', got {join!r}")

            X_cat = (
                sparse.vstack([_align_csr_columns(p.X, nl, target_genes) for p, nl in zip(parts, name_lists)], format="csr")
                if load_counts and all(p.X is not None for p in parts)
                else None
            )
            obs_frames = []
            for idx, (src_item, p) in enumerate(zip(sources, parts)):
                df = p.obs.copy()
                if "pbx_source" not in df.columns:
                    df["pbx_source"] = _source_label(src_item, idx, p)
                obs_frames.append(df)
            obs_cat = pd.concat(obs_frames, axis=0, ignore_index=False, sort=False)
            if not obs_cat.index.is_unique:
                obs_cat.index = pd.Index([f"{i}_{bc}" for i, bc in enumerate(obs_cat.index.astype(str))], name="barcode")

            obsm_cat: dict[str, np.ndarray] = {}
            shared_obsm = set(parts[0].obsm.keys())
            for p in parts[1:]:
                shared_obsm &= set(p.obsm.keys())
            _latent_keys = {"X_latent", "X_pca"}
            if not allow_separate_latents and any(k in p.obsm for p in parts for k in _latent_keys):
                warnings.warn(
                    "Multiple .pbx files carry per-file latent/PCA coordinates from separate studies; "
                    "omitting X_latent/X_pca by default so downstream fulcrum.fit() computes a joint PCA "
                    "on the concatenated counts. Pass allow_separate_latents=True only if the files already "
                    "share a pre-aligned reference embedding.",
                    UserWarning,
                    stacklevel=2,
                )
                shared_obsm -= _latent_keys
            for key in sorted(shared_obsm):
                dims = {p.obsm[key].shape[1:] for p in parts}
                if len(dims) == 1:
                    obsm_cat[key] = np.vstack([np.asarray(p.obsm[key]) for p in parts])

            var_df = pd.DataFrame({"gene_name": target_genes}, index=pd.Index(target_genes, name="gene_name"))
            a = ad.AnnData(X=X_cat, obs=obs_cat, var=var_df, obsm=obsm_cat)
            a.uns["pbx_sources"] = [_source_label(s, i, p) for i, (s, p) in enumerate(zip(sources, parts))]
    else:
        a = _read_single_pbx(source, load_counts=load_counts, force_gene_fallback=force_gene_fallback)

    if as_anndata:
        return a
    return {
        "X": a.X,
        "barcodes": list(a.obs_names.astype(str)),
        "obs": {c: a.obs[c].to_numpy() for c in a.obs.columns},
        "var": {c: a.var[c].to_numpy() for c in a.var.columns},
        "obsm": dict(a.obsm),
        "uns": dict(a.uns),
        "shape": a.shape,
    }
