"""The populations that are reported, thread pools, and optional CUDA device resolution."""
from __future__ import annotations

import os
from pathlib import Path
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.linalg  # noqa: F401  (loaded before the thread settings of the libraries are looked up)
from threadpoolctl import ThreadpoolController


class _Pools:
    """Pools of threads that are open now; active holds each open pool's BLAS cap and min(active) is enforced."""
    lock = threading.Lock()
    active: list[int] = []
    det_depth: int = 0
    base_limit = None
    cur_limit = None
    applied: int | None = None


def _apply_blas_target_locked(target: int | None) -> None:
    if target is None:
        if _Pools.cur_limit is not None:
            _Pools.cur_limit.restore_original_limits()
            _Pools.cur_limit = None
        if _Pools.base_limit is not None:
            _Pools.base_limit.restore_original_limits()
            _Pools.base_limit = None
        _Pools.applied = None
        return
    if _Pools.base_limit is None:
        _Pools.base_limit = _libraries().limit(limits=target, user_api="blas")
        _Pools.cur_limit = None
        _Pools.applied = target
    elif target != _Pools.applied:
        _Pools.cur_limit = _libraries().limit(limits=target, user_api="blas")
        _Pools.applied = target


@contextmanager
def _deterministic_blas():
    """Keep main-thread BLAS single-threaded for 1..N-thread reproducibility while letting explicit worker_pool(..., blas_threads>1) override inside."""
    with _Pools.lock:
        _Pools.det_depth += 1
        if not _Pools.active:
            _apply_blas_target_locked(1)
    try:
        yield
    finally:
        with _Pools.lock:
            _Pools.det_depth = max(0, _Pools.det_depth - 1)
            if not _Pools.active:
                _apply_blas_target_locked(1 if _Pools.det_depth > 0 else None)


@contextmanager
def worker_pool(n: int, blas_threads: int = 1):
    """n threads, enforcing min(active blas_threads) across any nested pools to prevent BLAS oversubscription."""
    lim = max(1, int(blas_threads))
    with _Pools.lock:
        _Pools.active.append(lim)
        _apply_blas_target_locked(min(_Pools.active))
    try:
        with ThreadPoolExecutor(max_workers=n) as pool:
            yield pool
    finally:
        with _Pools.lock:
            _Pools.active.remove(lim)
            if _Pools.active:
                _apply_blas_target_locked(min(_Pools.active))
            elif _Pools.det_depth > 0:
                _apply_blas_target_locked(1)
            else:
                _apply_blas_target_locked(None)


def bounded_map(pool, max_in_flight: int, fn, items):
    """Yield fn(item) in input order while keeping at most max_in_flight futures live in RAM."""
    limit = max(int(max_in_flight), 1)
    it = iter(items)
    pending = deque()
    for _ in range(limit):
        try:
            pending.append(pool.submit(fn, next(it)))
        except StopIteration:
            break
    while pending:
        fut = pending.popleft()
        try:
            pending.append(pool.submit(fn, next(it)))
        except StopIteration:
            pass
        yield fut.result()


@lru_cache(maxsize=1)
def _libraries() -> ThreadpoolController:
    return ThreadpoolController()


def _available_memory_bytes() -> int:
    """Return conservative available host/cgroup memory budget in bytes (Linux cgroup v2/v1 + /proc/meminfo)."""
    limits: list[int] = []
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith("MemAvailable:"):
                    limits.append(int(ln.split()[1]) * 1024)
                    break
    except OSError:
        pass
    try:
        raw_max = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
        if raw_max.isdigit():
            cg_max = int(raw_max)
            cg_cur = int(Path("/sys/fs/cgroup/memory.current").read_text(encoding="utf-8").strip())
            limits.append(max(cg_max - cg_cur, 1))
    except (OSError, ValueError):
        pass
    try:
        raw_v1 = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes").read_text(encoding="utf-8").strip()
        if raw_v1.isdigit() and int(raw_v1) < (1 << 60):
            cg_cur = int(Path("/sys/fs/cgroup/memory/memory.usage_in_bytes").read_text(encoding="utf-8").strip())
            limits.append(max(int(raw_v1) - cg_cur, 1))
    except (OSError, ValueError):
        pass
    return min(limits) if limits else (8 * 1024**3)


def _cpu_worker_budget(n_threads: int | None = None) -> int:
    """Resolve CPU worker count without an artificial 16-core cap (honors n_threads, FULCRUM_NUM_THREADS, OMP_NUM_THREADS, affinity)."""
    if n_threads is not None:
        n_req = int(n_threads)
        if n_req < 1:
            raise ValueError(f"n_threads must be >= 1, got {n_threads!r}")
        return n_req
    try:
        avail = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        avail = os.cpu_count() or 1
    omp_lim = os.environ.get("OMP_THREAD_LIMIT")
    if omp_lim:
        try:
            lim_v = int(omp_lim)
            if lim_v >= 1:
                avail = min(avail, lim_v)
        except ValueError:
            pass
    raw = (
        os.environ.get("FULCRUM_NUM_THREADS")
        or os.environ.get("OMP_NUM_THREADS")
        or os.environ.get("OPENBLAS_NUM_THREADS")
    )
    if raw:
        try:
            n = min(int(raw), avail)
        except ValueError:
            n = avail
    else:
        n = avail
    return max(1, n)


def _resolve_torch_device(device: str):
    """Return a torch.device('cuda') when requested/available, else None for NumPy/CPU."""
    if device == "cpu":
        return None
    if device not in ("auto", "cuda"):
        raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}")
    try:
        import torch
    except ImportError:
        if device == "cuda":
            raise RuntimeError("device='cuda' requested, but PyTorch is not installed.")
        return None
    if torch.cuda.is_available():
        return torch.device("cuda")
    if device == "cuda":
        raise RuntimeError("device='cuda' requested, but no CUDA GPU is available.")
    return None


@dataclass
class QuantizedManifold:
    """Leaves of one tree and how the cells of the donors are shared out among them."""
    leaf_centroids: np.ndarray      # (M, K)
    leaf_iso_vars: np.ndarray       # (M,)
    leaf_masses: np.ndarray         # (M,) mean share of the donors' cells
    cell_leaf_hard: np.ndarray      # (N,) int32
    donor_codes: np.ndarray         # (N,) int32
    donor_names: np.ndarray         # (D,) str
    donor_counts: np.ndarray        # (D,) int64
    n_eff_donor: float
    cell_weights: np.ndarray        # (N,) float64
    C_leaf: np.ndarray              # (D, M) float64: cells by their memberships
    C2_leaf: np.ndarray             # (D, M) float64: sums of squared memberships
    kappa_leaf: np.ndarray          # (D, M) float64
    gram_leaves: np.ndarray         # (M, M) float64: weight of cells that belong to both leaves
    tree: object = None             # trees.Tree, of the places less origin
    origin: np.ndarray | None = None
    leaf_share: np.ndarray | None = None

    @classmethod
    def of(cls, tree, origin: np.ndarray, donor: np.ndarray, names: np.ndarray, n: np.ndarray, depth: float, weights: np.ndarray) -> QuantizedManifold:
        kappa = np.where(tree.counts > 1e-12, np.clip(tree.squares / np.maximum(tree.counts, 1e-12), 1e-4, 1.0), 1.0)
        return cls(
            tree.centre + origin, tree.spread, tree.mass, tree.leaf.astype(np.int32),
            donor.astype(np.int32), names, n, depth, weights,
            tree.counts, tree.squares, kappa, tree.overlap,
            tree, origin, tree.share,
        )


def project_leaf_values_streaming(
    Z: np.ndarray,
    qm: QuantizedManifold,
    leaf_values: np.ndarray,
    device: str = "auto",
    label: np.ndarray | None = None,
) -> np.ndarray:
    """Values of the leaves seen from every cell, by its memberships. label: annotated types of the cells, if they were given."""
    V = np.asarray(leaf_values, dtype=np.float64)
    if getattr(qm, "tree", None) is not None and getattr(qm, "origin", None) is not None:
        t_dev = _resolve_torch_device(device)
        _Z_arr = np.asarray(Z)
        _Z_rel = (_Z_arr - qm.origin.astype(np.float64)).astype(np.float32) if _Z_arr.dtype == np.float64 else (_Z_arr.astype(np.float32, copy=False) - qm.origin.astype(np.float32))
        _lbl = None if label is None else np.asarray(label)
        out = qm.tree.spread_out(_Z_rel, V.reshape(len(V), -1), torch_dev=t_dev, label=_lbl)
        return out[:, 0] if V.ndim == 1 else out
    M = len(qm.leaf_masses)
    if M == 1:
        out = np.repeat(V.reshape(1, -1), len(Z), axis=0)
        return out[:, 0] if V.ndim == 1 else out
    out = V.reshape(M, -1)[qm.cell_leaf_hard]
    return out[:, 0] if V.ndim == 1 else out
