"""Donors brought to each other: cells of a donor move with the population they are in, by what separates it from the matching populations of the other donors, beyond chance.

In every pass every two donors are matched by unbalanced optimal transport directly between the centres of the tree's leaves (entropic; what has no counterpart stays unmatched), and the average displacement of a population over all peers is taken back as far as it is larger than its error."""
from __future__ import annotations

import math
import threading

import numpy as np
import scipy.sparse as sp

from . import _stream
from .quantize import bounded_map, worker_pool
from .trees import Tree

PAIRS = 2 ** 20                  # numbers in one array of a batch of pairs: run time and memory only
TURNS, CLOSE = 200, 1e-6         # of the matching: accuracy only
_DONOR_TILE = 64                 # 64 x 64 donor tile for L3-resident BLAS Gram & L1-resident Sinkhorn


def lower_quarter(d: np.ndarray) -> np.ndarray:
    """25th percentile of the finite numbers in every row, straight lines between them (nan if there are none)."""
    s = np.sort(d, axis=1)
    n = np.isfinite(d).sum(axis=1)
    at = 0.25 * np.maximum(n - 1, 0)
    low = at.astype(np.int64)
    a, b = (np.take_along_axis(s, np.minimum(i, d.shape[1] - 1)[:, None], axis=1)[:, 0] for i in (low, low + (at > low)))
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, a + (at - low) * (b - a), np.nan)


def match(D2: np.ndarray, valid: np.ndarray, eps: np.ndarray, rho: np.ndarray, la: np.ndarray, lb: np.ndarray, torch_dev=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if torch_dev is not None and D2.size >= 2 ** 16:
        import torch
        with torch.no_grad():
            d2t = torch.as_tensor(D2, dtype=torch.float64, device=torch_dev)
            vt = torch.as_tensor(valid, dtype=torch.bool, device=torch_dev)
            et = torch.as_tensor(eps, dtype=torch.float64, device=torch_dev)
            rt = torch.as_tensor(rho, dtype=torch.float64, device=torch_dev)[:, None]
            lat = torch.as_tensor(la, dtype=torch.float64, device=torch_dev)
            lbt = torch.as_tensor(lb, dtype=torch.float64, device=torch_dev)
            neg_inf = torch.tensor(float("-inf"), dtype=torch.float64, device=torch_dev)
            K = torch.where(vt, -d2t / et[:, None, None], neg_inf)
            top = K.max(dim=2).values
            top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
            K = torch.exp(K - top[:, :, None])
            a = torch.isfinite(lat) & vt.any(dim=2)
            b = torch.isfinite(lbt) & vt.any(dim=1)
            lat = torch.where(a, lat, torch.zeros_like(lat))
            lbt = torch.where(b, lbt, torch.zeros_like(lbt))
            base = (1.0 - rt) * top
            f = torch.where(a, torch.zeros_like(lat), neg_inf)
            g = torch.where(b, torch.zeros_like(lbt), neg_inf)
            v = torch.where(b, torch.ones_like(lbt), torch.zeros_like(lbt))
            live = torch.ones(len(D2), dtype=torch.bool, device=torch_dev)
            for turn in range(TURNS):
                kv = torch.bmm(K, v.unsqueeze(-1)).squeeze(-1).clamp_min(1e-300)
                new_f = torch.where(a, rt * (lat - torch.log(kv)) + base, neg_inf)
                new_f = torch.where(live[:, None], new_f, f)
                u = torch.exp(new_f)
                uk = torch.bmm(u.unsqueeze(1), K).squeeze(1).clamp_min(1e-300)
                new_g = torch.where(b, rt * (lbt - torch.log(uk)), neg_inf)
                new_g = torch.where(live[:, None], new_g, g)
                v = torch.exp(new_g)
                step_f = torch.nan_to_num((new_f - f).abs(), nan=0.0).max(dim=1).values
                step_g = torch.nan_to_num((new_g - g).abs(), nan=0.0).max(dim=1).values
                f, g = new_f, new_g
                if turn:
                    going = live & (torch.maximum(step_f, step_g) >= CLOSE)
                    if not going.any():
                        break
                    if going.sum() < 0.5 * live.sum():
                        live = going
            return f.cpu().numpy(), g.cpu().numpy(), top.cpu().numpy()
    K = np.where(valid, -D2 / eps[:, None, None], -np.inf)
    top = K.max(axis=2)
    top = np.where(np.isfinite(top), top, 0.0)
    K = np.exp(K - top[:, :, None])
    a, b = np.isfinite(la) & valid.any(axis=2), np.isfinite(lb) & valid.any(axis=1)
    la, lb, r = np.where(a, la, 0.0), np.where(b, lb, 0.0), rho[:, None]
    base = (1 - r) * top
    f, g = np.where(a, 0.0, -np.inf), np.where(b, 0.0, -np.inf)
    v = np.where(b, 1.0, 0.0)
    out_f, out_g, live = np.empty_like(f), np.empty_like(g), np.arange(len(D2))
    for turn in range(TURNS):
        new_f = np.where(a, r * (la - np.log(np.maximum((K @ v[:, :, None])[:, :, 0], 1e-300))) + base, -np.inf)
        u = np.exp(new_f)
        new_g = np.where(b, r * (lb - np.log(np.maximum((u[:, None] @ K)[:, 0], 1e-300))), -np.inf)
        v = np.exp(new_g)
        with np.errstate(invalid="ignore"):
            step = np.maximum(np.nan_to_num(np.abs(new_f - f), nan=0.0).max(axis=1), np.nan_to_num(np.abs(new_g - g), nan=0.0).max(axis=1))
        f, g = new_f, new_g
        done = step < CLOSE
        if turn and (done.all() or turn == TURNS - 1):
            out_f[live], out_g[live] = f, g
            break
        if turn and done.mean() > 0.5:
            out_f[live[done]], out_g[live[done]] = f[done], g[done]
            s = ~done
            live, K, a, b, la, lb, r, base, f, g, v = (x[s] for x in (live, K, a, b, la, lb, r, base, f, g, v))
    return out_f, out_g, top


class Peers:
    """Eligible donors in each direction, without storing a square mask."""

    def __init__(self, n, strata, blocks):
        active = self.active = np.asarray(n) > 0
        if active.ndim != 1:
            raise ValueError('Expected 1-D donor cell counts')
        d = len(n)
        def codes(labels):
            if np.shape(labels) != (d,):
                raise ValueError("Expected one label per donor")
            return np.unique(labels, return_inverse=True)[1].reshape(-1)
        unit = self.unit = np.arange(d) if blocks is None else codes(blocks)
        group = self.group = np.zeros(d, dtype=int) if strata is None else codes(strata)
        pair = np.unique(np.stack((unit, group), axis=1), axis=0, return_inverse=True)[1].reshape(-1)
        def count(index):
            return np.bincount(index[active], minlength=d)[index]
        within = count(group) - count(pair)
        self.local = within > 0
        self.size = np.where(active, np.where(self.local, within, active.sum() - count(unit)), 0)

    def any(self):
        return bool(self.size.any())

    def eligible(self, i, j):
        return (self.active[i] & self.active[j] & (self.unit[i] != self.unit[j])
                & (~self.local[i] | (self.group[i] == self.group[j])))

    def batches(self, width):
        if width < 1:
            raise ValueError("A batch must hold at least one comparison")
        d = len(self.size)
        left, right, used = [], [], 0
        for i in range(d - 1):
            if not self.active[i]:
                continue
            j = np.arange(i + 1, d)
            j = j[self.eligible(i, j) | self.eligible(j, i)]
            start = 0
            while start < len(j):
                take = min(width - used, len(j) - start)
                left.append(np.full(take, i, dtype=np.intp))
                right.append(j[start:start + take])
                used += take
                start += take
                if used == width:
                    yield np.concatenate(left), np.concatenate(right)
                    left, right, used = [], [], 0
        if used:
            yield np.concatenate(left), np.concatenate(right)


def peers_of(n: np.ndarray, strata: np.ndarray | None, blocks: np.ndarray | None) -> Peers:
    return Peers(n, strata, blocks)


def one_pass(Z: np.ndarray, code: np.ndarray, D: int, tree: Tree, peers: Peers, threads: int, torch_dev=None) -> tuple[np.ndarray, np.ndarray]:
    """Z after one pass, and for every cell the share of its population that has no counterpart in other donors."""
    N, K = Z.shape
    code_arr = np.asarray(code, dtype=np.int64)
    leaf = np.asarray(tree.leaf, dtype=np.int64)
    if code_arr.shape != (N,) or leaf.shape != (N,):
        raise ValueError(f"code {code_arr.shape} and tree.leaf {leaf.shape} must match (N,)={(N,)}")
    of_leaf, iso = np.arange(len(tree.overlap), dtype=np.int64), tree.spread
    M = int(of_leaf.max()) + 1 if len(of_leaf) else 0
    if N > 0:
        if int(code_arr.min()) < 0 or int(code_arr.max()) >= D:
            raise IndexError(f"Donor code out of bounds [0, {D})")
        if int(leaf.min()) < 0 or int(leaf.max()) >= len(of_leaf):
            raise IndexError(f"Leaf index out of bounds [0, {len(of_leaf)})")
    at = np.ascontiguousarray(code_arr * M + of_leaf[leaf], dtype=np.int64) if N > 0 else np.empty(0, dtype=np.int64)
    kern = _stream.kernel
    if kern is not None and Z.dtype == np.float32 and Z.flags["C_CONTIGUOUS"]:
        n_flat = np.zeros(D * M, dtype=np.float64)
        sums = np.zeros((D * M, K), dtype=np.float64)
        C_f32 = np.empty((D * M, K), dtype=np.float32)
        tr_sum = np.zeros(D * M, dtype=np.float64)
        kern.leaf_moments_f32(Z, at, n_flat, sums, C_f32, tr_sum)
        n = n_flat.reshape(D, M)
        C = (sums / np.maximum(n_flat, 1.0)[:, None]).reshape(D, M, K)
    else:
        n = np.bincount(at, minlength=D * M).reshape(D, M).astype(np.float64)
        sums = np.zeros((D * M, K), dtype=np.float64)
        for k_col in range(K):
            sums[:, k_col] = np.bincount(at, Z[:, k_col].astype(np.float64), minlength=D * M)
        C = sums / np.maximum(n.ravel(), 1.0)[:, None]
        C_f32 = C.astype(np.float32)
        tr_sum = np.zeros(D * M, dtype=np.float64)
        for s0 in range(0, N, 65536):
            s1 = min(s0 + 65536, N)
            at_b = at[s0:s1]
            aw_b = Z[s0:s1] - C_f32[at_b]
            tr_sum += np.bincount(at_b, np.einsum("ij,ij->i", aw_b, aw_b, dtype=np.float64), minlength=D * M)
        C = C.reshape(D, M, K)
    tr = (tr_sum.reshape(D, M) / np.maximum(n - 1, 1)) * (n > 1)
    W, here = n / np.maximum(n.sum(axis=1, keepdims=True), 1), n > 0
    unit = max(float(np.median(iso)), 1e-12)
    known = np.where(n > 1, W, 0.0)
    pooled = np.where(known.sum(axis=0) > 1e-12, (known * tr).sum(axis=0) / np.maximum(known.sum(axis=0), 1e-12), K * unit)
    own = np.where(tr > 1e-12, tr, K * unit)
    middle = (C * here[:, :, None]).sum(axis=1) / np.maximum(here.sum(axis=1), 1)[:, None]
    Cc = C - middle[:, None]
    gap = np.full(D, math.sqrt(unit))
    sq, sqc = np.square(C).sum(axis=2), np.square(Cc).sum(axis=2)
    step = max(PAIRS // (M * M), 1)
    for s in range(0, D, step):
        c, h = C[s:s + step], here[s:s + step]
        d = np.sqrt(np.maximum(np.square(c).sum(2)[:, :, None] + np.square(c).sum(2)[:, None] - 2 * c @ c.transpose(0, 2, 1), 0.0))
        d = np.where(h[:, :, None] & h[:, None], d, np.inf)
        d[:, np.arange(M), np.arange(M)] = np.inf
        near = np.where(h, d.min(axis=2), np.nan)
        for i in np.flatnonzero(h.sum(axis=1) > 1):
            gap[s + i] = max(float(np.nanmedian(near[i])), math.sqrt(unit))
    with np.errstate(divide="ignore"):
        lW = np.log(W)

    if not peers.any():
        moved = np.zeros((D, M, K), dtype=np.float64)
        matched = np.zeros((D, M), dtype=np.float64)
        lost = np.zeros((D, M), dtype=np.float64)
        wider = np.zeros((D, M), dtype=np.float64)
    elif kern is not None:
        # Compiled CPU _trellis.align_tile_sor runs intentionally even when torch_dev is CUDA (>10x faster than batched GPU Sinkhorn, 0 VRAM).
        act_u8 = np.ascontiguousarray(peers.active, dtype=np.uint8)
        unit_i64 = np.ascontiguousarray(peers.unit, dtype=np.int64)
        grp_i64 = np.ascontiguousarray(peers.group, dtype=np.int64)
        loc_u8 = np.ascontiguousarray(peers.local, dtype=np.uint8)
        act_counts = np.ascontiguousarray(here.sum(axis=1), dtype=np.int32)
        act_leaves = np.zeros((D, M), dtype=np.int32)
        for d_i in range(D):
            if act_counts[d_i]:
                act_leaves[d_i, :act_counts[d_i]] = np.flatnonzero(here[d_i]).astype(np.int32)
        has_lbl = tree.label is not None
        lbl_arr = np.ascontiguousarray(tree.label, dtype=np.int64) if has_lbl else np.empty(0, dtype=np.int64)
        C_c = np.ascontiguousarray(C, dtype=np.float64)
        Cc_c = np.ascontiguousarray(Cc, dtype=np.float64)
        C_2d = C_c.reshape(D * M, K)
        Cc_2d = Cc_c.reshape(D * M, K)
        sq_c = np.ascontiguousarray(sq, dtype=np.float64)
        sqc_c = np.ascontiguousarray(sqc, dtype=np.float64)
        W_c = np.ascontiguousarray(W, dtype=np.float64)
        lW_c = np.ascontiguousarray(lW, dtype=np.float64)
        own_c = np.ascontiguousarray(own, dtype=np.float64)
        gap_c = np.ascontiguousarray(gap, dtype=np.float64)

        tile_d = max(min(1536 // max(M, 1), _DONOR_TILE), 1)
        tiles = []
        for i0 in range(0, D, tile_d):
            i1 = min(i0 + tile_d, D)
            if not act_u8[i0:i1].any():
                continue
            for j0 in range(i0, D, tile_d):
                j1 = min(j0 + tile_d, D)
                if not act_u8[j0:j1].any():
                    continue
                tiles.append((i0, i1, j0, j1))

        # Process tiles deterministically and reduce in exact tile order so 1..8 thread outputs are bit-identical!
        tls = threading.local()

        def _get_scratch():
            sc = getattr(tls, "sc", None)
            if sc is None:
                sc = (
                    np.empty((M, M), dtype=np.float64),
                    np.empty(M * M + 1, dtype=np.float64),
                    np.empty(M * M + 1, dtype=np.int32),
                    np.empty(M + 2, dtype=np.int32),
                    np.empty(20 * M + max(M, K) + M * K + 32, dtype=np.float64),
                )
                tls.sc = sc
            return sc

        def _run_tile(tile):
            i0, i1, j0, j1 = tile
            G_raw = np.ascontiguousarray(C_2d[i0 * M : i1 * M] @ C_2d[j0 * M : j1 * M].T, dtype=np.float64)
            G_cent = np.ascontiguousarray(Cc_2d[i0 * M : i1 * M] @ Cc_2d[j0 * M : j1 * M].T, dtype=np.float64)
            D2_p, K_nz_val, K_nz_col, K_row_ptr, s_vec = _get_scratch()
            ni, nj = i1 - i0, j1 - j0
            mv_i = np.zeros((ni, M, K), dtype=np.float64)
            ma_i = np.zeros((ni, M), dtype=np.float64)
            lo_i = np.zeros((ni, M), dtype=np.float64)
            wi_i = np.zeros((ni, M), dtype=np.float64)
            if i0 == j0:
                mv_j = mv_i; ma_j = ma_i; lo_j = lo_i; wi_j = wi_i
            else:
                mv_j = np.zeros((nj, M, K), dtype=np.float64)
                ma_j = np.zeros((nj, M), dtype=np.float64)
                lo_j = np.zeros((nj, M), dtype=np.float64)
                wi_j = np.zeros((nj, M), dtype=np.float64)
            kern.align_tile_sor(
                i0, i1, j0, j1,
                act_u8, unit_i64, grp_i64, loc_u8,
                G_raw, G_cent, C_c, sq_c, sqc_c, W_c, lW_c, own_c,
                act_leaves, act_counts, gap_c, lbl_arr, has_lbl,
                unit, TURNS, CLOSE,
                D2_p, K_nz_val, K_nz_col, K_row_ptr, s_vec,
                mv_i, ma_i, lo_i, wi_i,
                mv_j, ma_j, lo_j, wi_j,
            )
            if i0 == j0:
                return (i0, i1, j0, j1, mv_i, ma_i, lo_i, wi_i, None, None, None, None)
            return (i0, i1, j0, j1, mv_i, ma_i, lo_i, wi_i, mv_j, ma_j, lo_j, wi_j)

        moved = np.zeros((D, M, K), dtype=np.float64)
        matched = np.zeros((D, M), dtype=np.float64)
        lost = np.zeros((D, M), dtype=np.float64)
        wider = np.zeros((D, M), dtype=np.float64)
        with worker_pool(threads) as pool:
            for i0, i1, j0, j1, mvi, mai, loi, wii, mvj, maj, loj, wij in bounded_map(pool, threads, _run_tile, tiles):
                moved[i0:i1] += mvi
                matched[i0:i1] += mai
                lost[i0:i1] += loi
                wider[i0:i1] += wii
                if mvj is not None:
                    moved[j0:j1] += mvj
                    matched[j0:j1] += maj
                    lost[j0:j1] += loj
                    wider[j0:j1] += wij
    else:
        def some(batch):
            a, b = batch
            ok = here[a][:, :, None] & here[b][:, None]
            if tree.label is not None:
                ok &= tree.label[:, None] == tree.label
            far = lambda C, sq: np.where(ok, np.maximum(sq[a][:, :, None] + sq[b][:, None] - 2 * C[a] @ C[b].transpose(0, 2, 1), 0.0), np.inf)
            near = lambda D2: lower_quarter(np.sqrt(np.concatenate([D2.min(axis=2), D2.min(axis=1)], axis=1)))
            D2 = far(C, sq)
            raw, cent = near(D2), near(far(Cc, sqc))
            D2 = np.where(ok, D2, 0.0)
            half = 0.5 * np.maximum(0.5 * (gap[a] + gap[b]), math.sqrt(unit))
            alike = np.maximum(0.0, 1.0 - np.square(cent / np.maximum(half, 1e-12)))
            reach = np.minimum(raw, half) + alike * np.maximum(raw - half, 0.0)
            reach = np.where(np.isfinite(reach), np.maximum(reach, math.sqrt(unit)), math.sqrt(unit))
            tau = np.maximum(np.square(2 * reach), 4 * unit)
            eps = np.maximum(unit, 0.1 * tau)
            f, g, top = match(D2, ok, eps, tau / (tau + eps), lW[a], lW[b], torch_dev=torch_dev)
            with np.errstate(over="ignore", invalid="ignore"):
                P = np.where(ok, np.exp(np.clip(-D2 / eps[:, None, None] - top[:, :, None] + f[:, :, None] + g[:, None], -700, 50)), 0.0)
            out = [0.0] * 4
            for i, j, Q in ((a, b, P), (b, a, P.transpose(0, 2, 1))):
                got, count = Q.sum(axis=2), peers.eligible(i, j)[:, None].astype(np.float64)
                alone, per = np.clip(1 - got / np.maximum(W[i], 1e-12), 0, 1), np.maximum(got, 1e-30)
                w = np.where((got > 1e-30) & here[i], (1 - alone) * count, 0.0)
                to = sp.csr_matrix((np.ones(len(i)), (i, np.arange(len(i)))), shape=(D, len(i)))
                away = ((C[i] - Q @ C[j] / per[:, :, None]) * w[:, :, None]).reshape(len(i), -1)
                ratio = 0.5 * np.log(np.maximum((Q @ own[j][:, :, None])[:, :, 0] / per, 1e-12) / np.maximum(own[i], 1e-12)) * w
                out = [x + to @ y for x, y in zip(out, (away, w, alone * count, ratio))]
            return out
        total = [np.zeros((D, M * K)), np.zeros_like(n), np.zeros_like(n), np.zeros_like(n)]
        if torch_dev is not None:
            for part in map(some, peers.batches(step)):
                for dest, values in zip(total, part):
                    dest += values
        else:
            with worker_pool(threads) as pool:
                for part in bounded_map(pool, threads, some, peers.batches(step)):
                    for dest, values in zip(total, part):
                        dest += values
        moved, matched, lost, wider = total[0].reshape(D, M, K), total[1], total[2], total[3]

    m = peers.size.astype(np.float64)
    one_out, birth = (m / (m + 1))[:, None], np.where(m[:, None] > 0, lost / np.maximum(m[:, None], 1), 0.0)
    ok = (matched > 1e-12) & (m[:, None] > 0)
    V = np.where(ok[:, :, None], (one_out / np.maximum(matched, 1e-12))[:, :, None] * moved.reshape(D, M, K), 0.0)
    size = np.square(V).sum(axis=2)
    keep = np.where(here & (size > 1e-18), (1 - birth) * np.maximum(0.0, 1 - one_out * np.maximum(pooled, K * unit * 1e-6) / np.maximum(n, 1) / np.maximum(size, 1e-18)), 0.0)
    u = np.where(ok & (n >= 4), one_out / np.maximum(matched, 1e-12) * wider, 0.0)
    grow = np.where((n >= 4) & (tr > 1e-12), (1 - birth) * np.maximum(0.0, 1 - one_out / (2 * np.maximum(n - 1, 1)) / np.maximum(u * u, 1e-18)), 0.0)
    scale = np.exp(np.clip(grow * u, -1.5, 1.5)).reshape(-1).astype(np.float32)
    centre, shift = C.reshape(D * M, K).astype(np.float32), (keep[:, :, None] * V).reshape(D * M, K).astype(np.float32)
    out_Z = np.empty_like(Z, dtype=np.float32)
    for s0 in range(0, N, 65536):
        s1 = min(s0 + 65536, N)
        at_b = at[s0:s1]
        mu_b = centre[at_b]
        out_Z[s0:s1] = (mu_b - shift[at_b]) + scale[at_b, None] * (Z[s0:s1] - mu_b)
    return out_Z, birth.ravel()[at]
