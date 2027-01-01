"""Did the expression of a population change with the contrast, and which genes did?

Donors differ in expression for many reasons, and genes differ together. A change is real if it is large against the differences between donors that carry the same label, and against what
counting few molecules in few cells leaves to chance.

For every community of the hierarchy in which abundance is tested, too, a table of counts donors x genes:
  1. If one side of the contrast has more cells per donor than chance would give it, or more counts per cell, it has left cells and molecules out at random before the cells were divided into
     populations (depth), so that both sides have the same distributions of them. A table holds the sums of the counts of the look from which its leaves were made.
  2. Every donor is compared with what its own cells lead to expect: the profiles of the leaves they are in, in the donor's own proportions. These profiles are fitted together with what
     each donor makes more or less of, or donors with many cells in a leaf would be compared with themselves. A change of abundance is no change of state. Donors differ by factors, so they are
     compared on the scale of the logarithm, but on that of counts where counting outweighs the differences between donors. What all genes of a donor have in common is its depth.
  3. The variance of a gene is that of counting plus a common squared coefficient of variation, each gene moderated towards it (Smyth 2004), and each donor with a share of its own:
     patients may differ from each other more than controls.
  4. Do some genes stand out? The effect is read along K^-1 x, K the covariance of the donors over all genes, which leaves out what donors have in common with the contrast by chance. Every
     gene gives a likelihood ratio for a change of its log expression against none (Student). The evidence of the community is the likelihood ratio for "a share of the genes changes, by about
     one e-fold", or by about half of one, averaged; the share is at the border between changes that are seen in the sum over the genes and changes that are seen in single genes, G^(-1/2)
     (Ingster 1997, Donoho and Jin 2004). The scale of the t values is read from the bulk of the genes of the same contrast (Efron 2004): if patients differ more from each other than
     controls, or if donors differ along programs that many genes share, all t values are larger or smaller together, which is no change of some.
  5. Do all genes together move more than donors do? How much of their squares lies along x as it is, over what donors make of it. A contrast that acts through the very differences between
     donors is left out by the first question, not by this one.
Reference sets deal the contrast out anew among the donors that are present; in the smallest designs they are random directions. The study is treated exactly as they are: every number is a
function of the data and of one dealing. The evidence for a community is the mean over both questions; a gene is named by its evidence in both ways to read an effect, along K^-1 x and along x.
"""
from __future__ import annotations
from .depth import anew

import math
import threading
import warnings
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import solve_triangular
from scipy.linalg.blas import ssyrk
from scipy.optimize import nnls
from scipy.special import chdtri, digamma, expit, fdtr, fdtri, ndtr, polygamma, stdtr, stdtrit

from .calibration import StratifiedPermutationStream, exact_permutation_space_info
from .depth import lots, totals
from .glmm import nuisance_basis
from . import _stream
from .hierarchy import lone_share, resolution_posterior, stopping_prior
from ._packed import CompactCSR, ThinnedView
from .quantize import _cpu_worker_budget, bounded_map, worker_pool

_GENE_TILE = 4096
SIZES = 1.0, 0.25                # variances of the log fold-changes that are looked for: one e-fold, as for abundance, or half of one
TOGETHER = 2 ** 21               # numbers per array in the innermost loop: run time only. One thread is a third faster with less, but many threads would wait for each other after every step
NEAR, DEGREE = 3.0, 6            # up to |t| = NEAR the sums over genes are taken by a polynomial of that degree (error below 1e-4 per gene), beyond it gene by gene: run time only
NODES = np.cos(np.pi * (np.arange(DEGREE + 1) + 0.5) / (DEGREE + 1))
POWERS = np.linalg.inv(np.vander(NODES, increasing=True))
ENOUGH = 2 ** 11                 # genes that tell from which level on donors differ by factors, those with most counts: run time only


def variance_trend(y: np.ndarray, noise: np.ndarray, square: np.ndarray, start: float = 0.0) -> float:
    """b >= 0 of the model variance = noise + b square, every gene weighted by the inverse square of its expectation: the root of the sum of square (y - noise - b square) / (noise + b square)^2,
    by Newton's steps between bounds. start: where to begin, if something is known."""
    y, noise, square = (np.asarray(a, dtype=np.float64) for a in (y, np.maximum(noise, 1e-300), square))

    def score(b):
        u = square / (noise + b * square)
        r = (y - noise - b * square) / (noise + b * square)
        return float(u @ r), float((u * u) @ (1 + 2 * r))
    low, high = 0.0, float(np.max((y - noise) / square))
    b = start if 0 < start < high else min(float(square @ (y - noise) / (square @ square)), high)
    if b <= 0:
        b = high / 2
    for _ in range(100 if high > 0 else 0):
        up, bend = score(b)
        low, high = (b, high) if up > 0 else (low, b)
        new = b + up / bend if bend > 0 else -1.0
        if new <= 0 == low and score(0.0)[0] <= 0:
            return 0.0
        b, old = new if low < new < high else (low + high) / 2, b
        if abs(b - old) <= 1e-7 * b:
            return b
    return max(b, 0.0)


def variance_prior(ratio: np.ndarray, df: float) -> tuple[float, float]:
    """Location and degrees of freedom of the scaled inverse chi-square law of the genes' true variance ratios, from observed ones > 0 with df degrees of freedom (Smyth 2004)."""
    z = np.log(ratio)
    e = z - digamma(df / 2.0) + math.log(df / 2.0)
    v = float(np.var(e, ddof=1)) - float(polygamma(1, df / 2.0)) if len(e) > 1 else 0.0
    if v <= 1e-6:
        return float(np.exp(e.mean())), 1e6
    half = 0.5 + 1 / v                                               # trigamma(d0 / 2) = v, by Newton's steps for 1 / trigamma, which is convex and almost a line
    for _ in range(50):
        now = float(polygamma(1, half))
        step = now * (1 - now / v) / float(polygamma(2, half))
        half += step
        if abs(step) < 1e-10 * half:
            break
    half = min(max(half, 1e-2), 5e5)
    return float(np.exp(e.mean() + digamma(half) - math.log(half))), 2.0 * half


class References:
    """The contrast x between donors in studies in which it means nothing: its values dealt out anew among the donors that are present, within strata. Supports 1D (q=1) and 2D (D, q)
    multi-column contrasts with exact GL(q)-invariant subspace orbits and coupled without-replacement conditional subset keys."""

    def __init__(self, x: np.ndarray, stratum: np.ndarray, alpha: float, rng: np.random.Generator, looks: int = 1):
        D, sets = len(x), math.ceil(25 * (1 - alpha) / alpha / looks)
        self.q = 1 if x.ndim == 1 else int(x.shape[1])
        self._alpha = float(alpha)
        str_i32 = np.asarray(stratum, dtype=np.int32)
        if self.q == 1:
            xm = float(np.mean(x)) if D else 0.0
            nz = np.flatnonzero(np.abs(x - xm) > 1e-12 * max(float(np.ptp(x)) if D else 0.0, 1.0))
            k0 = int(nz[0]) if len(nz) else 0
            x_key = x if (D == 0 or x[k0] <= xm) else -x
            dealt = StratifiedPermutationStream(x_key, str_i32, rng).draw_batch(sets)[0]
            self.few = 1 > alpha * (len(dealt) + 1)
            self.listed = np.argsort(np.argsort(x_key, kind="stable"), kind="stable") / max(D, 1)
            if self.few:
                self.numbers = rng.standard_normal((sets, D))
            else:
                self.numbers = np.empty(dealt.shape)
                np.put_along_axis(self.numbers, np.lexsort((rng.random(dealt.shape), dealt)), np.broadcast_to(np.arange(D) / max(D, 1), dealt.shape), axis=1)
            self._dealt = None
            self._gauss = None
        else:
            dealt = StratifiedPermutationStream(x, str_i32, rng).draw_batch(sets)[0]
            self.few = 1 > alpha * (len(dealt) + 1)
            n_ref = sets if self.few else len(dealt)
            self._n_ref = int(n_ref)
            self._dealt = dealt
            self._sub_seed = int(rng.integers(0, 2 ** 31 - 1))
            if self.few:
                self.numbers = rng.standard_normal((n_ref, D, self.q))
                self._gauss = self.numbers
                self.listed = np.zeros(D, dtype=np.float64)
            else:
                # Derive coupled within-stratum donor rank keys directly from self._dealt (exact parent/child tree coupling & zero (n_ref, D, q) copy!)
                proj_rng = np.random.default_rng(self._sub_seed ^ 0x3C3C3C3C)
                proj_w = proj_rng.standard_normal(self.q)
                h_base = x @ proj_w
                h_dealt = dealt @ proj_w if n_ref > 0 else np.empty((0, D), dtype=np.float64)
                h_scale = max(float(np.ptp(h_base)) if D else 0.0, 1.0)
                h_base = np.round(h_base / h_scale, 9)
                h_dealt = np.round(h_dealt / h_scale, 9) if n_ref > 0 else h_dealt
                str_step = float(np.ptp(h_base)) + 10.0 if D else 10.0
                str_off = str_i32.astype(np.float64) * str_step
                h_base_s = h_base + str_off
                h_dealt_s = h_dealt + str_off[None, :]
                self.listed = np.argsort(np.argsort(h_base_s, kind="stable"), kind="stable") / max(D, 1)
                perm_rank = np.empty((n_ref, D), dtype=np.float64)
                if n_ref > 0:
                    np.put_along_axis(
                        perm_rank,
                        np.lexsort((rng.random(h_dealt_s.shape), h_dealt_s)),
                        np.broadcast_to(np.arange(D, dtype=np.float64) / max(D, 1), h_dealt_s.shape),
                        axis=1,
                    )
                self.numbers = perm_rank
                self._gauss = None
        self.stratum = np.asarray(stratum, dtype=np.float64)

    def _ensure_gauss_q(self, D: int) -> np.ndarray:
        if self._gauss is None:
            g_rng = np.random.default_rng(self._sub_seed ^ 0x5A5A5A5A)
            self._gauss = g_rng.standard_normal((self._n_ref, D, self.q))
        return self._gauss

    def __call__(self, value: np.ndarray, present: np.ndarray) -> np.ndarray:
        """The values of the donors that are present as they are (first row), then in every reference set."""
        present_b = np.asarray(present, dtype=bool)
        if self.q == 1:
            at = np.flatnonzero(present_b)
            if self.few:
                return np.vstack([value, self.numbers[:, at]])
            out = np.empty((len(self.numbers) + 1, len(at)))
            out[0] = value
            source = np.argsort(self.stratum[at] + self.listed[at], kind="stable")
            to = np.argsort(self.stratum[at] + self.numbers[:, at], axis=1, kind="stable")
            np.put_along_axis(out[1:], to, np.broadcast_to(value[source], to.shape), axis=1)
            return out

        if present_b.all():
            src = self.numbers if self.few else self._dealt
            return np.concatenate([value[None, :, :], src], axis=0)

        at = np.flatnonzero(present_b)
        str_sub = self.stratum[at].astype(np.int32)
        info_sub = exact_permutation_space_info(value, str_sub, True)
        b_orb_sub = int(info_sub["b_orbit"])
        if self.few or (b_orb_sub <= int(1.0 / max(self._alpha, 1e-300)) + 1 and 1.0 > self._alpha * max(b_orb_sub, 1)):
            g_arr = self._ensure_gauss_q(len(present_b))
            return np.concatenate([value[None, :, :], g_arr[:, at, :]], axis=0)
        source = np.argsort(self.stratum[at] + self.listed[at], kind="stable")
        to = np.argsort(self.stratum[at] + self.numbers[:, at], axis=1, kind="stable")
        out = np.empty((len(to) + 1, len(at), self.q), dtype=np.float64)
        out[0] = value
        src_vals = value[source]
        for s_i in range(len(to)):
            out[s_i + 1, to[s_i]] = src_vals
        return out


class Table:
    """One community of cells: how its donors and genes vary, whatever their labels, and the contrast with its reference sets.

    C, profile, held: the counts, donors x genes, leaves x genes and leaves x donors. P, W: counts and their counting variance, per gene, over all cells of the community.
    order: a number for every gene by which they are put in order, so that sums over genes are the same to the last digit whatever their order in the table. sets is 0 if there is nothing to
    compare: too few donors, or donors that are the same.
    """

    def __init__(self, C: np.ndarray, profile: np.ndarray, held: np.ndarray, P: np.ndarray, W: np.ndarray, X0: np.ndarray, x: np.ndarray, references: References, order: np.ndarray):
        self.sets, self.genes, T = 0, np.zeros(0, dtype=np.int64), C.sum(axis=1, dtype=np.float64)
        self.q = 1 if x.ndim == 1 else int(x.shape[1])
        ok = T > 0
        all_ok = bool(ok.all())
        D = len(T) if all_ok else int(ok.sum())
        C_ok = C if all_ok else C[ok]
        T, X_, held = (T, X0, held) if all_ok else (T[ok], X0[ok], held[:, ok])
        del C
        X_full = np.column_stack([np.ones(D), X_]) if X_.size else np.ones((D, 1))
        self._X_full, self._B_cache = X_full, None
        U0, _ = nuisance_basis(X_full, rtol=1e-10, full_matrices=False)
        nf = D - U0.shape[1]
        off0_col = (lambda A: A - U0 @ (U0.T @ A)) if U0.shape[1] else (lambda A: A.copy())
        off0_row = (lambda R: R - (R @ U0) @ U0.T) if U0.shape[1] else (lambda R: R.copy())
        if self.q == 1:
            x_ = x[ok] - X_ @ np.linalg.lstsq(X_, x[ok], rcond=None)[0]
            if D < 4 or np.linalg.norm(x_) <= 1e-8 * math.sqrt(D):
                return
            if np.square(x_).max() > 0.5 * np.square(x_).sum():
                return                                               # one donor is most of the contrast: nothing in the data tells a change from an unusual donor
            V_D = off0_row(np.asarray(references(x[ok], ok), dtype=np.float64))
            length = np.linalg.norm(V_D, axis=1)
            self.good = length > 1e-8 * math.sqrt(D)
            if nf < 3 or not self.good[0]:
                return
            V_D, length = V_D[self.good] / length[self.good, None], length[self.good]
        else:
            x_ = x[ok] - X_full @ np.linalg.lstsq(X_full, x[ok], rcond=None)[0]
            if D < self.q + 3:
                return
            U_x, sv_x, _ = np.linalg.svd(x_, full_matrices=False)
            if len(sv_x) < self.q or float(sv_x[-1]) <= 1e-8 * math.sqrt(D):
                return
            # GL(q)-invariant maximum donor contrast leverage h_d = ||U_x[d]||^2; abstain if any single donor holds >= 2/3 (singleton arm!)
            if float(np.sum(U_x * U_x, axis=1).max()) >= 2.0 / 3.0 - 1e-12:
                return
            if nf < self.q + 2:
                return
            raw_sets = np.asarray(references(x[ok], ok), dtype=np.float64)     # (1 + sets, D, q)
            if U0.shape[1]:
                V_raw = raw_sets - np.einsum("dr,srq->sdq", U0, np.einsum("di,sdq->siq", U0, raw_sets))
            else:
                V_raw = raw_sets
            u_all, sv_all, _ = np.linalg.svd(V_raw, full_matrices=False)
            good = (sv_all.shape[1] == self.q) & (sv_all[:, -1] > 1e-8 * math.sqrt(D))
            self.good = good
            if not self.good[0]:
                return
            V_D = u_all[good]                                                  # (S, D, q) orthonormal columns in col(U0)^perp
            length = np.sqrt(np.mean(sv_all[good] * sv_all[good], axis=1))
        depth, total, f = float(np.median(T)), float(P.sum()), np.float32
        p, c, reach = P / total, W / total * depth, T / depth                  # profile; variance of a gene's count in a donor of that depth; depth of a donor in units of it
        u2_0 = np.square(U0).sum(axis=1)
        own_d = np.maximum(1.0 - u2_0, 0.0)
        own_pos = own_d > 1e-9
        c_max = C_ok.max(axis=0, initial=0.0) if bool(own_pos.all()) else C_ok[own_pos].max(axis=0, initial=0.0)
        some = np.flatnonzero((c > 1e-9 * p * depth) & (c_max > 0))            # seen in donors of which the design leaves something
        some, G = some[np.argsort(order[some], kind="stable")], len(some)
        if G < 2:
            return
        c, m, U0_32 = c[some], p[some] * depth, U0.astype(f)
        r_inv = 1.0 / reach
        r_inv32 = r_inv.astype(f)
        all_some = (G == C_ok.shape[1]) and bool(np.array_equal(some, np.arange(G)))
        tile_g = G if D * G <= (1 << 20) else _GENE_TILE
        seen = np.empty((D, G), dtype=f)
        for g0 in range(0, G, tile_g):
            g1 = min(g0 + tile_g, G)
            blk = C_ok[:, g0:g1] if all_some else C_ok[:, some[g0:g1]]
            np.multiply(blk.astype(f, copy=False), r_inv32[:, None], out=seen[:, g0:g1])
        del C_ok
        there = held.sum(axis=1) > 0
        profile, held = profile[there][:, some], held[there]                   # counts of the donors, for that depth, and of the leaves
        part = held / T                                                        # of a donor's molecules that is in every leaf
        F_sub = (part / np.sqrt(held.sum(axis=1)[:, None] / depth)).T          # (D, L_v)
        F_perp = off0_col(F_sub)
        tr_few = max(float(own_d @ r_inv - np.square(F_perp).sum()), 0.0)
        if U0.shape[1]:
            M_r0 = (U0.T * r_inv) @ U0
            few_diag = r_inv * (1.0 - 2.0 * u2_0) + np.einsum("dp,pq,dq->d", U0, M_r0, U0) - np.square(F_perp).sum(axis=1)
        else:
            few_diag = r_inv - np.square(F_perp).sum(axis=1)
        noise, best = c * tr_few / nf, np.argsort(-m, kind="stable")[:ENOUGH]
        # Implicit rank-L_v two-way fit of leaves and donors: keeps only L_own = profile / denom ((L_v, G), ~2 MB vs 628 MB!)
        part_T32_d, held32 = f(depth) * part.T.astype(f), held.astype(f)
        cm32 = (c / m).astype(f)

        def between_factor(L_fac):
            diff_b = seen[:, best] - (part_T32_d @ L_fac[:, best])
            if U0_32.shape[1]:
                diff_b -= U0_32 @ (U0_32.T @ diff_b)
            return max(variance_trend(np.square(diff_b).sum(axis=0, dtype=np.float64) / nf, noise[best], m[best] ** 2), 1e-12)

        L_own = profile / (held32 @ np.ones((D, 1), dtype=f))
        b = between_factor(L_own)
        if len(held) > 1:
            denom = np.empty((len(held), G), dtype=f)
            tol_m = 0.01 * m
            for _ in range(20):
                bf = f(b)
                for g0 in range(0, G, tile_g):
                    g1 = min(g0 + tile_g, G)
                    o_t = part_T32_d @ L_own[:, g0:g1]
                    ch_t = np.outer(r_inv32, cm32[g0:g1])
                    mk_t = (seen[:, g0:g1] * bf + ch_t) / (o_t * bf + ch_t)
                    denom[:, g0:g1] = held32 @ mk_t
                L_prev, L_own = L_own, profile / denom
                b = between_factor(L_own)
                dL = L_own - L_prev
                conv = True
                for g0 in range(0, G, tile_g):
                    g1 = min(g0 + tile_g, G)
                    if not (np.abs(part_T32_d @ dL[:, g0:g1]) <= tol_m[g0:g1]).all():
                        conv = False
                        break
                if conv:
                    break
            del denom, L_prev, dL
        shift = c / m / (4 * b * float(reach.min()))
        inv_shift32, shift32 = (1 / shift).astype(f), shift.astype(f)
        for g0 in range(0, G, tile_g):
            g1 = min(g0 + tile_g, G)
            s_t = seen[:, g0:g1]
            o_t = part_T32_d @ L_own[:, g0:g1]
            ch_t = np.outer(r_inv32, cm32[g0:g1])
            s_t += f(0.5) * ch_t * (o_t / (o_t + shift32[g0:g1]))
            np.multiply(s_t, inv_shift32[g0:g1], out=s_t)
            np.log1p(s_t, out=s_t)
            np.multiply(o_t, inv_shift32[g0:g1], out=o_t)
            np.log1p(o_t, out=o_t)
            s_t -= o_t
        del L_own
        if U0_32.shape[1]:
            seen -= U0_32 @ (U0_32.T @ seen)
        seen *= (m + shift).astype(f)
        Q = seen
        spread = c + b * m * m
        for _ in range(100):
            shifts = Q @ (m / spread).astype(f) / float(m @ (m / spread))
            if U0_32.shape[1]:
                shifts -= U0_32 @ (U0_32.T @ shifts)
            Q -= np.outer(shifts, m).astype(f)
            ss = np.square(Q).sum(axis=0, dtype=np.float64)
            b = variance_trend(ss / nf, noise, m * m, b)
            e = np.maximum(noise + b * m * m, 1e-300)
            differ = ss > nf * np.square(1e-5 * m)
            if differ.sum() < 2:
                return
            s0, d0 = variance_prior((ss / nf / e)[differ], float(nf))
            spread = np.maximum((d0 * s0 * e + ss) / (d0 + nf), noise)
            if np.abs(shifts).max() < 1e-4:
                break
        # Contrast-blind donor variances `each` via exact diagonal of over_genes(weight_v) (zero (D, D) GEMM!)
        even = np.minimum(1.0, fdtri(nf, d0, 1 - 1 / G) * s0 * nf * e / np.maximum(ss, 1e-300)) / e
        weight_v = even * m * m / e
        if references.few:
            each = np.ones(D)
        else:
            q2_wv = np.zeros(D, dtype=np.float64)
            for g0 in range(0, G, tile_g):
                g1 = min(g0 + tile_g, G)
                q2_wv += np.square(Q[:, g0:g1]).astype(np.float64) @ weight_v[g0:g1]
            left_var_d = q2_wv - float(weight_v @ c) * few_diag
            chance_v = 2 * float(np.square(weight_v) @ (noise * (2 * e - noise)))
            weak_v = 2 * float(np.square(weight_v * ss).sum()) / float(weight_v @ ss) ** 2
            each = self._variances_u0(left_var_d, U0, chance_v, weak_v)
        # Exact Woodbury square-root inverse of among = B^T diag(each) B on col(U0)^perp:
        # (B^T D_e B)^{-1} = B^T D_e^{-1/2} P_e D_e^{-1/2} B where P_e = I_D - W0_tilde W0_tilde^T
        weight = np.square(m / spread)
        inv_e = 1.0 / each
        inv_sqrt_e = np.sqrt(inv_e)
        if U0.shape[1]:
            U0_e = U0 * inv_sqrt_e[:, None]
            L_e = np.linalg.cholesky(U0_e.T @ U0_e)
            W0_tilde = solve_triangular(L_e, U0_e.T, lower=True).T
            proj_e = lambda M_in: M_in - W0_tilde @ (W0_tilde.T @ M_in)
        else:
            W0_tilde = np.zeros((D, 0), dtype=np.float64)
            proj_e = lambda M_in: M_in
        ss_std = np.empty(G, dtype=np.float64)
        W0_isq = (W0_tilde * inv_sqrt_e[:, None]).T
        inv_e32 = inv_e.astype(f)
        W0_isq32 = W0_isq.astype(f)
        if G < D:
            for g0 in range(0, G, tile_g):
                g1 = min(g0 + tile_g, G)
                Qt_g = Q[:, g0:g1].astype(np.float64)
                s_g = inv_e @ np.square(Qt_g)
                if W0_isq.shape[0]:
                    s_g -= np.square(W0_isq @ Qt_g).sum(axis=0)
                ss_std[g0:g1] = np.maximum(s_g, 0.0)
            # Exact low-rank Woodbury path when G < D: O(D G^2) instead of O(D^3)!
            Qw = proj_e(inv_sqrt_e[:, None] * Q.astype(np.float64)) * np.sqrt(weight)[None, :]
            Gw = Qw.T @ Qw
            mu, k2 = float(np.trace(Gw)) / nf, float((Gw * Gw).sum())
            uneven = k2 - nf * mu * mu
            rho = max(min(max(float(np.square(weight * ss_std).sum()) - k2 / G, 0.0) / uneven, 1.0) if uneven > 0 else 1.0, 1e-6)
            alpha_w, beta_w = 1.0 - rho, rho * mu
            if alpha_w <= 0.0 or beta_w <= 0.0:
                def solve_c(Z_in):
                    return Z_in / max(beta_w, 1e-300)
            else:
                M_g = np.eye(G, dtype=np.float64) + (alpha_w / beta_w) * (0.5 * (Gw + Gw.T))
                L_g = np.linalg.cholesky(M_g)
                def solve_c(Z_in):
                    QtZ = Qw.T @ Z_in
                    Y_g = solve_triangular(L_g.T, solve_triangular(L_g, QtZ, lower=True), lower=False)
                    return (Z_in - (alpha_w / beta_w) * (Qw @ Y_g)) / beta_w
        else:
            # Fused L3-tiled symmetric ssyrk + ss_std: zero (D, G) weight temporary and 2x fewer FLOPs!
            K_up = np.zeros((D, D), dtype=f, order="F")
            sqrt_w32 = np.sqrt(weight).astype(f)
            for g0 in range(0, G, tile_g):
                g1 = min(g0 + tile_g, G)
                Qt_g = Q[:, g0:g1].astype(np.float64)
                s_g = inv_e @ np.square(Qt_g)
                if W0_isq.shape[0]:
                    s_g -= np.square(W0_isq @ Qt_g).sum(axis=0)
                ss_std[g0:g1] = np.maximum(s_g, 0.0)
                Qt_w = np.asfortranarray(Q[:, g0:g1] * sqrt_w32[g0:g1])
                K_up = ssyrk(alpha=1.0, a=Qt_w, beta=1.0, c=K_up, trans=0, lower=0, overwrite_c=1)
                del Qt_w
            K_D = K_up.astype(np.float64)
            del K_up
            il_a, il_b = np.tril_indices(D, -1)
            K_D[il_a, il_b] = K_D[il_b, il_a]
            K_tilde = proj_e(inv_sqrt_e[:, None] * K_D) * inv_sqrt_e[None, :]
            if W0_tilde.shape[1]:
                K_tilde -= (K_tilde @ W0_tilde) @ W0_tilde.T
            K_tilde = 0.5 * (K_tilde + K_tilde.T)
            del K_D
            mu, k2 = float(np.trace(K_tilde)) / nf, float((K_tilde * K_tilde).sum())
            uneven = k2 - nf * mu * mu
            rho = max(min(max(float(np.square(weight * ss_std).sum()) - k2 / G, 0.0) / uneven, 1.0) if uneven > 0 else 1.0, 1e-6)
            C_mat = (1.0 - rho) * K_tilde
            C_mat.ravel()[:: D + 1] += rho * mu
            del K_tilde
            try:
                L_c = np.linalg.cholesky(C_mat)
                del C_mat
                def solve_c(Z_in):
                    return solve_triangular(L_c.T, solve_triangular(L_c, Z_in, lower=True), lower=False)
            except np.linalg.LinAlgError:
                def solve_c(Z_in, _C=C_mat):
                    return np.linalg.solve(_C, Z_in)

        def whiten_cols(RHS_D):
            Z_in = proj_e(inv_sqrt_e[:, None] * RHS_D)
            Y_sol = solve_c(Z_in)
            return off0_col(inv_sqrt_e[:, None] * proj_e(Y_sol))

        tr1_a = max(float(each @ own_d), 1e-12)
        if U0.shape[1]:
            U0_de = (U0.T * each) @ U0
            tr2_a = max(float(np.square(each) @ (1.0 - 2.0 * u2_0) + np.sum(U0_de * U0_de)), 1e-12)
        else:
            tr2_a = max(float(np.square(each).sum()), 1e-12)
        nf_eff = float(np.clip((tr1_a * tr1_a) / tr2_a, 1.0, float(nf)))
        s0, d0 = variance_prior((ss / tr1_a / e)[differ], nf_eff)

        quad_few = lambda A_D: np.maximum(np.square(A_D) @ r_inv - np.square(A_D @ F_perp).sum(axis=1), 0.0)
        quad_among = lambda A_D: np.square(A_D) @ each

        if self.q == 1:
            E_D = whiten_cols(V_D.T).T
            E_D /= (E_D * V_D).sum(axis=1)[:, None]
            if D < 2 * len(V_D):
                O_ev = ((Q * even.astype(f)) @ Q.T).astype(np.float64)
                num_whole = np.sum((V_D @ O_ev) * V_D, axis=1)
            else:
                num_whole = np.zeros(len(V_D), dtype=np.float64)
                for g0 in range(0, G, tile_g):
                    g1 = min(g0 + tile_g, G)
                    Vq = V_D @ Q[:, g0:g1].astype(np.float64)
                    num_whole += np.square(Vq) @ even[g0:g1]
            den_whole = float(even @ c) * quad_few(V_D) + float(even @ (b * m * m)) * quad_among(V_D)
            self.whole = num_whole / np.maximum(den_whole, 1e-300)
            SV_D = V_D * each[None, :]
            if U0.shape[1]:
                SV_D -= (SV_D @ U0) @ U0.T
            vSv = np.sum(V_D * SV_D, axis=1)
            Sv2 = np.sum(SV_D * SV_D, axis=1)
            tm1 = np.maximum(tr1_a - vSv, 1e-12)
            tm2 = np.maximum(tr2_a - 2.0 * Sv2 + vSv * vSv, 1e-12)
            free_s = np.clip((tm1 * tm1) / tm2, 1.0, float(nf - 1))
            nu_s = d0 + free_s
            self.free_s, self.nu_s = free_s.astype(np.float64), nu_s.astype(np.float64)
            self.genes, self.sets, self.G, self.d0, self.b, self.free, self.nu = some, len(V_D), G, d0 * s0, b, float(free_s[0]), float(nu_s[0])
            self._Q, self.ss, self.c, self.m, self._V, self._E = Q, ss.astype(f), c.astype(f), m.astype(f), V_D.astype(f), E_D.astype(f)
            self.unit = f(length[0]) * self.m
            varies = lambda A_D: np.column_stack([quad_few(A_D), quad_among(A_D)])
            var_v = varies(V_D)
            self.beyond, self.along, self.left = varies(E_D).astype(f), var_v.astype(f), np.maximum(np.array([tr_few, tr1_a]) - var_v, 1e-12).astype(f)
            apart = np.stack([c, b * m * m])
            usual = [(a.astype(np.float64) / np.square(length)[:, None]).mean(axis=0) for a in (self.beyond, self.along)]
            self.known = np.stack([m ** 2 / np.maximum(a @ apart * (self.d0 + nf * ss / (np.array([tr_few, nf]) @ apart)) / (d0 + nf), a[0] * c) for a in usual])
        else:
            S_n, q_d = len(V_D), self.q
            V_flat = V_D.transpose(1, 0, 2).reshape(D, S_n * q_d)
            U_flat = whiten_cols(V_flat)
            U_all = U_flat.reshape(D, S_n, q_d).transpose(1, 0, 2)             # (S, D, q)
            E_D = np.empty_like(V_D)
            for s_i in range(S_n):
                M_s = V_D[s_i].T @ U_all[s_i]
                M_s = 0.5 * (M_s + M_s.T)
                ev_m, uv_m = np.linalg.eigh(M_s)
                M_inv_half = (uv_m / np.sqrt(np.maximum(ev_m, 1e-12))) @ uv_m.T
                E_D[s_i] = U_all[s_i] @ M_inv_half
            if D < 2 * S_n * q_d:
                O_ev = ((Q * even.astype(f)) @ Q.T).astype(np.float64)
                num_whole = np.einsum("siq,ij,sjq->s", V_D, O_ev, V_D)
            else:
                V_2d = V_D.transpose(0, 2, 1).reshape(S_n * q_d, D)
                num_whole = np.zeros(S_n, dtype=np.float64)
                for g0 in range(0, G, tile_g):
                    g1 = min(g0 + tile_g, G)
                    Vq = (V_2d @ Q[:, g0:g1].astype(np.float64)).reshape(S_n, q_d, g1 - g0)
                    num_whole += np.square(Vq).sum(axis=1) @ even[g0:g1]
            tr_few_v = np.maximum(np.einsum("siq,i,siq->s", V_D, r_inv, V_D) - np.square(np.einsum("siq,il->slq", V_D, F_perp)).sum(axis=(1, 2)), 0.0)
            SV_D = V_D * each[None, :, None]
            if U0.shape[1]:
                SV_D -= np.einsum("ir,srq->siq", U0, np.einsum("ir,siq->srq", U0, SV_D))
            vSv = np.einsum("siq,siq->s", V_D, SV_D)
            Sv2 = np.einsum("siq,siq->s", SV_D, SV_D)
            VtAV_f2 = np.sum(np.square(np.einsum("sip,siq->spq", V_D, SV_D)), axis=(1, 2))
            den_whole = float(even @ c) * tr_few_v + float(even @ (b * m * m)) * vSv
            self.whole = num_whole / np.maximum(den_whole, 1e-300)
            tm1 = np.maximum(tr1_a - vSv, 1e-12)
            tm2 = np.maximum(tr2_a - 2.0 * Sv2 + VtAV_f2, 1e-12)
            free_s = np.clip((tm1 * tm1) / tm2, 1.0, float(nf - q_d))
            nu_s = d0 + free_s
            self.free_s, self.nu_s = free_s.astype(np.float64), nu_s.astype(np.float64)
            self.genes, self.sets, self.G, self.d0, self.b, self.free, self.nu = some, S_n, G, d0 * s0, b, float(free_s[0]), float(nu_s[0])

            def _diag_pair(Bas):
                W_out = np.empty((S_n, q_d, D), dtype=f)
                mu_out = np.empty((S_n, q_d), dtype=f)
                tr_f_arr = np.empty(S_n, dtype=np.float64)
                tr_a_arr = np.empty(S_n, dtype=np.float64)
                for s_i in range(S_n):
                    Bs = Bas[s_i]                                              # (D, q) in col(U0)^perp
                    BtF = Bs.T @ F_perp
                    Fs = (Bs.T * r_inv) @ Bs - BtF @ BtF.T
                    As = (Bs.T * each) @ Bs
                    Fs = 0.5 * (Fs + Fs.T)
                    As = 0.5 * (As + As.T)
                    # Whiten guaranteed-SPD As (each >= v_floor) rather than PSD Fs, keeping W_out O(1) even when Fs is singular/zero.
                    ev_a, U_a = np.linalg.eigh(As)
                    A_ih = (U_a / np.sqrt(np.maximum(ev_a, 1e-30))) @ U_a.T
                    M_f = A_ih @ Fs @ A_ih
                    mu_f, U_f = np.linalg.eigh(0.5 * (M_f + M_f.T))
                    W_out[s_i] = (Bs @ (A_ih @ U_f)).T.astype(f)               # (q, D)
                    mu_out[s_i] = np.maximum(mu_f, 0.0).astype(f)
                    tr_f_arr[s_i] = max(float(np.trace(Fs)), 0.0) / q_d
                    tr_a_arr[s_i] = float(np.trace(As)) / q_d
                return W_out, mu_out, np.column_stack([tr_f_arr, tr_a_arr])

            self._W_beyond, self.lam_beyond, var_bey = _diag_pair(E_D)
            self._W_along, self.lam_along, var_alo = _diag_pair(V_D)
            self._Q, self.ss, self.c, self.m, self._V, self._E = Q, ss.astype(f), c.astype(f), m.astype(f), V_D.astype(f), E_D.astype(f)
            self.unit = f(length[0]) * self.m
            self.left = np.maximum(np.column_stack([tr_few - tr_few_v, tr1_a - vSv]), 1e-12).astype(f)
            apart = np.stack([c, b * m * m])
            usual = [(a / np.square(length)[:, None]).mean(axis=0) for a in (var_bey, var_alo)]
            self.known = np.stack([m ** 2 / np.maximum(a @ apart * (self.d0 + nf * ss / (np.array([tr_few, nf]) @ apart)) / (d0 + nf), a[0] * c) for a in usual])

    def _basis_B32(self) -> np.ndarray:
        if self._B_cache is None:
            self._B_cache = nuisance_basis(self._X_full, rtol=1e-10, full_matrices=True)[1].astype(np.float32)
        return self._B_cache

    @property
    def V(self) -> np.ndarray:
        B32 = self._basis_B32()
        return self._V @ B32 if self.q == 1 else np.einsum("sdq,di->siq", self._V, B32)

    @property
    def E(self) -> np.ndarray:
        B32 = self._basis_B32()
        return self._E @ B32 if self.q == 1 else np.einsum("sdq,di->siq", self._E, B32)

    @property
    def Q(self) -> np.ndarray:
        return self._basis_B32().T @ self._Q

    @property
    def W_beyond(self) -> np.ndarray:
        return np.einsum("sqd,di->sqi", self._W_beyond, self._basis_B32())

    @property
    def W_along(self) -> np.ndarray:
        return np.einsum("sqd,di->sqi", self._W_along, self._basis_B32())

    @staticmethod
    def _variances_u0(left: np.ndarray, U0: np.ndarray, chance: float, weak: float) -> np.ndarray:
        """Exact KKT-verified matrix-free solver for Rao (1970) non-negative donor variances using thin nuisance basis U0. Where the design leaves of several donors only what they have in common, as of
        the two of a pair, nothing tells their variances apart: of all solutions it is the one nearest to equal variances (the limit of a ridge that vanishes, here the least that numbers can tell).
        weak: how little is known of a variance, and so the least that one is taken to be."""
        D, r0 = U0.shape
        ridge = math.sqrt(np.finfo(np.float64).eps)
        u2 = np.square(U0).sum(axis=1)
        own = np.maximum(1.0 - u2, 0.0)
        even = own
        some = own > 1e-9 * own.max()
        if not some.any():
            return np.ones(D)
        level = float(left[some].sum() / even[some].sum())
        off = np.where(some, left - level * even, 0.0)
        differ, by_chance = float(np.square(off[some] / own[some]).sum()), chance * (int(some.sum()) - 1)
        if level <= 0 or differ <= by_chance:
            return np.ones(D)
        rhs = even + ridge + off * (1.0 - by_chance / differ) / level
        v = np.ones(D, dtype=np.float64)
        U_s = U0[some]
        n_s = len(U_s)
        u2_s = u2[some]
        d_s = 1.0 - 2.0 * u2_s + ridge
        rhs_s = rhs[some]
        converged = False
        if r0 <= 24 and float(d_s.min()) > 1e-6:
            cols = [U_s[:, k] * U_s[:, k] for k in range(r0)]
            rt2 = math.sqrt(2.0)
            for k in range(r0):
                for l_i in range(k + 1, r0):
                    cols.append(rt2 * U_s[:, k] * U_s[:, l_i])
            W_s = np.column_stack(cols) if cols else np.zeros((n_s, 0), dtype=np.float64)
            r_sym = W_s.shape[1]
            I_r = np.eye(r_sym, dtype=np.float64)
            F = np.ones(n_s, dtype=bool)
            v_s = np.zeros(n_s, dtype=np.float64)
            kkt_tol = 1e-12 * max(float(np.abs(rhs_s).max()), 1.0)
            for _ in range(15):
                v_s.fill(0.0)
                if F.any():
                    inv_d = 1.0 / d_s[F]
                    bF_d = rhs_s[F] * inv_d
                    if r_sym > 0:
                        WF = W_s[F]
                        C_sm = I_r + (WF.T * inv_d) @ WF
                        z_sm = np.linalg.solve(C_sm, WF.T @ bF_d)
                        v_s[F] = bF_d - inv_d * (WF @ z_sm)
                    else:
                        v_s[F] = bF_d
                grad = d_s * v_s + (W_s @ (W_s.T @ v_s) if r_sym > 0 else 0.0) - rhs_s
                bad_F = F & (v_s < -kkt_tol)
                bad_Z = (~F) & (grad < -kkt_tol)
                if not (bad_F.any() or bad_Z.any()):
                    v_s = np.maximum(v_s, 0.0)
                    converged = True
                    break
                F[bad_F] = False
                F[bad_Z] = True
        if not converged:
            A_s = np.square(np.eye(n_s) - U_s @ U_s.T) + ridge * np.eye(n_s)
            F = np.ones(n_s, dtype=bool)
            v_s = np.zeros(n_s, dtype=np.float64)
            kkt_tol = 1e-12 * max(float(np.abs(rhs_s).max()), 1.0)
            for _ in range(15):
                v_s.fill(0.0)
                if F.any():
                    L_f = np.linalg.cholesky(A_s[np.ix_(F, F)])
                    v_s[F] = solve_triangular(L_f.T, solve_triangular(L_f, rhs_s[F], lower=True), lower=False)
                grad = A_s @ v_s - rhs_s
                bad_F = F & (v_s < -kkt_tol)
                bad_Z = (~F) & (grad < -kkt_tol)
                if not (bad_F.any() or bad_Z.any()):
                    v_s = np.maximum(v_s, 0.0)
                    converged = True
                    break
                F[bad_F] = False
                F[bad_Z] = True
            if not converged:
                root = np.linalg.cholesky(A_s)
                v_s = nnls(root.T, solve_triangular(root, rhs_s, lower=True))[0]
        v[some] = v_s
        denom = float(v @ own)
        if denom <= 1e-12 * float(own.sum()):
            return np.ones(D)
        v = v * (float(own.sum()) / denom)
        v_floor = min(max(float(weak), 1e-4), 0.05)
        v = np.maximum(v, v_floor)
        return v * (float(own.sum()) / float(v @ own))

    @staticmethod
    def variances(K: np.ndarray, B: np.ndarray, chance: float, weak: float) -> np.ndarray:
        """Variance of every donor in units of their mean, read without the labels. Preserves direct (K, B) signature."""
        D = len(B)
        left = np.einsum("di,ij,dj->d", B, K, B)
        # Reconstruct thin orthonormal complement U0 of B: B B^T = I_D - U0 U0^T
        G_proj = B @ B.T
        R_comp = np.eye(D) - G_proj
        U_c, s_c, _ = np.linalg.svd(0.5 * (R_comp + R_comp.T), full_matrices=False)
        U0 = U_c[:, s_c > 0.5]
        return Table._variances_u0(left, U0, chance, weak)

    def read(self, j: slice, g: slice):
        """Effect of the contrast on genes g in sets j, in counts at the gene's mean, and what is known about it, 1 / its variance: beyond what donors differ in anyway, then as it is."""
        f, Q = np.float32, self._Q[:, g]
        apart, plain = np.stack([self.c[g], f(self.b) * self.m[g] ** 2]), self._V[j] @ Q
        ratio = np.square(plain)
        np.maximum(np.subtract(self.ss[g], ratio, out=ratio), f(0), out=ratio)
        ratio /= self.left[j] @ apart
        free_j = self.free_s[j, None].astype(f)
        nu_j = self.nu_s[j, None].astype(f)
        ratio *= free_j / nu_j
        ratio += f(self.d0) / nu_j
        for b, by in ((self._E[j] @ Q, self.beyond), (plain, self.along)):
            v = by[j] @ apart
            v *= ratio
            yield b, np.reciprocal(np.maximum(v, by[j, :1] * apart[0], out=v), out=v)

    def read_q(self, j: slice, g: slice):
        """Exact GL(q)-invariant q-DOF quadratic form Q_{s,g} ~ q * F_{q, nu_s} for both beyond (E) and along (V)."""
        f, Q = np.float32, self._Q[:, g]
        c_g, bm2_g = self.c[g], f(self.b) * self.m[g] ** 2
        apart = np.stack([c_g, bm2_g])
        V_j = self._V[j]                                                       # (S_j, D, q)
        S_j = len(V_j)
        VtQ = V_j.transpose(0, 2, 1).reshape(S_j * self.q, -1) @ Q             # (S_j*q, G_g)
        plain_ss = np.square(VtQ).reshape(S_j, self.q, -1).sum(axis=1)
        ratio = np.maximum(self.ss[g] - plain_ss, f(0))
        ratio /= self.left[j] @ apart
        free_j = self.free_s[j, None].astype(f)
        nu_j = self.nu_s[j, None].astype(f)
        ratio *= free_j / nu_j
        ratio += f(self.d0) / nu_j
        for W_mat, mu_mat in ((self._W_beyond[j], self.lam_beyond[j]), (self._W_along[j], self.lam_along[j])):
            Z = (W_mat.reshape(S_j * self.q, -1) @ Q).reshape(S_j, self.q, -1)
            c_mu = mu_mat[:, :, None] * c_g[None, None, :]
            v = ratio[:, None, :] * (c_mu + bm2_g[None, None, :])
            np.maximum(v, c_mu, out=v)
            np.maximum(v, f(1e-30), out=v)
            q_stat = (np.square(Z) / v).sum(axis=1)
            yield q_stat

    def rescaled(self, t2: np.ndarray, known: np.ndarray) -> np.ndarray:
        """Squared t (or q*F) values, sets x genes, over their bulk scale in every set (Efron 2004). Uses exact 1D/9-node 1/nu interpolation for O(1) stdtr/fdtr cost."""
        tells, logs = 1 - 1 / (1 + known * SIZES[0]), np.linspace(-3, 3, 1201)
        tells32 = (tells / tells.sum()).astype(np.float32)
        q_d = self.q
        if q_d == 1 and float(np.ptp(self.nu_s)) < 1e-3:
            law = lambda x: 2 * stdtr(self.nu, np.sqrt(x)) - 1
            middle, upper = np.square(stdtrit(self.nu, [0.75, 0.95]))
            below = [np.maximum((t2 < np.float32(at)) @ tells32, 0.5 / self.G) for at in (middle, upper)]
            share, expected = np.minimum(below[0] / below[1], 1.0), law(middle / np.exp(logs)) / law(upper / np.exp(logs))
            scale = np.interp(-share, -expected, logs)
            slope = np.interp(scale, logs, np.gradient(expected, logs))
        else:
            if q_d == 1:
                mid_s = np.square(stdtrit(self.nu_s, 0.75))
                upp_s = np.square(stdtrit(self.nu_s, 0.95))
            else:
                mid_s = q_d * fdtri(q_d, self.nu_s, 0.5)
                upp_s = q_d * fdtri(q_d, self.nu_s, 0.9)
            below = [
                np.maximum((t2 < mid_s[:, None].astype(np.float32)) @ tells32, 0.5 / self.G),
                np.maximum((t2 < upp_s[:, None].astype(np.float32)) @ tells32, 0.5 / self.G),
            ]
            share = np.minimum(below[0] / below[1], 1.0)
            exp_m = np.exp(-logs)[None, :]
            if float(np.ptp(self.nu_s)) < 1e-3:
                nu0 = float(self.nu_s[0])
                m0, u0 = float(mid_s[0]) / q_d, float(upp_s[0]) / q_d
                expected = fdtr(q_d, nu0, m0 * exp_m[0]) / np.maximum(fdtr(q_d, nu0, u0 * exp_m[0]), 1e-12)
                scale = np.interp(-share, -expected, logs)
                slope = np.interp(scale, logs, np.gradient(expected, logs))
            else:
                scale, slope = _locate(self.nu_s, mid_s, upp_s, share, logs, q_dim=q_d)
        error = float(np.mean(share * (1 - share) / below[1] / np.maximum(np.square(slope), 1e-12))) * float(np.square(tells).sum()) / float(tells.sum()) ** 2
        varies = float(np.var(scale, ddof=1)) if len(scale) > 1 else 0.0
        t2 *= np.exp(-scale.mean() - max(1 - error / max(varies, 1e-300), 0.0) * (scale - scale.mean()))[:, None].astype(np.float32)
        return t2

    def statistics(self) -> np.ndarray:
        """For the study, then for every set (NaN if it has no contrast): sparse gene-level evidence and omnibus energy ratio."""
        out, t2, step = np.full((len(self.good), 2), np.nan), np.empty((self.sets, self.G), dtype=np.float32), max(TOGETHER // self.sets, 1)
        parts, known = [slice(g, g + step) for g in range(0, self.G, step)], self.known[0]
        if self.q == 1:
            for g in parts:
                b, v = next(self.read(slice(None), g))
                b *= b
                np.multiply(b, v, out=t2[:, g])
        else:
            for g in parts:
                t2[:, g] = next(self.read_q(slice(None), g))
        self.rescaled(t2, known)
        nu_arg = self.nu_s if float(np.ptp(self.nu_s)) >= 1e-3 else self.nu
        each = sum(sums(t2[:, g].copy(), np.outer(SIZES, known[g]), nu_arg, self.G ** -0.5, q_dim=self.q) for g in parts)
        out[self.good, 0] = np.logaddexp.reduce(each, axis=0) - math.log(len(SIZES))
        out[self.good, 1] = np.log(self.whole)
        return out

    def changes(self, j: slice):
        """Log fold-changes per unit of the contrast in sets j and what is known about them, for all genes, without the shift that all genes have in common."""
        for b, r in self.read(j, slice(None)):
            b = b / self.unit
            r = r * (self.unit ** 2)
            b -= middle(b, np.sqrt(r))[:, None]
            yield b, r

    def size(self) -> float:
        """Standard deviation of the genes' log fold-changes in the study, noise taken out."""
        if self.q == 1:
            b, r = (a[0].astype(np.float64) for a in list(self.changes(slice(1)))[1])
            return math.sqrt(variance_trend(np.square(b), 1 / r, np.ones(self.G)))
        b0 = (self._V[0].T @ self._Q).astype(np.float64) / np.maximum(self.unit.astype(np.float64), 1e-12)[None, :]
        rms2 = np.mean(np.square(b0), axis=0)
        return math.sqrt(variance_trend(rms2, 1.0 / np.maximum(self.known[1], 1e-12), np.ones(self.G)))

    def likelihood(self, every: bool) -> tuple[np.ndarray, np.ndarray | None]:
        """Log fold-change (or GL(q)-invariant RMS magnitude for q>=2) of every gene in the study, and its log likelihood ratio for a change."""
        f, row, other = np.float32, np.cumsum(self.good) - 1, self.good.copy()
        if self.q == 1:
            other[self.good] = np.abs(self._V @ self._V[0]) < 1 - 1e-4
        else:
            ov = np.sum(np.square(np.einsum("siq,ip->sqp", self._V, self._V[0])), axis=(1, 2)) / self.q
            other[self.good] = ov < 1 - 1e-4
        if not other.any():
            if self.q == 1:
                b0 = None
                for b, _ in self.changes(slice(1)):
                    b0 = b[0]
                return b0, None
            b0 = np.sqrt(np.mean(np.square((self._V[0].T @ self._Q) / np.maximum(self.unit, f(1e-12))[None, :]), axis=0)).astype(f)
            return b0, None
        n_sets = self.sets if every else 1
        strip = max(1, (2 ** 19) // max(self.G, 1))
        s = np.full((n_sets, self.G), f(-np.inf), dtype=f)
        known_f = self.known.astype(f)
        b0 = None
        if self.q == 1:
            for s0 in range(0, n_sets, strip):
                s1 = min(s0 + strip, n_sets)
                for k_idx, (known, (b, r)) in enumerate(zip(known_f, self.changes(slice(s0, s1)))):
                    if s0 == 0:
                        b0 = b[0].copy()
                    t2 = b * b * r
                    nu_st = self.nu_s[s0:s1, None].astype(f)
                    lbf_k = log_bayes_factor(t2 / (t2 + nu_st), f(1.0) + known * f(SIZES[0]), nu_st)
                    if k_idx == 0:
                        s[s0:s1] = lbf_k
                    else:
                        np.logaddexp(s[s0:s1], lbf_k, out=s[s0:s1])
        else:
            b0 = np.sqrt(np.mean(np.square((self._V[0].T @ self._Q) / np.maximum(self.unit, f(1e-12))[None, :]), axis=0)).astype(f)
            for s0 in range(0, n_sets, strip):
                s1 = min(s0 + strip, n_sets)
                for k_idx, (known, t2) in enumerate(zip(known_f, self.read_q(slice(s0, s1), slice(None)))):
                    nu_st = self.nu_s[s0:s1, None].astype(f)
                    lbf_k = log_bayes_factor(t2 / (t2 + nu_st), f(1.0) + known * f(SIZES[0]), nu_st, q_dim=self.q)
                    if k_idx == 0:
                        s[s0:s1] = lbf_k
                    else:
                        np.logaddexp(s[s0:s1], lbf_k, out=s[s0:s1])
        row = np.where(other, row, np.resize(row[other], len(row)))[:len(row) if every else 1]
        row[0] = 0
        return b0, s[row] - f(math.log(2))


def middle(b: np.ndarray, w: np.ndarray, bins: int = 2 ** 12) -> np.ndarray:
    """Weighted median of every row, by counting instead of sorting (a straight line within one of so many parts of the range)."""
    low = b.min(axis=1)
    step = np.maximum((b.max(axis=1) - low) / bins, np.finfo(b.dtype).tiny)
    at = ((b - low[:, None]) / step[:, None]).astype(np.int32)
    np.minimum(at, bins - 1, out=at)
    at += (np.arange(len(b), dtype=np.int32) * bins)[:, None]
    here = np.bincount(at.ravel(), w.ravel(), len(b) * bins).reshape(len(b), bins)
    upto = np.cumsum(here, axis=1)
    k = (upto >= 0.5 * upto[:, -1:]).argmax(axis=1)
    row = np.arange(len(b))
    return (low + step * (k + 1 - (upto[row, k] - 0.5 * upto[:, -1]) / np.maximum(here[row, k], 1e-300))).astype(b.dtype)


def log_bayes_factor(z, q, nu: float, q_dim: int = 1):
    """Exact q_dim-DOF marginal log likelihood ratio of a change from z = Q / (nu + Q), Q ~ q_dim * F_{q_dim, nu}; q = 1 + tau^2 * info."""
    return (-0.5 * q_dim) * np.log(q) - 0.5 * (nu + q_dim) * np.log(1 - z * (1 - 1 / q))


def _locate(nu: np.ndarray, mid: np.ndarray, upper: np.ndarray, share: np.ndarray, logs: np.ndarray, q_dim: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Exact monotone binary search on the scale grid (11 evaluations instead of 1201, 0-ULP bit-equal to full-grid interpolation + 3-point gradient)."""
    if q_dim == 1:
        a, b, grid = np.sqrt(mid), np.sqrt(upper), np.exp(-0.5 * logs)
        def p(i):
            z = grid[i]
            return (2.0 * stdtr(nu, a * z) - 1.0) / np.maximum(2.0 * stdtr(nu, b * z) - 1.0, 1e-12)
    else:
        a, b, grid = mid / q_dim, upper / q_dim, np.exp(-logs)
        def p(i):
            z = grid[i]
            return fdtr(q_dim, nu, a * z) / np.maximum(fdtr(q_dim, nu, b * z), 1e-12)
    start = np.zeros(len(nu), dtype=np.intp)
    end = np.full_like(start, len(logs) - 1)
    for _ in range((len(logs) - 2).bit_length()):
        k = (start + end) // 2
        left = (p(k) >= share) | (end - start == 1)
        start, end = np.where(left, k, start), np.where(left, end, k)
    a0, a1 = np.maximum(start - 1, 0), np.minimum(end + 1, len(logs) - 1)
    P0, P1, P2, P3 = p(a0), p(start), p(end), p(a1)
    h = np.diff(logs)
    uniform = bool((h == h[0]).all())
    def gradient(i, x, y, z):
        l, r = h[np.maximum(i - 1, 0)], h[np.minimum(i, len(h) - 1)]
        result = (z - x) / (2.0 * h[0]) if uniform else ((-r / (l * (l + r))) * x + ((r - l) / (l * r)) * y + (l / (r * (l + r))) * z)
        return np.where(i == 0, (z - y) / r, np.where(i == len(h), (y - x) / l, result))
    def interp(u, lo_u, hi_u, x, y):
        return np.where(u <= lo_u, x, np.where(u >= hi_u, y, (y - x) / (hi_u - lo_u) * (u - lo_u) + x))
    lo, hi = logs[start], logs[end]
    val = interp(-share, -P1, -P2, lo, hi)
    slope = interp(val, lo, hi, gradient(start, P0, P1, P2), gradient(end, P1, P2, P3))
    return val, slope


def _row_sums(t2: np.ndarray, r: np.ndarray, nu: np.ndarray, share: float, q_dim: int = 1) -> np.ndarray:
    """Exact order-preserving double-precision row-blocked log-BF summation with L2-resident scratch buffers (0-ULP bit-equal to full float64 summation)."""
    log_odds = math.log(share / (1.0 - share))
    stay = math.log1p(-share)
    q = np.asarray(1.0 + r, dtype=np.float64)
    normalizer = (-0.5 * q_dim) * np.log(q)
    shrink = 1.0 - 1.0 / q
    degree = 0.5 * (nu + q_dim)
    out = np.empty((len(q), len(t2)), dtype=np.float64)
    batch = max(1, (2 ** 15) // t2.shape[1]) if t2.flags.c_contiguous else len(t2)
    width = min(len(t2), batch)
    storage = [np.empty_like(t2[:width], dtype=np.float64, order="K") for _ in range(3)]
    for i in range(0, len(t2), batch):
        block = slice(i, i + batch)
        x = t2[block]
        z, y, work = (a[:len(x)] for a in storage)
        np.add(x, nu[block, None], out=z)
        np.divide(x, z, out=z)
        for k in range(len(q)):
            np.multiply(z, shrink[k], out=y)
            np.subtract(1.0, y, out=y)
            np.log(y, out=y)
            y *= degree[block, None]
            np.subtract(normalizer[k], y, out=y)
            y += log_odds
            np.abs(y, out=work)
            np.negative(work, out=work)
            np.exp(work, out=work)
            np.log1p(work, out=work)
            np.maximum(y, 0.0, out=y)
            y += work
            y += stay
            out[k, block] = y.sum(axis=1)
    return out


def sums(t2: np.ndarray, r: np.ndarray, nu: float | np.ndarray, share: float, q_dim: int = 1) -> np.ndarray:
    """Sum of log(1 - share + share BF) over genes. Supports scalar or per-set Welch-Satterthwaite residual df `nu` and arbitrary contrast rank `q_dim >= 1`."""
    if isinstance(nu, np.ndarray) and nu.ndim == 1:
        nu_arr = np.asarray(nu, dtype=np.float64)
        if float(np.ptp(nu_arr)) < 1e-3:
            nu = float(nu_arr[0])
        else:
            return _row_sums(t2, r, nu_arr, share, q_dim=q_dim)
    near_q = NEAR ** 2 if q_dim == 1 else float(chdtri(q_dim, 2.0 * float(ndtr(-NEAR))))
    f, q, top = np.float32, 1 + r, near_q / (float(nu) + near_q)

    def each(z, q):
        y = log_bayes_factor(z, q, nu, q_dim=q_dim) + math.log(share / (1 - share))
        return np.maximum(y, 0) + np.log(1 + np.exp(-np.abs(y))) + math.log1p(-share)
    A = np.tensordot(POWERS, each((NODES[:, None, None] + 1) / 2 * top, q), 1)                     # powers of w = 2 z / top - 1, sizes, genes
    out, w = np.repeat(A[0].sum(axis=1)[:, None], len(t2), axis=1), np.add(t2, f(nu))
    np.divide(t2, w, out=w)
    far = np.flatnonzero(w > f(top))
    if len(far):
        at, gene = np.divmod(far, r.shape[1])
        for o, more in zip(out, each(w.ravel()[far].astype(np.float64), q[:, gene]) - A.sum(axis=0)[:, gene]):               # A.sum: the polynomial at w = 1
            o += np.bincount(at, more, len(t2))
        w.ravel()[far] = f(top)
    w *= f(2 / top)
    w -= f(1)
    A, power = A.astype(f), t2
    power[:] = w
    for k in range(1, DEGREE + 1):
        out += (power @ A[k].T).T
        if k < DEGREE:
            power *= w
    return out


def summed(X, group: np.ndarray, groups: int, rows: np.ndarray | None = None, presorted: bool = False):
    """Sums of the rows of X (or of those listed), group by group; sparse."""
    rows = np.arange(X.shape[0]) if rows is None else rows
    r_ord = rows if presorted else rows[np.argsort(group, kind="stable")]
    begin = np.concatenate([[0], np.cumsum(np.bincount(group, minlength=groups))])
    if isinstance(X, (CompactCSR, ThinnedView)):
        sub = X.gather_csr(r_ord)
        return sp.csr_matrix((np.ones(len(r_ord), dtype=sub.dtype), np.arange(len(r_ord), dtype=sub.indices.dtype), begin.astype(sub.indptr.dtype)), shape=(groups, len(r_ord))) @ sub
    return sp.csr_matrix((np.ones(len(r_ord), dtype=X.dtype), r_ord.astype(X.indices.dtype), begin.astype(X.indptr.dtype)), shape=(groups, X.shape[0])) @ X       # types as in X, or X would be copied


class States:
    """The communities of a hierarchy of leaves (leaves first, then merges[t] joined as node M + t, the root left out) for one contrast x between donors, and its reference sets.
    X: counts, cells x genes. donor, leaf: of every cell."""

    def __init__(self, X, donor: np.ndarray, leaf: np.ndarray, merges: np.ndarray, X0: np.ndarray, x: np.ndarray, references: References, threads: int = 1, stays=slice(None)):
        D, M = len(x), len(merges) + 1
        self.X, self.X0, self.x, self.donor, self.merges, self.threads = X, X0, x, donor, merges, threads
        self.depth = totals(X)
        self.count, self.first = np.ones(2 * M - 1, dtype=np.int64), np.zeros(2 * M - 1, dtype=np.int64)
        for t, (a, b) in enumerate(merges, start=M):
            self.count[t] = self.count[a] + self.count[b]
        for t in range(2 * M - 2, M - 1, -1):                        # leaves in the order of the tree: the leaves of a community are one stretch
            a, b = merges[t - M]
            self.first[a], self.first[b] = self.first[t], self.first[t] + self.count[a]
        place = self.first[leaf]
        keep = np.arange(len(donor), dtype=np.int64) if isinstance(stays, slice) else np.flatnonzero(stays).astype(np.int64)
        place_k, donor_k = place[keep], donor[keep]
        self.cells = keep[np.lexsort((donor_k, place_k))]
        self.begin = np.concatenate([[0], np.cumsum(np.bincount(place_k, minlength=M))])
        self.held = np.bincount(place_k * D + donor_k, self.depth[keep], M * D).reshape(M, D)        # molecules of every donor in every leaf (strictly equalized stay cells!)
        self.P, self.W, self.W_within = (np.zeros((M, X.shape[1])) for _ in range(3))
        self.references, self.sets, self.genes = references, len(references.numbers), X.genes if isinstance(X, ThinnedView) else lots(X, threads)[1]
        base_x = X.base if isinstance(X, ThinnedView) else X
        is_int = np.issubdtype(base_x.dtype, np.integer)
        # Exact IEEE-754 binary32 integer range (<= 2^24 = 16,777,216): halves Strahler stack RAM with 0-ULP integer loss!
        self._c_dtype = np.float32 if (is_int and float(self.held.sum(axis=0).max(initial=0.0)) <= float(1 << 24)) else np.float64
        self._fast_leaf = is_int and _stream.can_accumulate(X)

    def weights(self, l: int) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
        """For the counting variance within the donors of leaf l: how many of its cells with any molecules every donor has, n, and the weight of every cell, H / ((n - 1) L), L its depth and H that
        of the donor there, 0 where n < 2. For C the counts of the donor, sum over its cells of weight x^2 less C^2 / (n - 1) is H / (n - 1) sum (x - L C / H)^2 / L: its mean is the counting
        variance of C however deep the cells are, and whatever the donors differ in (Gauss-Markov).
        And the grids at which the terms weight x^2 are split in two parts: the sums of either part are exact, so they are the same in whatever order and pieces the cells are read. No sum of terms is
        above that of weight L^2, and a rest is at most half a step of the first grid."""
        cells = self.cells[self.begin[l]:self.begin[l + 1]]
        donor, depth = self.donor[cells], self.depth[cells]
        n = np.bincount(donor[depth > 0], minlength=len(self.x))
        some = (depth > 0) & (n[donor] > 1)
        weight, d = np.zeros(len(cells)), donor[some]
        weight[some] = self.held[l, d] / ((n[d] - 1) * depth[some])
        digits = np.finfo(np.float64).nmant
        coarse = math.ldexp(1.0, math.frexp(2 * float((weight * depth * depth).sum()))[1])
        return n, weight, (coarse, math.ldexp(coarse, math.frexp(2 * len(cells))[1] - digits))

    def within(self, l: int, C: np.ndarray, n: np.ndarray, squares: np.ndarray) -> np.ndarray:
        """The counting variance of every gene in leaf l, summed over donors and free of what they differ in. squares, (genes, 2): the sums of weight x^2. Donors with one cell there tell nothing
        about it: their molecules are taken to be spread as those of the others. A gene that only they have, or all genes if there are no others, vary as W says."""
        several, total = np.flatnonzero(n > 1), self.P[l]
        if not len(several):
            return self.W[l]
        of_donors, counts, step = np.zeros(len(total)), np.zeros(len(total)), max(1, TOGETHER // 8 // max(len(total), 1))
        for a in range(0, len(several), step):                       # C may be in single precision, which does not hold its squares
            rows = several[a:a + step]
            c = C[rows].astype(np.float64)
            counts += c.sum(axis=0)
            np.square(c, out=c)
            c /= (n[rows] - 1.0)[:, None]
            c[0] += of_donors                                        # donor after donor, wherever a step ends
            of_donors = c.sum(axis=0)
        v = np.maximum(squares[:, 0] + squares[:, 1] - of_donors, 0.0)
        if len(several) == np.count_nonzero(n):
            return v
        return np.where(counts > 0, v * (total / np.maximum(counts, 1e-300)), self.W[l])

    def pieces(self, leaves):
        """The cells of these leaves, one leaf after the other, so many counts at a time; whether they are the last of their leaf; and their weights, and the grids for these."""
        for l in leaves:
            cells, last, a = self.cells[self.begin[l]:self.begin[l + 1]], False, 0
            _, weight, grids = self.weights(l)
            end = np.concatenate([[0], np.cumsum(self.X.indptr[cells + 1] - self.X.indptr[cells])])
            while not last:
                b = min(max(int(np.searchsorted(end, end[a] + TOGETHER, side="right")) - 1, a + 1), len(cells))
                last = b == len(cells)
                yield cells[a:b], last, weight[a:b], grids
                a = b

    def read(self, piece: tuple) -> tuple:
        """Sums over some cells, per gene: of every donor, of all of them times their depth, of the squares, and of these by weight, in two parts."""
        cells, last, weight, (coarse, fine) = piece
        part = self.X[cells].astype(np.float64)
        of_donors, cross = summed(part, self.donor[cells], len(self.x)).tocoo(), self.depth[cells] @ part
        part.data **= 2
        term = np.repeat(weight, np.diff(part.indptr)) * part.data
        high = (term + coarse) - coarse
        low = ((term - high) + fine) - fine
        return of_donors, cross, np.asarray(part.sum(axis=0)).ravel(), np.column_stack([np.bincount(part.indices, a, part.shape[1]) for a in (high, low)]), last

    def of_leaf(self, l: int, some) -> np.ndarray:
        """The counts of a leaf, donors x genes, from what was read of its cells. Its counts per gene, and the squared deviations of its cells from its profile, are written to P and W, and
        the counting variance within its donors to W_within."""
        C, cross, square, squares, last = np.zeros((len(self.x), self.X.shape[1]), dtype=self._c_dtype), 0.0, 0.0, 0.0, False
        while not last:
            of_donors, c, s, t, last = next(some)
            C[of_donors.row, of_donors.col] += of_donors.data.astype(self._c_dtype, copy=False)
            cross, square, squares = cross + c, square + s, squares + t
        self.P[l] = total = C.sum(axis=0, dtype=np.float64)
        p = total / max(total.sum(), 1e-300)
        self.W[l] = np.maximum(square - 2 * p * cross + p * p * np.square(self.depth[self.cells[self.begin[l]:self.begin[l + 1]]]).sum(), 0.0)
        self.W_within[l] = self.within(l, C, self.weights(l)[0], squares)
        return C

    def _of_leaf_direct(self, l: int) -> np.ndarray:
        """Zero-copy parallel nogil leaf accumulation via _trellis without temporary CSR/COO matrices."""
        D, G = len(self.x), self.X.shape[1]
        C = np.zeros((D, G), dtype=self._c_dtype)
        total = np.zeros(G, dtype=np.float64)
        cross = np.zeros(G, dtype=np.float64)
        square = np.zeros(G, dtype=np.float64)
        squares = np.zeros((G, 2), dtype=np.float64)
        cells = self.cells[self.begin[l]:self.begin[l + 1]]
        n, weight, grids = self.weights(l)
        if len(cells):
            _stream.accumulate_leaf(self.X, cells, self.donor[cells], self.depth[cells], C, total, cross, square, weight, squares, *grids)
        self.P[l] = total
        p = total / max(float(total.sum()), 1e-300)
        self.W[l] = np.maximum(square - 2.0 * p * cross + p * p * float(np.square(self.depth[cells]).sum()), 0.0)
        self.W_within[l] = self.within(l, C, n, squares)
        return C

    def each(self, nodes: np.ndarray, work, most: int | None = None):
        """work(v, table) of all these communities, not in their order: a cell is read once, for its leaf, and the counts of every other community are the sum of those of its two parts, the part
        that needs more room first. most: so many matrices of donors x genes that wait for a thread, and results that wait for the caller, at the most."""
        M, wanted, inside, need = len(self.merges) + 1, np.zeros(len(self.count), dtype=bool), np.zeros(len(self.count), dtype=bool), np.ones(len(self.count), dtype=np.int64)
        wanted[nodes] = True
        for v in range(len(need) - 1, M - 1, -1):
            inside[self.merges[v - M]] = inside[v] or wanted[v]
        for v in range(M, len(need)):
            a, b = need[self.merges[v - M]]
            need[v] = max(a, b) + (a == b)
        order, open_ = [], np.flatnonzero(wanted & ~inside).tolist()
        while open_:
            order.append(v := open_.pop())
            if v >= M:
                a, b = self.merges[v - M].tolist()
                open_ += [a, b] if need[a] >= need[b] else [b, a]
        order.reverse()                                              # both parts before the whole
        bytes_per_c = max(len(self.x) * self.X.shape[1] * np.dtype(self._c_dtype).itemsize, 1)
        most_auto = max(1, min(self.threads, (2 ** 27) // max(len(self.x) * self.X.shape[1] * 8, 1)))
        most = most_auto if most is None else most
        blas_t = min(16, max(1, self.threads // most)) if len(self.x) >= 512 else 1
        with worker_pool(self.threads, blas_threads=blas_t) as pool:
            parts, waiting = [], deque()
            if self._fast_leaf:
                sync_leaf = bytes_per_c >= 32 * 1024 * 1024
                if not sync_leaf:
                    leaf_order = [self.first[v] for v in order if v < M]
                    leaf_flight = max(1, min(self.threads, (2 ** 26) // bytes_per_c))
                    leaf_iter = bounded_map(pool, leaf_flight, self._of_leaf_direct, leaf_order)
                for v in order:
                    if v < M:
                        C = self._of_leaf_direct(self.first[v]) if sync_leaf else next(leaf_iter)
                    else:
                        c1, c2 = parts.pop(), parts.pop()
                        C = np.add(c1, c2)
                        del c1, c2
                    if inside[v]:
                        parts.append(C)
                    if wanted[v]:
                        if len(waiting) == most:
                            yield waiting.popleft().result()
                        waiting.append(pool.submit(work, v, C))
                    del C
            else:
                some = bounded_map(pool, self.threads, self.read, self.pieces(self.first[v] for v in order if v < M))
                for v in order:
                    if v < M:
                        C = self.of_leaf(self.first[v], some)
                    else:
                        c1, c2 = parts.pop(), parts.pop()
                        C = np.add(c1, c2)
                        del c1, c2
                    if inside[v]:
                        parts.append(C)
                    if wanted[v]:
                        if len(waiting) == most:
                            yield waiting.popleft().result()
                        waiting.append(pool.submit(work, v, C))
                    del C
            while waiting:
                yield waiting.popleft().result()

    def table(self, v: int, C: np.ndarray, references: References | None = None) -> Table:
        """Community v, whose counts are C."""
        leaves = slice(int(self.first[v]), int(self.first[v] + self.count[v]))
        P = self.P[leaves]
        return Table(C, P.astype(np.float32), self.held[leaves], P.sum(axis=0), self.W_within[leaves].sum(axis=0), self.X0, self.x, self.references if references is None else references, self.genes)

    def statistics(self) -> tuple[np.ndarray, np.ndarray]:
        """(1 + sets, nodes, questions), the study first, NaN where a community, or a set in it, cannot be tested; and the size of the change in every community of the study."""
        nodes = max(2 * len(self.merges), 1)
        out, size = np.full((1 + self.sets, nodes, 2), np.nan), np.zeros(nodes)

        def one(v, C):
            t = self.table(v, C)
            if t.sets:
                out[:, v], size[v] = t.statistics(), t.size()
        for _ in self.each(np.arange(nodes), one):
            pass
        return out, size


def shares(s: np.ndarray) -> np.ndarray:
    """Share of the genes that changed in each of several communities, by maximum likelihood from their log likelihood ratios (communities x genes): a gene changed in one of them or in none.
    Shares that fade away are left out of the sums, and taken up again if they should grow in the end."""
    ratio, w, G = np.exp(np.minimum(s, 60), dtype=np.float32), np.full(len(s), 0.5 / len(s)), s.shape[1]
    use, now = np.arange(len(s)), ratio
    for _ in range(10000):
        rest = 1.0 / np.maximum(max(1.0 - float(w.sum()), 0.0) + w[use].astype(np.float32) @ now, 1e-30)
        gain = now @ rest / G                                        # 1 for every share above 0 where the likelihood is highest, and at most 1 for the others
        done, w[use] = np.abs(gain - 1) @ w[use] < 0.01 / G, w[use] * gain                            # a hundredth of a gene moves
        fade = (w[use] < 0.01 / G) & (gain < 1)
        if fade.any():
            w[use[fade]] = 0
            use = use[~fade]
            now = ratio[use]
        if done:
            grow = np.flatnonzero((w == 0) & (ratio @ rest / G > 1 + 1e-3))
            if not len(grow):
                break
            w[grow], use = 0.02 / G, np.union1d(use, grow)
            now = ratio[use]
    return w


def evidence(T: np.ndarray, merges: np.ndarray = np.empty((0, 2), dtype=np.int64)) -> np.ndarray:
    """Log evidence for a change, (1 + sets, nodes), from the statistics of communities, (1 + sets, nodes, questions): the study, then its reference sets.

    Every statistic is measured against those of all other dealings in its community. How far out such a value is, is read from all other dealings in all communities together, the upper
    tenth of their law taken as exponential, with the median that they have there: one in which something changed does not move it. So the study is judged by the sets as each of them is by
    the others and the study, and if nothing changed all of them are alike. A p-value counts as evidence by the average over all power calibrators, the integral of k p^(k-1) over k in
    (0, 1) (Vovk and Sellke): its mean is 1 if nothing changed, whatever a change would look like. So the evidence is the mean over both questions. merges: how the communities join.
    """
    known, total = np.isfinite(T), np.full(T.shape[:2], -np.inf)
    T = np.where(known, T, 0.0)
    n = np.maximum(known.sum(axis=0) - 1, 1)                         # others
    mean = T.sum(axis=0) / (n + 1)
    away = (T - mean) * known
    spread = np.sqrt(np.maximum(np.square(away).sum(axis=0) - np.square(away) * (n + 1) / n, 0.0) / n)         # of the others about their own mean
    ok = known & (spread > 1e-6 * np.maximum(np.abs(mean), 1e-3))
    away, spread = np.where(ok, away * (n + 1) / n, -np.inf), np.where(ok, spread, 0.0)
    # A change shows in the dealings, too, for in some of them the donors are divided much as in the study. So a population that changed varies more among them than one does that holds others besides,
    # and that one, measured by itself, would seem to be surer to have changed as a whole. If a part is farther out than the whole, both are measured by the scale of the part
    top, by = away.copy(), spread.copy()
    for t, (a, b) in enumerate(merges[:-1], start=len(merges) + 1):
        left = top[:, a] >= top[:, b]
        part, scale = np.where(left, top[:, a], top[:, b]), np.where(left, by[:, a], by[:, b])
        inside = part > top[:, t]
        spread[:, t] = np.where(inside, np.maximum(spread[:, t], scale), spread[:, t])
        top[:, t], by[:, t] = np.where(inside, part, top[:, t]), np.where(inside, scale, spread[:, t])
    z = np.where(ok, np.clip(away / np.where(ok, spread, 1.0), -1e9, 1e9), -np.inf)
    for k in range(T.shape[2]):
        row, use = z[:, :, k], ok[:, :, k]
        law, others = np.sort(row[use]), (use.sum() - use.sum(axis=1))[:, None]
        if len(law) == 0:
            continue
        start = law[int(0.9 * len(law))]                             # of the tail
        above = len(law) - np.searchsorted(law, row) - np.stack([len(r) - np.searchsorted(np.sort(r), r) for r in row])        # values of the others that are not lower
        excess = np.maximum(np.where(use, row, start) - start, 0.0)
        beyond, half = of_others(excess)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_p = np.where((excess > 0) & (beyond > 0), np.log(beyond / others) - math.log(2) * excess / half, np.log((above + 1) / (others + 1)))
        total = np.logaddexp(total, np.where(use, calibrated(log_p), 0.0))
    return total - math.log(T.shape[2])


def of_others(excess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every row (rows x 1): how many values above 0 there are in all other rows, and the median of these."""
    which = np.flatnonzero(excess.ravel() > 0)
    which = which[np.argsort(excess.ravel()[which], kind="stable")]
    values, rows = excess.ravel()[which], which // excess.shape[1]
    count = np.bincount(rows, minlength=len(excess))
    own, out = np.split(np.argsort(rows, kind="stable"), np.cumsum(count)[:-1]), np.ones(len(excess))              # places of its own among all, from the lowest
    for k, mine in enumerate(own):
        left = len(values) - len(mine)
        if left:
            at = (left - 1) // 2
            while True:                                              # own values up to there do not count
                to = (left - 1) // 2 + np.searchsorted(mine, at, side="right")
                if to == at:
                    break
                at = to
            out[k] = values[at]
    return (len(values) - count)[:, None], out[:, None]

def calibrated(log_p: np.ndarray) -> np.ndarray:
    """log of (1 - p + p log p) / (p log(p)^2)."""
    near = log_p > -1e-3
    q = np.where(near, -1.0, log_p)
    return np.where(near, -math.log(2.0), np.log(-np.expm1(q) + np.exp(q) * q) - q - 2 * np.log(-q))


def shared_noise(merges: np.ndarray, stop: np.ndarray, lbf: np.ndarray) -> np.ndarray:
    """Power <= 1 of the evidence "look inside t" for every merge t = (a, b): both parts rest on the same donors, so together they are worth less than their product. Read from the
    variances over the sets, (Var W_a + Var W_b) / Var(W_a + W_b), W the log evidence at and below a node as in resolution_posterior."""
    M, p = len(merges) + 1, lone_share(len(merges) + 1)[0]
    W, power = np.logaddexp(math.log1p(-p), math.log(p) + lbf), np.ones(M - 1)
    with np.errstate(divide="ignore"):
        here, below = np.log(stop), np.log1p(-stop)
    for t, (a, b) in enumerate(merges, start=M):
        both = W[:, a] + W[:, b]
        spread = float(both.var())
        if spread > 0:
            power[t - M] = min(float(W[:, a].var() + W[:, b].var()) / spread, 1.0)
        if t < 2 * M - 2:
            W[:, t] = np.logaddexp(here[t] + W[:, t], below[t] + power[t - M] * both)
    return power


def in_rows(X):
    """The counts, cells x genes, canonical, without stored zeros, and wide enough to sum without overflow (CompactCSR for backed inputs)."""
    if isinstance(X, (CompactCSR, ThinnedView)):
        return X
    copied = False
    if not sp.issparse(X) and not isinstance(X, np.ndarray):         # backed on disk -> single-pass 1-byte CompactCSR!
        packed, is_nc, _ = CompactCSR.ingest_backed(X)
        if not is_nc and packed is not None:
            return packed
        X = sp.vstack([sp.csr_matrix(X[i:i + 2 ** 14]) for i in range(0, X.shape[0], 2 ** 14)], format="csr")
        copied = True
    elif not sp.isspmatrix_csr(X):
        X = sp.csr_matrix(X)
        copied = True

    def twice(part):
        n = part.nnz
        part.sum_duplicates()
        return part.nnz < n
    if not X.has_canonical_format and any(twice(X[i:i + 2 ** 14]) for i in range(0, X.shape[0], 2 ** 14)):       # a gene twice in a cell
        if not copied:
            X = X.copy()
            copied = True
        X.sum_duplicates()
    if np.count_nonzero(X.data) < X.nnz:                             # zeros in so many words
        if not copied:
            X = X.copy()
            copied = True
        X.eliminate_zeros()
    if np.issubdtype(X.dtype, np.integer):
        need_i64 = X.nnz > 0 and float(X.data.max()) * max(X.shape[0], 1) > float(np.iinfo(np.int32).max)
        if need_i64 and X.dtype.itemsize < 8:
            X = X.astype(np.int64, copy=True)
        elif X.dtype.itemsize < 4:
            X = X.astype(np.int32, copy=True)
    if X.indices.dtype == np.int64 and X.shape[1] < np.iinfo(np.int32).max:
        X = sp.csr_matrix((X.data, X.indices.astype(np.int32, copy=False), X.indptr), shape=X.shape)
    if not X.has_sorted_indices:
        if not copied:
            X = X.copy()
            copied = True
        X.sort_indices()
    return X


@dataclass
class StateChanges:
    """Changes of expression for a contrast with one degree of freedom. Effects are log2 fold-changes per unit of the covariate."""
    p: np.ndarray                    # (leaves,) share of reference sets in which some leaf is at least as surely changed (family-wise)
    doubt: np.ndarray                # (leaves,) probability that the leaf's expression did not change, averaged over all resolutions of the hierarchy
    size: np.ndarray                 # (leaves,) expected standard deviation of the genes' fold-changes
    community: np.ndarray            # (leaves,) the community with the strongest evidence among those that hold the leaf; -1 if none of its cells is called
    communities: pd.DataFrame        # one row for each of these communities, and for those that genes are named for
    holds: np.ndarray                # (rows of communities, leaves) which leaves they are made of
    genes: pd.DataFrame              # one row for every gene that could be tested, for the community where it most probably changed; more if it changed in others apart from that one
    sets: int                        # number of reference sets


@dataclass
class Look:
    """What was found about the study with the cells and counts of one look. Of every community: the log evidence for a change (lbf) and its size; of every leaf: p, the share of reference
    sets in which some leaf is at least as surely changed (family-wise); the doubt, which is the probability that nothing changed there; and the size to be expected. The last two are
    averaged over all resolutions of the hierarchy."""
    states: States
    parent: np.ndarray
    lbf: np.ndarray
    size: np.ndarray
    p: np.ndarray
    doubt: np.ndarray
    expected: np.ndarray
    connected: np.ndarray | None = None      # of every community: False if its two parts have no cell in common, so that it is none
    nodes: np.ndarray | None = None      # if there are leaves without cells: of every community here, which node of the whole hierarchy it is

    def __post_init__(self):
        if self.connected is None:
            self.connected = np.ones(len(self.lbf), dtype=bool)


def without_empty(merges: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The hierarchy of the leaves that have cells. A leaf without any tells nothing, and what it is joined with is the same community before and after. Returned are the merges; of every
    community left the node that it is in the whole hierarchy, leaves first; and of every node of the whole hierarchy the community of the same cells, -1 if there are none."""
    M, some = len(cells), np.flatnonzero(cells)
    nodes, left, is_now = some.tolist(), [], np.full(M + len(merges), -1, dtype=np.int64)
    is_now[some] = np.arange(len(some))
    for t, (a, b) in enumerate(merges, start=M):
        a, b = int(is_now[a]), int(is_now[b])
        if min(a, b) < 0:
            is_now[t] = max(a, b)
        else:
            is_now[t] = len(nodes)
            nodes.append(t)
            left.append((a, b))
    return np.array(left, dtype=np.int64).reshape(-1, 2), np.array(nodes, dtype=np.int64), is_now


class StateTest:
    """Which populations changed their expression with column target of the design X (samples x columns), and which genes did. counts: cells x genes, donor: sample of every cell; both only
    to put the samples in an order. Cells are looked at once, or several times if molecules have to be left out at random (fulcrum.depth): then each look has populations of its own."""

    def __init__(self, counts, donor: np.ndarray, X: np.ndarray, target: int | list[int] | tuple[int, ...], strata: np.ndarray | None = None, sample_blocks: np.ndarray | None = None, alpha: float = 0.05, seed: int = 0, looks: int = 1):
        donor = np.asarray(donor)
        t_cols = [int(target)] if isinstance(target, (int, np.integer)) else [int(c) for c in target]
        order_of = lambda donor, n: np.lexsort((np.bincount(donor, totals(counts), n), np.bincount(donor, minlength=n)))
        ord0 = order_of(donor, len(X))
        rank = np.argsort(ord0)
        codes = lambda a: np.unique([rank[np.asarray(a) == v].min() for v in a], return_inverse=True)[1]
        X0 = np.delete(X, t_cols, axis=1)
        if len(t_cols) == 1:
            x = X[:, t_cols[0]].astype(np.float64)
            self.alpha, self.seed, self.per_unit = alpha, seed, math.log2(math.e) / max(float(np.ptp(x)), 1e-300)
            x = x / max(float(np.ptp(x)), 1e-300)
            _const_in = lambda z: np.ptp(x[z > 0]) == 0
        else:
            x_raw = X[:, t_cols].astype(np.float64)
            xc = x_raw - x_raw.mean(axis=0, keepdims=True)
            uc, svc, _ = np.linalg.svd(xc, full_matrices=False)
            rk = int((svc > 1e-10 * max(float(svc[0]) if len(svc) else 0.0, 1e-30)).sum())
            # Canonical GL(q)-invariant orthonormal basis via re-orthogonalized Gram-Schmidt on P[:, d] = U @ U[d] in cell-content order `ord0`
            if rk > 0:
                U = uc[:, :rk]
                cols = []
                for d in ord0:
                    v = U @ U[d]
                    for _ in range(2):
                        for q_v in cols:
                            v = v - float(q_v @ v) * q_v
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-8:
                        cols.append(v / nrm)
                        if len(cols) == rk:
                            break
                Q_can = np.column_stack(cols) if len(cols) == rk else U
                x = Q_can * math.sqrt(len(x_raw) / 4.0)
            else:
                x = np.zeros((len(x_raw), 0), dtype=np.float64)
            self.alpha, self.seed, self.per_unit = alpha, seed, math.log2(math.e)
            _const_in = lambda z: np.all(np.ptp(x[z > 0], axis=0) <= 1e-10)
        stratum, of_sample = np.zeros(len(x)) if strata is None else codes(strata), np.arange(len(x))
        if sample_blocks is not None:
            block = codes(sample_blocks)
            Z = (block == np.arange(block.max() + 1)[:, None]).astype(np.float64)
            if all(_const_in(z) for z in Z):
                stratum = stratum[Z.argmax(axis=1)] if all(np.ptp(stratum[z > 0]) == 0 for z in Z) else np.zeros(len(Z))
                Z /= Z.sum(axis=1, keepdims=True)
                of_sample, x, X0 = block, Z @ x, Z @ X0
            else:
                X0, stratum = np.column_stack([X0, Z.T]), block
        donor = of_sample[donor]
        order = order_of(donor, len(x))
        self.donor, self.x, self.X0 = np.argsort(order)[of_sample], x[order], X0[order]
        self._stratum_ord, self._looks = stratum[order], looks
        self.references = [References(self.x, self._stratum_ord, alpha, np.random.default_rng([seed, look]), looks) for look in range(looks)]
        if self.references[0].few:
            warnings.warn("The labels can be dealt out in fewer than 1 / alpha different ways, too few for a test by relabelling: the test of expression is calibrated by random orthogonal "
                          "rotations of what the design leaves of the donors, which takes donors to be alike and their differences to be normally distributed.", UserWarning, stacklevel=3)

    def look(self, counts, leaf: np.ndarray, qm, number: int = 0, stays=slice(None), threads: int | None = None) -> Look:
        """leaf: of every cell of counts, the hierarchy of the leaves: that of qm."""
        M, merges, parent, stop = len(qm.leaf_masses), np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.int64), None
        connected, nodes, whole, leaf = None, None, qm.tree.merges if M > 1 else merges, np.asarray(leaf)
        cells = np.bincount(leaf, minlength=M)
        if M > 1 and not cells.all():
            whole, nodes, is_now = without_empty(whole, cells)
            leaf, M = is_now[leaf], len(whole) + 1
        if M > 1:
            merges = whole
            parent, stop = stopping_prior(merges)
            # Zero-overlap island disconnection: never stop/pool state evidence across spectrally disconnected islands (G[A, B].sum() == 0)!
            G_ov = getattr(qm.tree, "overlap", None)
            if nodes is not None and G_ov is not None and G_ov.shape == (len(cells), len(cells)):
                G_ov = G_ov[np.ix_(nodes[:M], nodes[:M])]
            if G_ov is not None and G_ov.shape == (M, M):
                connected = np.ones(len(stop), dtype=bool)
                members = [[i] for i in range(M)]
                for t_i, (a, b) in enumerate(merges, start=M):
                    ma, mb = members[int(a)], members[int(b)]
                    if float(G_ov[np.ix_(ma, mb)].sum()) <= 0.0:
                        if t_i < len(stop):
                            stop[t_i] = 0.0
                            connected[t_i] = False
                    members.append(ma + mb)
        states = States(in_rows(counts), self.donor[np.asarray(qm.donor_codes)], leaf, merges, self.X0, self.x, self.references[number], _cpu_worker_budget() if threads is None else _cpu_worker_budget(threads), stays=stays)
        T, size = states.statistics()
        lbf = evidence(T, merges)
        if connected is not None:
            lbf[:, ~connected] = 0.0
        if M == 1:                                                   # one population
            doubt = expit(-lbf)
            expected, as_it = size * (1 - doubt), doubt
        else:
            power = np.broadcast_to(shared_noise(merges, stop, lbf), (len(lbf), M - 1))
            expected, doubt, as_it = resolution_posterior(merges, parent, stop, power, lbf, np.broadcast_to(size, lbf.shape), lone_share(M))
        p = np.max([(1 + np.sum(d[1:].min(axis=1)[:, None] <= doubt[0] * (1 + 1e-9), axis=0)) / len(d) for d in (doubt, as_it)], axis=0)
        doubt, expected = doubt[0], expected[0]
        if nodes is not None:                                        # a leaf without cells is no evidence, and is told what is found about the cells that it is joined with
            up, at, now = np.arange(len(is_now)), np.arange(len(cells)), is_now[:len(cells)]
            up[qm.tree.merges] = np.arange(len(cells), len(is_now))[:, None]
            while (is_now[at] < 0).any():
                at = np.where(is_now[at] < 0, up[at], at)
            first, count = states.first[is_now[at]][:, None], states.count[is_now[at]][:, None]
            weight = ((states.first[:M] >= first) & (states.first[:M] < first + count)) * cells[nodes[:M]]
            doubt, expected = (np.where(now < 0, weight @ v / weight.sum(axis=1), v[now]) for v in (doubt, expected))
            p = np.where(now < 0, 1.0, p[now])
        return Look(states, parent, lbf[0], size, p, doubt, expected, connected, nodes)

    def result(self, look: Look, qm, p: np.ndarray) -> StateChanges:
        """What is reported of a look with the leaves of qm. p: of every cell."""
        states, lbf, leaf, called = look.states, look.lbf, qm.cell_leaf_hard, p <= self.alpha
        M, nodes = len(states.merges) + 1, np.arange(len(lbf)) if look.nodes is None else look.nodes
        if look.nodes is not None:
            leaf = np.searchsorted(nodes[:M], leaf)
        def best(rank):                                              # from the top down: the best community at or above every node
            rank = np.where(look.connected, rank, -np.inf)
            at = np.arange(len(lbf))
            for v in range(len(look.parent) - 1, -1, -1):
                above = at[look.parent[v]] if look.parent[v] < len(look.parent) else v
                at[v] = above if rank[above] > rank[v] else v
            return at
        cells, hits, strongest = np.bincount(leaf, minlength=M), np.bincount(leaf[called], minlength=M), best(lbf)
        inside = lambda v: (states.first[:M] >= states.first[v]) & (states.first[:M] < states.first[v] + states.count[v])
        genes = self.genes(look, np.array([hits[inside(v)].any() for v in range(len(lbf))]), np.unique(strongest[:M][hits > 0]))
        named = np.bincount(genes["community"].to_numpy()[genes["fdr"].to_numpy() <= self.alpha], minlength=len(lbf))
        community = np.where(hits > 0, best(np.argsort(np.lexsort((lbf, named))))[:M], -1)
        found = [int(v) for v in np.unique(np.concatenate([community[community >= 0], genes["community"].to_numpy()]))]
        within = [inside(v) for v in found]
        table = pd.DataFrame({
            "community": np.array(found, dtype=np.int64),
            "n_leaves": np.array([int(w.sum()) for w in within], dtype=np.int64),
            "n_cells": np.array([int(cells[w].sum()) for w in within], dtype=np.int64),
            "n_cells_called": np.array([int(hits[w].sum()) for w in within], dtype=np.int64),
            "evidence": np.array([float(lbf[v]) for v in found]),
            "p": np.array([float(p[called & w[leaf]].min()) for w in within]),
            "size": np.array([float(look.size[v]) * self.per_unit for v in found]),
            "n_genes": np.array([int(((genes["community"] == v) & (genes["fdr"] <= self.alpha)).sum()) for v in found], dtype=np.int64),
        })
        holds = np.reshape(within, (len(found), M)).astype(bool)
        if look.nodes is not None:                                   # communities by their numbers in the whole hierarchy
            table["community"], genes["community"] = (nodes[a["community"].to_numpy()] for a in (table, genes))
            every = np.full(len(look.p), -1), np.zeros((len(found), len(look.p)), dtype=bool)
            every[0][nodes[:M]], every[1][:, nodes[:M]] = np.where(community < 0, -1, nodes[community]), holds
            community, holds = every
        return StateChanges(look.p, look.doubt, look.expected * self.per_unit, community, table, holds, genes, states.sets)

    def genes(self, look: Look, called: np.ndarray, strongest: np.ndarray) -> pd.DataFrame:
        """Which genes changed, and where. A gene changed in one community or in none; how many did in each is read from all genes, so nothing is paid for looking at many communities if only
        one has changed. A gene has odds to have changed, the sum over the communities of their share of the genes times the likelihood ratio of the gene there. It is named for the community
        that gives the largest part, and judged by the genes that the reference sets would name for the same one, so that each has a false discovery rate of its own. called: communities that
        hold a called cell; strongest: those with the strongest evidence for any of them."""
        states, G, M = look.states, look.states.X.shape[1], len(look.states.merges) + 1
        prior = lone_share(M)[0] if M > 1 else 0.5
        # Rather changed than not. With up to four leaves the prior is above one half: evidence of nothing, or against a change, is not enough then, either
        nodes = np.union1d(np.flatnonzero(called & look.connected & (look.lbf > max(math.log(1 / prior - 1), 0.0))), strongest).astype(np.int64)
        lfc, alone, tested = (np.zeros((len(nodes), G), dtype=a) for a in (np.float32, np.float32, bool))

        empty_df = pd.DataFrame({
            "community": np.empty(0, dtype=np.int64),
            "gene": np.empty(0, dtype=np.int64),
            "lfc": np.empty(0, dtype=np.float64),
            "evidence": np.empty(0, dtype=np.float64),
            "fdr": np.empty(0, dtype=np.float64),
        })
        if not len(nodes):
            return empty_df
        gene_refs = (
            References(self.x, self._stratum_ord, self.alpha, np.random.default_rng([self.seed, getattr(self, "_looks", 1)]), looks=1)
            if getattr(self, "_looks", 1) > 1
            else states.references
        )
        gene_sets = len(gene_refs.numbers)

        q_mult = 2 if states.x.ndim == 1 else 4 * int(states.x.shape[1])
        can_cache_tables = len(nodes) * len(states.x) * (G + q_mult * (1 + gene_sets)) * 4 <= 256 * 1024 * 1024
        cached_by_node: dict[int, Table] = {}
        cache_lock = threading.Lock()

        def results(which, every, most=None):
            """Of these communities: their genes, and the likelihood ratios of them."""
            if every and can_cache_tables and cached_by_node:
                keep_v = set(int(nodes[int(i)]) for i in np.asarray(which).tolist())
                for dead_v in list(cached_by_node.keys()):
                    if dead_v not in keep_v:
                        cached_by_node.pop(dead_v, None)
                with worker_pool(min(states.threads, max(most or 1, 1)), blas_threads=min(16, max(1, states.threads // max(most or 1, 1)))) as pool:
                    def _from_cache(idx_i):
                        v_node = int(nodes[int(idx_i)])
                        t = cached_by_node.pop(v_node, None)
                        if t is None or not t.sets:
                            return int(idx_i), np.zeros(0, dtype=np.int64), None, None
                        return int(idx_i), t.genes, *t.likelihood(True)
                    for r in bounded_map(pool, max(most or 1, 1), _from_cache, np.asarray(which).tolist()):
                        if r[3] is not None:
                            yield r
                return
            number = dict(zip(nodes[which].tolist(), np.asarray(which).tolist()))

            def judged(v, C):
                t = states.table(v, C, gene_refs)
                idx_i = number[v]
                if not every and can_cache_tables and t.sets:
                    with cache_lock:
                        cached_by_node[int(v)] = t
                return idx_i, t.genes, *(t.likelihood(every) if t.sets else (None, None))
            yield from (r for r in states.each(nodes[which], judged, most) if r[3] is not None)

        for i, g, b, s in results(np.arange(len(nodes)), False):
            lfc[i, g], alone[i, g], tested[i, g] = b, s[0], True
        ok_nodes = np.flatnonzero(tested.any(axis=1))
        some = np.flatnonzero(tested.any(axis=0))
        if not len(ok_nodes) or not len(some):
            return empty_df
        nodes, lfc, alone, tested = nodes[ok_nodes], lfc[ok_nodes], alone[ok_nodes], tested[ok_nodes]
        share = shares(alone[:, some])
        if float(share.max()) <= 0.0:
            return empty_df
        keep = np.flatnonzero((share * len(some) >= 1) | (share == share.max()))                      # one gene at least is expected to have changed there
        some = some[tested[keep][:, some].any(axis=0)]
        if not len(some):
            return empty_df
        share = share[keep].astype(np.float32)
        pos = {int(idx): k for k, idx in enumerate(keep)}
        odds, best, at = (np.zeros((1 + gene_sets, len(some)), dtype=a) for a in (np.float32, np.float32, np.int16))
        # Memory-budget concurrent every=True contrast tensors (~256 MB cap -> parallel on medium cohorts, bounded on 1.26M!)
        _live_g = max(1, min(states.threads, (256 * 1024 * 1024) // max((1 + gene_sets) * len(some) * 4, 1)))
        for i, g, _, s in results(keep, True, _live_g):
            k = pos[int(i)]
            part, j = share[k] * np.exp(np.minimum(s, 60)), np.searchsorted(some, g)
            odds += share[k]
            odds[:, j] += part - share[k]
            higher = part > best[:, j]
            best[:, j], at[:, j] = np.where(higher, part, best[:, j]), np.where(higher, k, at[:, j])
        own = np.where(tested[keep][:, some], share[:, None] * np.exp(np.minimum(alone[keep][:, some], 60)), 0)
        begin, end, rows = states.first[nodes[keep]], (states.first + states.count)[nodes[keep]], []
        for k in range(len(keep)):
            mine, null = np.flatnonzero(at[0] == k), np.sort(odds[1:][at[1:] == k])
            mine = mine[np.argsort(-odds[0, mine], kind="stable")]
            false = (len(null) - np.searchsorted(null, odds[0, mine]) + 1) / gene_sets
            q = np.minimum(np.minimum.accumulate((false / np.arange(1, len(mine) + 1))[::-1])[::-1], 1.0)
            surely = lambda score: np.log(np.maximum(score, 1e-300)) - math.log(max(1.0 - float(share.sum()), 1.0 / len(some)))
            q[surely(odds[0, mine]) <= 0] = 1.0                      # rather unchanged than changed: not called, however few reference sets come as far
            # genes that changed here, too, and more surely in another community apart from this one
            meets = (begin < end[k]) & (begin[k] < end)
            more = np.flatnonzero((at[0] != k) & (own[k] >= odds[0, mine[q <= self.alpha]].min(initial=np.inf)) & ~(own[meets] > own[k]).any(axis=0))
            g, score = np.concatenate([mine, more]), np.concatenate([odds[0, mine], own[k, more]])
            if not len(g):
                continue
            table = {"community": nodes[keep[k]], "gene": some[g], "lfc": lfc[keep[k], some[g]] * self.per_unit,
                     "evidence": surely(score),
                     "fdr": np.concatenate([q, q[np.searchsorted(-odds[0, mine], -own[k, more])]])}
            rows.append(pd.DataFrame(table).sort_values("evidence", ascending=False, kind="stable"))
        return pd.concat(rows, ignore_index=True) if rows else empty_df
