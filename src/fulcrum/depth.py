"""Both sides of a contrast at the same sequencing depth, in the counts and in the embedding that was made from them, and with the same numbers of cells.

A cell that is sequenced more deeply lies elsewhere in an embedding. If the donors on one side of a contrast are sequenced more deeply than those on the other, cells of one and the same
state lie in different places, and in one place lie cells of different states: that looks like a change of abundance and like a change of expression, and is neither. So both questions
are asked at equal depth. The deeper side leaves molecules out at random, and its cells are put where they would lie had they been sequenced like that. How the embedding answers to
the counts is learnt from the cells themselves: by the linear map from log counts to coordinates that predicts left-out cells best. The axes of an embedding are fitted to the noise of
the cells that they were learnt from, but not to the noise that leaving molecules out makes; that is made up for, or these cells would lie closer together than the others.

In the same way both sides get the same numbers of cells per donor: populations are made from the cells there are, so they fit donors with many cells better than those with few.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.special import ndtri

from .glmm import nuisance_basis
from .quantize import worker_pool

PIECES, LEAST = 2 ** 6, 2 ** 20   # pieces of work, and entries in one at least: run time and memory only
ENOUGH = 2 ** 16                 # cells from which the map is learnt, several times as many as there are genes: run time only
FEW = 2 ** 13                    # cells by which the scale of the logarithm is found: run time only
FINE = 2 ** 8                    # points of the curve from which it is read how much axes are fitted to noise: accuracy only
MANY = 2 ** 6                    # molecules from which on a binomial law is read from an expansion: accuracy only
TOGETHER = 2 ** 12               # cells at a time: run time and memory only
ROUNDS = 30                      # at most, to find how much is left out, or how depth enters the embedding: accuracy only
SHALLOW = 1.0                    # percentile of the depths of the cells at which it is asked of what kind they are


def totals(X, of=lambda x: x) -> np.ndarray:
    """Counts per cell (X.sum would first convert a copy of all counts), or the sums of something else made of them."""
    out, some = np.zeros(X.shape[0]), np.diff(X.indptr) > 0
    if some.any():
        out[some] = np.add.reduceat(of(X.data), X.indptr[:-1][some], dtype=np.float64)
    return out


def wealth(X) -> np.ndarray:
    """Counts and genes of every cell: what cells are filtered by."""
    return np.stack([totals(X), totals(X, lambda x: (x > 0).astype(np.float32))])


def mixed(z: np.ndarray) -> np.ndarray:
    """A 64-bit number for every 64-bit number, such that neighbours have nothing in common (the last step of splitmix64, Steele et al. 2014)."""
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def lots(X, threads: int) -> tuple[np.ndarray, np.ndarray]:
    """A number for every cell and every gene, made from the counts alone: for cells from the counts they hold, for genes from the cells they are in, and again for cells from their genes
    (whole numbers modulo 2^64, so in any order the same). What is drawn at random by them (anew, uniform) belongs to a molecule, not to a place in the table: nothing hangs on the order of
    the cells or of the genes."""
    edge = np.unique(np.linspace(0, X.shape[0], X.shape[0] // TOGETHER + 2).astype(np.int64))

    def part(k, of=lambda x: x):
        i, j = edge[k], edge[k + 1]
        a, b = X.indptr[i], X.indptr[j]
        return sp.csr_matrix((of(X.data[a:b].astype(np.uint64)), X.indices[a:b], X.indptr[i:j + 1] - a), shape=(j - i, X.shape[1]))
    with worker_pool(threads) as pool:
        every_part = lambda f: list(pool.map(f, range(len(edge) - 1)))
        cells = every_part(lambda k: mixed(part(k, mixed) @ np.ones(X.shape[1], dtype=np.uint64)))
        genes = mixed(sum(every_part(lambda k: part(k).T @ cells[k])))
        return np.concatenate(every_part(lambda k: mixed(part(k) @ genes))), genes


def anew(cells: np.ndarray, seed: int, draw: int = 0) -> np.ndarray:
    """Other numbers for the cells for every seed and every draw."""
    return mixed(mixed(cells + np.uint64(int(seed) % 2 ** 64)) + np.uint64(draw))


def uniform(cell: np.ndarray, gene: np.ndarray) -> np.ndarray:
    """A number between 0 and 1 from that of a cell and that of a gene."""
    return (mixed(cell + gene) >> np.uint64(11)) * 2.0 ** -53 + 2.0 ** -54


def kept(x: np.ndarray, p: np.ndarray, u: np.ndarray) -> np.ndarray:
    """How many of x molecules are kept if every one is with probability p: the quantile of the binomial law at u."""
    n, most = x.astype(np.float64), p > 0.5
    r, u = np.where(most, 1 - p, p), np.where(most, 1 - u, u)        # of the rarer kind, kept or left out, there are so many:
    out, many = np.zeros(len(n)), n * r > MANY / 2
    a, b, z = n[many], r[many], ndtri(u[many])
    out[many] = np.clip(np.rint(a * b + z * np.sqrt(a * b * (1 - b)) + (1 - 2 * b) * (z * z - 1) / 6), 0, a)       # Cornish and Fisher
    at = np.flatnonzero(~many)
    n, r, u, k = n[at], r[at], u[at], 0
    term = (1 - r) ** n
    while len(go := np.flatnonzero((u > term) & (k < n))):
        k += 1
        at, n, r, u, term = at[go], n[go], r[go], u[go] - term[go], term[go]
        term = term * (n - k + 1) / k * r / (1 - r)
        out[at] = k
    return np.where(most, x - out, out).astype(x.dtype)


def alike(size: np.ndarray, x: np.ndarray, X0: np.ndarray) -> np.ndarray:
    """The sizes (cells, depth) of the donors after all arms/axes of the contrast x (1-DOF or multi-DOF q >= 1) have been brought to the same distribution, as far as they differ by more than chance.

    For q = 1, couples the two sides quantile by quantile with James-Stein shrinkage 1 - 1/F. For q >= 2, projects log-size onto the GL(q)-invariant orthogonal contrast subspace Q_t and applies
    the identical quantile coupling along the leading depth-contrast axis (up to q_eff passes until F <= 1), reducing identically to the 1-DOF formula when q = 1."""
    cur = np.asarray(size, dtype=np.float64).copy()
    if len(cur) < 2:
        return cur
    U, _ = nuisance_basis(X0, rtol=1e-10)
    Xa = np.asarray(x, dtype=np.float64)
    if Xa.ndim == 1:
        Xt_p = (Xa - U @ (U.T @ Xa))[:, None]
        q_in = 1
    else:
        Xt_p = Xa - U @ (U.T @ Xa)
        q_in = Xt_p.shape[1]
    if q_in == 1:
        side = Xt_p[:, 0]
        y = np.log(cur)
        y = y - U @ (U.T @ y)
        order = np.argsort(cur, kind="stable")
        up, down = (order[a * side[order] > 1e-12 * max(float(np.abs(Xa).max()), 1e-300)] for a in (1.0, -1.0))
        along, df = float(side @ y) ** 2 / max(float(side @ side), 1e-300), len(cur) - U.shape[1] - 1
        beyond = 1.0 - max(float(y @ y) - along, 0.0) / max(df * along, 1e-300) if df > 0 else 0.0
        if beyond <= 0 or len(up) == 0 or len(down) == 0:
            return cur
        a, b = (np.cumsum(np.abs(side[i])) for i in (up, down))
        a, b = np.round(a / a[-1], 12), np.round(b / b[-1], 12)
        q = np.union1d(a, b)
        length = np.diff(np.r_[0.0, q])
        i, j = (np.minimum(np.searchsorted(c, q - length / 2), len(c) - 1) for c in (a, b))
        inverse, out = length / np.minimum(cur[up[i]], cur[down[j]]), cur.copy()
        for donors, at in ((up, i), (down, j)):
            out[donors] = np.bincount(at, length, len(donors)) / np.maximum(np.bincount(at, inverse, len(donors)), 1e-300)
        return cur * np.round(out / cur, 12) ** beyond

    col_scale = np.maximum(np.max(np.abs(Xa), axis=0), 1e-300)
    Xa_s = Xa / col_scale[None, :]
    Xt_ps = Xa_s - U @ (U.T @ Xa_s)
    Qt, _ = nuisance_basis(Xt_ps, rtol=1e-10)
    q_eff = Qt.shape[1]
    df = len(cur) - U.shape[1] - q_eff
    if q_eff == 0 or df <= 0:
        return cur
    for _ in range(q_eff):
        y = np.log(cur)
        y = y - U @ (U.T @ y)
        side = Qt @ (Qt.T @ y)
        along = float(side @ side)
        beyond = 1.0 - (q_eff * max(float(y @ y) - along, 0.0)) / max(df * along, 1e-300)
        if beyond <= 0:
            break
        scale_s = max(float(np.abs(side).max()), 1e-300)
        order = np.argsort(cur, kind="stable")
        up, down = (order[a * side[order] > 1e-12 * scale_s] for a in (1.0, -1.0))
        if len(up) == 0 or len(down) == 0:
            break
        a, b = (np.cumsum(np.abs(side[i])) for i in (up, down))
        a, b = np.round(a / a[-1], 12), np.round(b / b[-1], 12)
        q = np.union1d(a, b)
        length = np.diff(np.r_[0.0, q])
        i, j = (np.minimum(np.searchsorted(c, q - length / 2), len(c) - 1) for c in (a, b))
        inverse, out = length / np.minimum(cur[up[i]], cur[down[j]]), cur.copy()
        for donors, at in ((up, i), (down, j)):
            out[donors] = np.bincount(at, length, len(donors)) / np.maximum(np.bincount(at, inverse, len(donors)), 1e-300)
        nxt = cur * np.round(out / cur, 12) ** beyond
        if float(np.max(np.abs(nxt - cur) / np.maximum(cur, 1e-300))) < 1e-6:
            cur = nxt
            break
        cur = nxt
    return cur


def within_blocks(x: np.ndarray, X0: np.ndarray, blocks: np.ndarray | None) -> np.ndarray:
    """The nuisance design of a contrast between samples of which some belong together: if a block has samples of both sides, what its samples have in common is nuisance, too, or sides that
    differ in every block would not seem to differ beside blocks that differ more."""
    if blocks is None:
        return X0
    Xa = np.asarray(x, dtype=np.float64)
    if Xa.ndim == 1:
        Xa = Xa[:, None]
    member = (np.asarray(blocks)[:, None] == np.unique(blocks)).astype(np.float64)
    return X0 if all(np.all(np.ptp(Xa[m > 0], axis=0) == 0) for m in member.T) else np.column_stack([X0, member])


def donor_effect(y: np.ndarray, donor: np.ndarray, kind: np.ndarray, D: int, M: int) -> np.ndarray:
    """a of y = a[donor] + b[kind] over the cells, least squares, mean 0."""
    n = np.bincount(donor.astype(np.int64) * M + kind, minlength=D * M).reshape(D, M).astype(np.float64)
    share = n / np.maximum(n.sum(axis=0), 1.0)
    a = np.linalg.lstsq(np.diag(n.sum(axis=1)) - share @ n.T, np.bincount(donor, y, D) - share @ np.bincount(kind, y, M), rcond=1e-10)[0]
    return a - a.mean()


def means(A: np.ndarray, group: np.ndarray, groups: int, weight: np.ndarray | None = None) -> np.ndarray:
    """Mean of the rows of A in every group."""
    weight = np.ones(len(group), dtype=A.dtype) if weight is None else weight.astype(A.dtype)
    return np.asarray(sp.csr_matrix((weight, (group, np.arange(len(group)))), shape=(groups, len(group))) @ A) / np.maximum(np.bincount(group, weight, groups), 1)[:, None].astype(A.dtype)


class Logs:
    """H = log(1 + scale x / depth) of counts X, cells x genes, CSR: products with it, without storing it. With a power, H = depth^power (log(1 + scale x / depth) - centre): places may spread the
    more, the more deeply a cell was sequenced, as Pearson's residuals do (power 1/2 for all but the highest genes) and counts that were not normalised. centre: the mean of every gene."""

    def __init__(self, X, scale: float, threads: int, keep: bool = False, power: float = 0.0, centre: np.ndarray | None = None):
        self.X, self.depth, self.scale, self.threads, self.kept = X, np.maximum(totals(X), 1.0), scale, threads, {} if keep else None
        edge = np.searchsorted(X.indptr, np.linspace(0, X.indptr[-1], int(np.clip(X.indptr[-1] // LEAST, 1, PIECES)) + 1))
        edge[0], edge[-1] = 0, X.shape[0]
        self.pieces = [(int(i), int(j)) for i, j in zip(edge[:-1], edge[1:]) if j > i]
        self.power, self.lift = power, self.depth ** power
        if power:
            self.centre = np.sum(self.over(lambda k: np.asarray(self.piece(k).sum(axis=0)).ravel()), axis=0) / self.lift.sum() if centre is None else centre

    def rows(self, i: int, j: int, data: np.ndarray | None = None, depth: np.ndarray | None = None):
        """H of cells i to j, or of the same cells with other counts; the genes not centred."""
        a, b, n, depth = self.X.indptr[i], self.X.indptr[j], np.diff(self.X.indptr[i:j + 1]), self.depth[i:j] if depth is None else depth
        h = np.repeat((self.scale / depth).astype(np.float32), n)
        h *= self.X.data[a:b] if data is None else data
        np.log1p(h, out=h)
        if self.power:
            h *= np.repeat((depth ** self.power).astype(np.float32), n)
        return sp.csr_matrix((h, self.X.indices[a:b], self.X.indptr[i:j + 1] - a), shape=(j - i, self.X.shape[1]))

    def over(self, work) -> list:
        with worker_pool(self.threads) as pool:
            return list(pool.map(work, range(len(self.pieces))))

    def piece(self, k: int):
        """H of piece k: made anew every time, or once and kept (few cells, many products)."""
        if self.kept is None:
            return self.rows(*self.pieces[k])
        if k not in self.kept:
            self.kept[k] = self.rows(*self.pieces[k])
        return self.kept[k]

    def times(self, B: np.ndarray) -> np.ndarray:
        """H B"""
        out = np.empty((self.X.shape[0], B.shape[1]), dtype=B.dtype)

        def one(k):
            i, j = self.pieces[k]
            out[i:j] = self.piece(k) @ B
        self.over(one)
        return out - np.outer(self.lift, self.centre @ B).astype(out.dtype) if self.power else out

    def back(self, R: np.ndarray) -> np.ndarray:
        """H'R"""
        out = np.zeros((self.X.shape[1], R.shape[1]), dtype=R.dtype)
        with worker_pool(self.threads) as pool:
            for part in pool.map(lambda k: self.piece(k).T @ R[slice(*self.pieces[k])], range(len(self.pieces))):
                out += part
        return out - np.outer(self.centre, self.lift @ R).astype(out.dtype) if self.power else out

    def with_fewer(self, share: np.ndarray, cells: np.ndarray, genes: np.ndarray, B: np.ndarray | None = None, weight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Every molecule of cell c kept with probability share[c], at random by the numbers of cells and genes. The counts x' that remain; by how much the cell moves, (H' - H) B; and
        its noise, summed over the genes with these weights: what H and H' have in common, and that of H' (0 for cells that keep all). A count x is Poisson, so its logarithm has
        noise of variance x d(x)^2, d(x) = h(x) - h(x - 1) what its last molecule adds; and of x' molecules that are in both x' d(x) d'(x') is in common. Without B: the counts alone."""
        counts, step, noise = self.X.data.copy(), None if B is None else np.zeros((self.X.shape[0], B.shape[1])), np.zeros((self.X.shape[0], 2))

        def one(k):
            i, j = self.pieces[k]
            a, b = self.X.indptr[i], self.X.indptr[j]
            cell = np.repeat(np.arange(i, j), np.diff(self.X.indptr[i:j + 1]))
            cut = np.flatnonzero(share[cell] < 1)
            if len(cut) == 0:
                return
            data, at, gene = counts[a:b], cell[cut], self.X.indices[a:b][cut]
            data[cut] = kept(data[cut], share[at], uniform(cells[at], genes[gene]))
            if B is None:
                return
            depth = np.maximum(np.bincount(cell - i, data, j - i), 1.0)
            change = self.rows(i, j, data, depth)
            change.data -= self.rows(i, j).data
            step[i:j], lift = change @ B, depth ** self.power
            if self.power:
                step[i:j] -= np.outer(lift - self.lift[i:j], self.centre @ B)
            last = lambda x, add: np.log1p(add / (1 + add * (x - 1)))
            new = np.where(data[cut] > 0, last(np.maximum(data[cut], 1), (self.scale / depth)[at - i]), 0.0) * lift[at - i]
            orig = self.X.data[a:b][cut]
            old_step = np.where(orig > 0, last(np.maximum(orig, 1), (self.scale / self.depth)[at]), 0.0) * self.lift[at]
            for q, old in enumerate((old_step, new)):
                noise[i:j, q] = np.bincount(at - i, weight[gene] * data[cut] * old * new, j - i)
        self.over(one)
        return counts, step, noise

    def noise(self, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The noise of H, summed over the genes with these weights for every cell, and over the cells for every gene."""
        out = np.zeros(self.X.shape[0])

        def one(k):
            i, j = self.pieces[k]
            part = self.rows(i, j)
            x, add = self.X.data[self.X.indptr[i]:self.X.indptr[j]].astype(np.float64), np.repeat(self.scale / self.depth[i:j], np.diff(part.indptr))
            part.data = np.where(x > 0, x * np.square(np.log1p(add / (1 + add * (np.maximum(x, 1.0) - 1.0))) * np.repeat(self.lift[i:j], np.diff(part.indptr))), 0.0)
            out[i:j] = part @ weight
            return np.asarray(part.sum(axis=0)).ravel()
        return out, np.sum(self.over(one), axis=0)


def fitted(H: Logs, B: np.ndarray):
    """How much the axes of the embedding H B are fitted to the noise of the very cells that they were learnt from.

    Let S be the sum of h'h over all cells but one, h the row of that cell, and v an axis with eigenvalue s: (S + h'h) v = s v, so v = (s - S)^-1 h' (h v), and the place h v of the
    cell is 1 / (1 - w T) times what it would be on an axis learnt without it, w the noise of the cell, T the diagonal of (s - S)^-1, averaged over the genes with their shares p in the
    noise. For many cells and genes it follows from the noise alone (Silverstein and Bai 1995): T = sum over genes of p / (s - p W), W = sum over cells of w / (1 - w T). The smallest s
    with a solution is the edge of the noise; axes that are noise only have the T of the edge. White noise: 1 / (1 - w T) = 1 + sqrt(genes / cells) there (Marchenko and Pastur 1967).

    B may be any map from the counts. Which weights the genes had in the embedding is told by the covariance of counts and places: for principal components it is B itself, 0 for genes that
    were not used. T counts as far as B is explained like this. Returned: centre and axes of the places, T of every axis, noise of every cell, weights of the genes."""
    Y = H.times(B)
    centre = Y.mean(axis=0)
    Y -= centre
    size, turn = np.linalg.eigh(Y.T @ Y)
    A = H.back(Y) @ np.linalg.pinv(Y.T @ Y, rcond=1e-12, hermitian=True)
    weight = np.maximum((A * B).sum(axis=1), 0.0) / np.maximum(np.square(A).sum(axis=1), 1e-300)
    like = 1 - np.square(B - weight[:, None] * A).sum() / max(np.square(B).sum(), 1e-300)
    w, gene = H.noise(weight)
    p = (gene * weight)[gene * weight > 0]
    if len(p) == 0:                                                  # the counts say nothing about the places
        return centre, turn, np.zeros(len(size)), w, weight
    p /= p.sum()
    T = np.geomspace(1e-4, 1 - 1e-6, FINE) / w.max()
    W = np.array([(w / (1 - w * t)).sum() for t in T])
    low = np.full(FINE, p.max())
    high = low + 1 / (T * W)
    for _ in range(50):
        middle = (low + high) / 2
        above = np.array([(p / (m - p)).sum() for m in middle]) > T * W
        low, high = np.where(above, middle, low), np.where(above, high, middle)
    s = high * W
    edge = int(np.argmin(s)) + 1
    return centre, turn, max(like, 0.0) * np.interp(-size, -s[:edge], T[:edge]), w, weight


def encoder(H: Logs, Z: np.ndarray, donor: np.ndarray, D: int, test: np.ndarray, exact: float, enough: float = 0.95) -> tuple[np.ndarray, float]:
    """B, genes x coordinates, of Z = own mean of the donor + H B, and the share of the left-out cells' places that it explains. Least squares by block conjugate gradients, all
    coordinates at once (O'Leary 1980), until a step takes away less than a twentieth of what is left unexplained in the cells left out (test), or a share is left that does not count
    (exact). In double precision: leaves are made from what comes of it, and they are to be the same whatever the order of the cells under any row permutation."""
    learn = (~test).astype(np.float64)[:, None]
    own = lambda A: A - means(A, donor, D, learn[:, 0])[donor]       # without the mean of the donor
    product = lambda A, C: (A * learn).T @ C
    R, B, left = own(Z.astype(np.float64)), np.zeros((H.X.shape[1], Z.shape[1])), 1.0
    total = float(np.square(R[test]).sum())
    P = H.back(R * learn)
    Q = own(H.times(P))
    while total > 0:
        inverse = np.linalg.pinv(product(Q, Q), rcond=1e-7, hermitian=True)
        step = inverse @ product(Q, R)
        R -= Q @ step
        now = float(np.square(R[test]).sum()) / total
        if now < left:
            B += P @ step
        before, left = left, min(left, now)
        if now > enough * before or now < exact:
            break
        S = H.back(R * learn)
        HS = own(H.times(S))
        turn = inverse @ product(Q, HS)
        P, Q = S - P @ turn, HS - Q @ turn
        size = np.sqrt(np.square(Q).sum(axis=0)).clip(1e-30)
        P /= size
        Q /= size
    return B, 1 - left


def downhill(left, at: float, wide: float, exact: float) -> float:
    """Where left is lowest: downhill in steps of this width; then to the lowest point of the parabola through three points, each time a quarter as far apart, until they differ by less than a
    tenth, or what is left does not count (exact)."""
    known = {}

    def of(k):
        if k not in known:
            known[k] = left(k)
        return known[k]
    while of(at) > exact and of(best := min((at - wide, at + wide), key=of)) < 0.9 * of(at):
        at = best
    while of(at) > exact and max(a := of(at - wide), c := of(at + wide)) > of(at) / 0.9:
        of(at + wide * float(np.clip((a - c) / 2 / max(a - 2 * of(at) + c, 1e-300), -1.0, 1.0)))
        at, wide = min(known, key=known.get), wide / 4
    return at


def best_scale(X, Z: np.ndarray, donor: np.ndarray, D: int, test: np.ndarray, exact: float, threads: int) -> tuple[float, float]:
    """How the counts were transformed when the embedding was made: the scale of the logarithm (10,000 counts per cell, their median, a million, ...), and the power of depth with which places
    spread. With them the counts leave least of the places of left-out cells unexplained. The scale, in steps of a factor of four from the mean depth, is found for three powers: 0 (counts were
    brought to one total), 1/2 (to one level of noise, as Pearson's residuals are) and 1 (they were not changed). From the best of them on power and scale are found in turn, the power to a
    sixteenth, so that it is 0 where there is none. The scale has to be exact: a wrong one puts all cells that leave molecules out a little to one side."""
    A = (Z - means(Z, donor, D)[donor]).astype(np.float64)
    Z = Z @ np.linalg.eigh(A.T @ A)[1][:, -8:]                    # the widest axes tell it as well as all
    start = float(totals(X).sum()) / X.shape[0]
    left = lru_cache(maxsize=None)(lambda k, power: 1 - encoder(Logs(X, start * 4.0 ** k, threads, True, power), Z, donor, D, test, exact, 0.9)[1])
    k, power = min(((downhill(lambda k: left(k, power), 0.0, 1.0, exact), power) for power in (0.0, 0.5, 1.0)), key=lambda at: left(*at))
    for _ in range(ROUNDS):
        before, power = power, round(16 * downhill(lambda p: left(k, p), power, 0.5, exact)) / 16
        if power == before:
            break
        k = downhill(lambda k: left(k, power), k, 1.0, exact)
    return start * 4.0 ** k, power


def nearest(Z: np.ndarray, centre: np.ndarray, together: int = 2 ** 26) -> np.ndarray:
    """The centre next to every row of Z."""
    half, step = np.square(centre).sum(axis=1) / 2, together // len(centre) + 1
    return np.concatenate([np.argmax(Z[i:i + step] @ centre.T - half, axis=1) for i in range(0, len(Z), step)])


def stand_in(Z: np.ndarray, donor: np.ndarray, stays: np.ndarray) -> np.ndarray:
    """For every cell its number among those that stay; for one that goes, that of the nearest of its donor."""
    number, Z = np.cumsum(stays) - 1, Z.astype(np.float64)           # exact: places are whole multiples of a power of two
    for d in np.unique(donor[~stays]):
        here = donor == d
        goes, there = np.flatnonzero(here & ~stays), np.flatnonzero(here & stays)
        number[goes] = number[there[nearest(Z[goes], Z[there])]]
    return number


def at_equal_depth(Z: np.ndarray, X, donor: np.ndarray, leaf: np.ndarray, x: np.ndarray, X0: np.ndarray, seed: int, threads: int):
    """Both sides of the contrast x between donors (nuisance design X0) brought to the same distribution of depth per cell, in the embedding Z and in the counts X (cells x genes, CSR):
    molecules are left out at random, and cells lie where they would lie without them. leaf: population of every cell in Z. A function that gives, for look number 0, 1, ... at the study, each
    time with other molecules left out, all as the seed says: the places of the cells, their counts, and which ones have enough left (the others get none). None if nothing has to be done."""
    N, D, M = len(donor), len(x), int(leaf.max()) + 1
    H = Logs(X, 1.0, threads)
    level = np.log(H.depth)
    order = np.lexsort((np.bincount(donor, H.depth, D), np.bincount(donor, minlength=D)))                  # nothing depends on what the donors are called, not even the last digit
    donor, x, X0 = np.argsort(order)[donor], x[order], X0[order]
    differ = lambda kind: alike(depth := np.exp(donor_effect(level, donor, kind, D, M)), x, X0) / depth      # the share of its molecules that every donor keeps
    if min(differ(leaf).min(), differ(np.zeros_like(leaf)).min()) == 1:              # neither in the same places nor on the whole do the sides differ by more than chance
        return None
    cells, genes = lots(X, threads)
    order, columns = np.lexsort((cells, H.depth)), np.argsort(genes, kind="stable")

    def some(most):
        """Cells of every depth, not more than most, and the tenth of them that is left out to judge by. Cells and genes in an order of their own: whatever their order in the table, all
        sums are the same to the last digit."""
        at = order[np.linspace(0, N - 1, min(N, most)).astype(np.int64)]
        Y = X[at][:, columns]
        Y.sort_indices()
        return Y, Z[at], donor[at], D, np.arange(len(at)) % 10 == 5, 1 / N
    scale, power = best_scale(*some(FEW), threads)
    Y, *of_cells = some(ENOUGH)
    Y = Logs(Y, scale, threads, True, power)
    B, centre = np.empty((X.shape[1], Z.shape[1])), np.zeros(X.shape[1])
    B[columns] = encoder(Y, *of_cells)[0]
    if power:
        centre[columns] = Y.centre
    H = Logs(X, scale, threads, power=power, centre=centre)
    mean, turn, T, w, weight = fitted(H, B)
    B = B @ turn
    old = H.times(B)
    code = donor.astype(np.int64) * M + leaf
    n = np.bincount(code, minlength=D * M).reshape(D, M, 1).astype(np.float64)
    of_donors = lambda A: means(A.astype(np.float64), code, D * M).reshape(D, M, -1)
    apart = lambda A, n=n: A - (n * A).sum(axis=0) / np.maximum(n.sum(axis=0), 1)
    left = Z @ turn - old                                            # of the places by the map
    rest, free = apart(of_donors(left)), np.maximum(n - 1, 0.0)
    left -= means(left, code, D * M)[code]
    within = lambda A, own: of_donors((A * own).sum(axis=1)[:, None]) * n / np.maximum(free, 1.0)        # covariance in a donor and leaf; own: less its mean there
    old = old - mean @ turn
    grid = 2.0 ** (np.floor(np.log2(Z.std() or 1.0)) - 16)           # places to five digits: later ones hang on the order in which sums are taken and on the machine, and leaves on any

    counts_of = lambda data: sp.csr_matrix((data, X.indices, X.indptr), shape=X.shape)

    def with_fewer(share, draw):
        """Where the cells lie once every molecule of a cell has been kept with this probability, and the counts that remain."""
        counts, step, noise = H.with_fewer(share, anew(cells, seed, draw), genes, B, weight)
        # An embedding may hide a part of this move: its mean, if donors have been brought together, and its noise, if the places were not made of these counts (but before a part was left out, or
        # of another kind of data). The donors who were sequenced less deeply show it: what is hidden is in what the map leaves of their places. So of the mean and of the noise as much is taken
        # back as makes what is left of the places the same in all donors of a leaf: the slope of what is left now on what the move brings; for noise, of their covariances with the places by the
        # map (to two digits: it is not known better, and is 0 if the places were made of the counts)
        slope = lambda x, y, w: float(np.clip((w * x * y).sum() / max((w * x * x).sum(), 1e-300), 0.0, 1.0))
        by_donor, there = of_donors(step), old + step
        effect, usual = apart(by_donor), by_donor.reshape(D * M, -1)[code]
        gone, hidden = slope(effect, rest, n), round(slope(apart(within(there, step - usual), free), within(there, left), free), 2)
        step -= hidden * (step - usual)
        # the axes of the embedding are fitted to the noise that a cell had, but not to that which leaving molecules out makes: places are those on axes that are fitted to both
        fit = (1 - hidden) * T
        move = (old + step - noise[:, :1] * fit * old) / (1 - np.minimum(noise[:, 1:], w.max()) * fit) - old - gone * usual
        return (np.rint((Z + move @ turn.T) / grid) * grid).astype(np.float32), counts_of(counts)

    # depth of a donor: that of its cells against cells of the same kind in others. Of what kind a cell is may not depend on its depth: it is asked where the cells would lie had all been
    # sequenced as little as the shallowest
    lie, _ = with_fewer(np.minimum(np.percentile(H.depth, SHALLOW) / H.depth, 1.0), 0)
    kind = nearest(lie, means(lie, leaf, M))
    share = differ(kind)
    if share.min() == 1:
        return None

    # There are no cells with next to nothing in them: such cells are filtered out before a study is looked at. So of the cells that have left out molecules those go that would not have passed:
    # that have fewer counts, or fewer genes, than max(min, Gumbel extreme-value tail fence anchored on the SHALLOW and 10*SHALLOW log-percentiles of the donors who keep everything), making the floor immune to isolated near-empty outlier cells. As those that stay are richer than all were, a little more is left out, until the donors have the
    # depth that they are to have. How counts and genes of a cell fade with its share is read from one try, as a power of the share
    keeps, log = share == 1, np.log(share)
    rich, some = wealth(X), wealth(counts_of(H.with_fewer(share[donor], anew(cells, seed), genes)[0]))
    w_keep = rich[:, keeps[donor]]
    q_lo, q_hi = np.percentile(np.log(np.maximum(w_keep, 1.0)), [SHALLOW, 10.0 * SHALLOW], axis=1)
    z_lo, z_hi = float(-ndtri(SHALLOW / 100.0)), float(-ndtri(10.0 * SHALLOW / 100.0))
    z_mode = float(np.sqrt(2.0 * np.log(max(w_keep.shape[1], 2))))
    z_ext = z_mode + 2.0 / z_mode
    fence = np.exp(q_lo - max(z_ext - z_lo, 0.0) / (z_lo - z_hi) * (q_hi - q_lo))
    least = np.maximum(w_keep.min(axis=1), fence)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        fade = np.where(keeps[donor], 0.0, np.log(some / rich) / log[donor])
    effect = lambda log, stays: donor_effect((level + log[donor])[stays], donor[stays], kind[stays], D, M)
    aim = effect(log, np.ones(N, dtype=bool))
    aim -= aim[keeps].mean()
    for _ in range(ROUNDS):
        stays = (rich * np.exp(fade * np.minimum(log, -1e-12)[donor]) > least * (1 - 1e-9)).all(axis=0)
        now = effect(log, stays)
        step = np.where(keeps | (np.bincount(donor[stays], minlength=D) == 0), 0.0, aim - now + now[keeps].mean())
        log = np.minimum(log + step, 0.0)
        if np.abs(step).max() < 1e-3:
            break
    share = np.round(np.exp(log), 9)

    def look(number):
        places, counts = with_fewer(share[donor], number + 1)
        stays = (wealth(counts) >= least).all(axis=0)
        stays |= np.bincount(donor[stays], minlength=D)[donor] == 0  # no donor goes altogether
        counts.data[np.repeat(~stays, np.diff(counts.indptr))] = 0
        return places, counts, stays
    return look


def both_sides_alike(Z: np.ndarray, X, donor: np.ndarray, leaf: np.ndarray, x: np.ndarray, X0: np.ndarray, seed: int, threads: int):
    """Both sides of the contrast brought to the same distributions of depth per cell (at_equal_depth) and of cells per donor. Populations are made from the cells there are, and a donor is
    brought to the others the better, the more cells it has: if one side has fewer, populations fit the donors of the other side better than theirs, and that looks like a change. So cells
    are left out at random, too. A function that gives, for look number 0, 1, ...: the places of the cells that stay, the counts of all, which ones stay, and for every cell the number of the
    one that stands for it, the nearest of its donor. None if nothing has to be done."""
    fewer, D = at_equal_depth(Z, X, donor, leaf, x, X0, seed, threads), len(x)
    order = np.lexsort((np.bincount(donor, totals(X), D), np.bincount(donor, minlength=D)))
    donor, x, X0 = np.argsort(order)[donor], x[order], X0[order]     # what the donors are called does not matter
    crowd = lambda n: np.clip(np.rint(alike(n, x, X0)), 1, n).astype(np.int64)
    n = np.bincount(donor, minlength=D)
    if fewer is None and np.array_equal(crowd(n), n):
        return None
    cells = lots(X, threads)[0]

    def look(number):
        places, counts, stays = (Z, X, np.ones(len(donor), dtype=bool)) if fewer is None else fewer(number)
        at = np.flatnonzero(stays)
        at = at[np.lexsort((mixed(anew(cells[at], seed, number + 1)), donor[at]))]                  # the cells of every donor in a random order
        n = np.bincount(donor[at], minlength=D)
        stays[at[np.arange(len(at)) - np.repeat(np.cumsum(n) - n, n) >= np.repeat(crowd(n), n)]] = False
        return (places, counts, slice(None), slice(None)) if stays.all() else (places[stays], counts, stays, stand_in(places, donor, stays))
    return look
