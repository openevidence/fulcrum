"""Dual-Regime Exchangeable Calibration, Correlated-Noise SURE Witness, and Exact BH."""
from __future__ import annotations
import itertools
import math
import numpy as np
import scipy.sparse as sp
from scipy.stats import norm


def _scale_norm_mat(arr: np.ndarray) -> np.ndarray:
    """Column-wise affine-normalize a 1D or 2D finite array to [0, 1] (ignoring ULP rounding on constant columns)."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        lo = float(np.min(a))
        sp = float(np.max(a)) - lo
        return np.zeros_like(a) if sp <= 1e-12 * max(float(np.max(np.abs(a))), 1.0) else (a - lo) / sp
    out = np.zeros_like(a)
    for j in range(a.shape[1]):
        lo = float(np.min(a[:, j]))
        sp = float(np.max(a[:, j])) - lo
        if sp > 1e-12 * max(float(np.max(np.abs(a[:, j]))), 1.0):
            out[:, j] = (a[:, j] - lo) / sp
    return out


def _quantize_lattice(vals: np.ndarray) -> np.ndarray:
    """Irrational-offset integer lattice quantization after zero-snap (eliminates dyadic 1/2^k and decimal 0.xxxx5 cliffs)."""
    v = np.where(np.abs(vals) <= 1e-9, 0.0, vals)
    return np.where(v == 0.0, 0, np.floor(v * 1e5 + 0.6180339887498949).astype(np.int64))


def _encode_target_rows(x_target: np.ndarray) -> np.ndarray:
    """Encode 1D or 2D target rows into O(q)-invariant integer level codes ordered by first appearance."""
    a = np.asarray(x_target, dtype=np.float64)
    n = len(a)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if a.ndim == 1:
        arr = _scale_norm_mat(a)
        order = np.argsort(arr, kind="stable")
        codes = np.empty(n, dtype=np.int64)
        cur = 0
        codes[order[0]] = 0
        for idx in range(1, n):
            if abs(float(arr[order[idx]]) - float(arr[order[idx - 1]])) > 1e-6:
                cur += 1
            codes[order[idx]] = cur
        _, first_pos = np.unique(codes, return_index=True)
        remap = np.empty(cur + 1, dtype=np.int64)
        remap[codes[np.sort(first_pos)]] = np.arange(len(first_pos), dtype=np.int64)
        return remap[codes]
    ac = a - a.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(ac, axis=1)
    scale = max(float(norms.max()), 1.0)
    tol = 1e-6 * scale
    order = np.argsort(norms, kind="stable")
    codes = np.full(n, -1, dtype=np.int64)
    reps: list[np.ndarray] = []
    rep_norms: list[float] = []
    for pos_i in range(n):
        idx = int(order[pos_i])
        row = ac[idx]
        rn = float(norms[idx])
        found = -1
        for cid in range(len(reps) - 1, -1, -1):
            if rn - rep_norms[cid] > tol:
                break
            if float(np.linalg.norm(row - reps[cid])) <= tol:
                found = cid
                break
        if found < 0:
            found = len(reps)
            reps.append(row)
            rep_norms.append(rn)
        codes[idx] = found
    _, first_pos = np.unique(codes, return_index=True)
    remap = np.empty(len(reps), dtype=np.int64)
    remap[codes[np.sort(first_pos)]] = np.arange(len(first_pos), dtype=np.int64)
    return remap[codes]


def _block_permutation_plan(
    x_target: np.ndarray,
    batch_strata: np.ndarray | None,
    sample_blocks: np.ndarray | None,
) -> tuple[str, list[np.ndarray], np.ndarray]:
    """
    Determine exact exchangeable permutation units respecting optional sample_blocks (e.g. patient_id):
      - No blocks: permute samples within each batch stratum ('sample').
      - Target constant within every block (between-block contrast, e.g. disease with repeated biopsies):
        permute whole blocks within block-level strata ('between_block') if strata are also constant within blocks.
      - Target varies within blocks (within-block contrast, e.g. paired biopsies per patient):
        permute samples strictly within each block ('within_block').
    Returns (mode, unit_groups, blk_inv_or_range).
    """
    D = x_target.shape[0]
    t_codes = _encode_target_rows(x_target)
    if sample_blocks is None:
        if batch_strata is None:
            return "none", [], np.arange(D, dtype=np.int64)
        groups = [np.where(batch_strata == s)[0] for s in np.unique(batch_strata)]
        return "sample", groups, np.arange(D, dtype=np.int64)

    _, blk_inv = np.unique(np.asarray(sample_blocks), return_inverse=True)
    n_blks = int(blk_inv.max()) + 1
    blk_members = [np.where(blk_inv == g)[0] for g in range(n_blks)]
    const_in_blk = all(len(np.unique(t_codes[idx])) == 1 for idx in blk_members)
    if const_in_blk:
        if batch_strata is None:
            return "none", [], blk_inv
        # Check whether batch_strata is constant within every block
        if not all(len(np.unique(batch_strata[idx])) == 1 for idx in blk_members):
            return "none", [], blk_inv
        blk_strata = np.array([int(batch_strata[idx[0]]) for idx in blk_members], dtype=np.int64)
        groups = [np.where(blk_strata == s)[0] for s in np.unique(blk_strata)]
        return "between_block", groups, blk_inv
    else:
        # Target varies within blocks: if batch_strata exists, stratify within (block, stratum)
        if batch_strata is None:
            return "none", [], blk_inv
        keys = [(int(blk_inv[d]), int(batch_strata[d])) for d in range(D)]
        ka = np.empty(D, dtype=object)
        ka[:] = keys
        _, g_inv = np.unique(ka, return_inverse=True)
        groups = [np.where(g_inv == g)[0] for g in range(int(g_inv.max()) + 1)]
        return "within_block", groups, blk_inv



def _canon_subspace_key(U_arr: np.ndarray, groups: list[np.ndarray]) -> tuple:
    """Exact GL(q)-invariant canonical subspace key of stratum-centered col(U_arr), free of dyadic/decimal rounding cliffs."""
    Uc = np.asarray(U_arr, dtype=np.float64).copy()
    if Uc.ndim == 1:
        Uc = Uc[:, None]
    for grp in groups:
        if len(grp) > 0:
            Uc[grp] -= Uc[grp].mean(axis=0, keepdims=True)
    if Uc.shape[0] == 0 or Uc.shape[1] == 0:
        return (0,)
    if Uc.shape[1] == 1:
        u = Uc[:, 0]
        nrm = float(np.linalg.norm(u))
        if nrm <= 1e-12:
            return (0,)
        u = u / nrm
        au = np.abs(u)
        mx = float(au.max())
        piv = int(np.flatnonzero(au >= mx * (1.0 - 1e-7))[0])
        if u[piv] < 0.0:
            u = -u
        return (1, *_quantize_lattice(u).tolist())
    Qp, svp, _ = np.linalg.svd(Uc, full_matrices=False)
    rk = int((svp > 1e-10 * max(float(svp[0]) if len(svp) else 0.0, 1e-30)).sum())
    if rk == 0:
        return (0,)
    Qp = Qp[:, :rk]
    act = np.flatnonzero(np.linalg.norm(Qp, axis=1) > 1e-12)
    if len(act) == 0:
        return (0,)
    Qa = Qp[act]
    if len(act) <= 256:
        P = Qa @ Qa.T
        iu = np.triu_indices(len(act))
        return (rk, *act.tolist(), *_quantize_lattice(P[iu]).tolist())
    R = Qa.copy()
    pivs: list[int] = []
    for _ in range(rk):
        rn = np.linalg.norm(R, axis=1)
        mx = float(rn.max())
        if mx <= 1e-12:
            break
        piv = int(np.flatnonzero(rn >= mx * (1.0 - 1e-7))[0])
        pivs.append(piv)
        v = R[piv] / rn[piv]
        R = R - np.outer(R @ v, v)
    if len(pivs) < rk:
        if not pivs:
            return (0,)
        Qa = Qa[:, :len(pivs)]
    C_can = Qa @ np.linalg.inv(Qa[pivs, :len(pivs)])
    return (len(pivs), *act[pivs].tolist(), *_quantize_lattice(C_can.ravel()).tolist())


def _subspace_sym_order(U_base: np.ndarray, unit_codes: np.ndarray, groups: list[np.ndarray]) -> int:
    """Exact order |G_sym| of profile-preserving row-code permutations leaving stratum-centered col(U_base) invariant."""
    uniq_codes, first_idx = np.unique(unit_codes, return_index=True)
    K = len(uniq_codes)
    if K <= 1 or K > 64:
        return 1
    Uc = np.asarray(U_base, dtype=np.float64).copy()
    if Uc.ndim == 1:
        Uc = Uc[:, None]
    for grp in groups:
        if len(grp) > 0:
            Uc[grp] -= Uc[grp].mean(axis=0, keepdims=True)
    uc_norm = float(np.linalg.norm(Uc))
    if uc_norm <= 1e-12:
        return 1
    Qu, sv, _ = np.linalg.svd(Uc, full_matrices=False)
    rk = int((sv > 1e-10 * float(sv[0])).sum())
    if rk == 0:
        return 1
    Qu = Qu[:, :rk]
    profs = [tuple(int(np.sum(unit_codes[grp] == uc)) for grp in groups) for uc in uniq_codes]
    if K == rk + 1:
        prof_counts: dict[tuple[int, ...], int] = {}
        for pf in profs:
            prof_counts[pf] = prof_counts.get(pf, 0) + 1
        g_ord = 1
        for mc in prof_counts.values():
            if mc > 1:
                g_ord *= math.factorial(mc)
        return g_ord

    # Tolerance-cluster per-code leverages within identical stratum profiles (zero 0.xxxx5 rounding cliffs!)
    code_lev = [float(np.linalg.norm(Qu[unit_codes == uc])) for uc in uniq_codes]
    by_prof: dict[tuple[int, ...], list[int]] = {}
    for k_idx in range(K):
        by_prof.setdefault(profs[k_idx], []).append(k_idx)
    buckets: list[list[int]] = []
    bucket_of = [-1] * K
    for members in by_prof.values():
        members.sort(key=lambda ki: code_lev[ki])
        cur_b = [members[0]]
        for ki in members[1:]:
            if abs(code_lev[ki] - code_lev[cur_b[-1]]) <= 1e-5:
                cur_b.append(ki)
            else:
                bid = len(buckets)
                buckets.append(cur_b)
                for m in cur_b:
                    bucket_of[m] = bid
                cur_b = [ki]
        bid = len(buckets)
        buckets.append(cur_b)
        for m in cur_b:
            bucket_of[m] = bid
    if all(len(b) == 1 for b in buckets):
        return 1

    # Stratum-centered representative coordinates directly from Qu for every active (stratum g, code k) pair!
    pair_gk: list[tuple[int, int]] = []
    pair_vec: list[np.ndarray] = []
    pair_by_gk: dict[tuple[int, int], np.ndarray] = {}
    for g_idx, grp in enumerate(groups):
        if len(grp) == 0:
            continue
        gc = unit_codes[grp]
        for k_idx, uc in enumerate(uniq_codes):
            pos = np.flatnonzero(gc == uc)
            if len(pos):
                vec = Qu[grp[pos[0]]]
                pair_gk.append((g_idx, k_idx))
                pair_vec.append(vec)
                pair_by_gk[(g_idx, k_idx)] = vec
    if not pair_vec:
        return 1
    V_pair = np.vstack(pair_vec)
    order_p = sorted(range(len(pair_gk)), key=lambda pi: (len(buckets[bucket_of[pair_gk[pi][1]]]), -float(np.linalg.norm(V_pair[pi]))))
    basis_p: list[int] = []
    R_v = V_pair.copy()
    for pi in order_p:
        nrm = float(np.linalg.norm(R_v[pi]))
        if nrm > 1e-7:
            basis_p.append(pi)
            v_u = R_v[pi] / nrm
            R_v = R_v - np.outer(R_v @ v_u, v_u)
            if len(basis_p) == rk:
                break
    if len(basis_p) < rk:
        return 1
    basis_codes_uniq: list[int] = []
    for pi in basis_p:
        ki = pair_gk[pi][1]
        if ki not in basis_codes_uniq:
            basis_codes_uniq.append(ki)
    cand_lists = [buckets[bucket_of[ki]] for ki in basis_codes_uniq]
    prod_cands = 1
    for cl in cand_lists:
        prod_cands *= len(cl)
    if prod_cands > 4096:
        return 1
    B_inv = np.linalg.inv(V_pair[basis_p])
    code_inv = np.searchsorted(uniq_codes, unit_codes)
    raw_code_rows = U_base[first_idx]
    sym_cnt = 0
    for imgs in itertools.product(*cand_lists):
        if len(set(imgs)) < len(imgs):
            continue
        img_map = dict(zip(basis_codes_uniq, imgs))
        tgt_rows = np.vstack([pair_by_gk[(pair_gk[pi][0], img_map[pair_gk[pi][1]])] for pi in basis_p])
        A_map = B_inv @ tgt_rows
        if float(np.max(np.abs(A_map.T @ A_map - np.eye(rk)))) > 1e-5:
            continue
        perm_k = [-1] * K
        ok_bij = True
        for b_members in buckets:
            used = set()
            for src_k in b_members:
                active_gs = [g_idx for g_idx in range(len(groups)) if (g_idx, src_k) in pair_by_gk]
                best_dst = -1
                best_err = float("inf")
                for dst_k in b_members:
                    err = max(float(np.linalg.norm(pair_by_gk[(g_idx, src_k)] @ A_map - pair_by_gk[(g_idx, dst_k)])) for g_idx in active_gs)
                    if err < best_err:
                        best_err = err
                        best_dst = dst_k
                if best_err > 1e-5 or best_dst in used:
                    ok_bij = False
                    break
                used.add(best_dst)
                perm_k[src_k] = best_dst
            if not ok_bij:
                break
        if not ok_bij:
            continue
        U_perm = raw_code_rows[np.asarray(perm_k)[code_inv]].astype(np.float64)
        for grp in groups:
            if len(grp) > 0:
                U_perm[grp] -= U_perm[grp].mean(axis=0, keepdims=True)
        resid = U_perm - Qu @ (Qu.T @ U_perm)
        if float(np.linalg.norm(resid)) <= 1e-7 * uc_norm:
            sym_cnt += 1
    return max(sym_cnt, 1)


def exact_permutation_space_info(
    x_target: np.ndarray,
    batch_strata: np.ndarray | None,
    target_is_categorical: bool,
    sample_blocks: np.ndarray | None = None,
) -> dict:
    """
    Exact combinatorial characterization of the stratified randomization group for x_target.
    Returns exact arbitrary-precision counts:
      - b_exact: total distinct labeled permutations in the stratified group (0 if non-discrete/unstratifiable)
      - neg_symmetric: True iff 1-DoF global negation (2*mean(u) - u) preserves the multiset in every stratum
      - b_orbit: exact number of distinct two-sided equivalence classes (b_exact // 2 if neg_symmetric else b_exact)
      - b_nontrivial: exact number of non-trivial null orbits excluding the observed orbit (max(b_orbit - 1, 0))
      - p_min_attainable: exact combinatorial minimum attainable permutation p-value (1 / b_orbit if discrete else 0.0)
    """
    arr = np.asarray(x_target, dtype=np.float64)
    is_1d = arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1)
    X2 = arr[:, None] if arr.ndim == 1 else arr
    if not target_is_categorical or batch_strata is None:
        return {
            "b_exact": 0,
            "neg_symmetric": False,
            "b_orbit": 0,
            "b_nontrivial": 0,
            "p_min_attainable": 0.0,
            "mode": "none",
            "groups": [],
            "blk_inv": np.arange(X2.shape[0], dtype=np.int64),
        }
    mode, groups, blk_inv = _block_permutation_plan(x_target, batch_strata, sample_blocks)
    if mode == "none" or len(groups) == 0:
        return {
            "b_exact": 0,
            "neg_symmetric": False,
            "b_orbit": 0,
            "b_nontrivial": 0,
            "p_min_attainable": 0.0,
            "mode": mode,
            "groups": groups,
            "blk_inv": blk_inv,
        }
    if mode == "between_block":
        n_blks = int(blk_inv.max()) + 1
        blk_first = np.array([np.where(blk_inv == g)[0][0] for g in range(n_blks)], dtype=np.int64)
        U_base = X2[blk_first]
    else:
        U_base = X2

    unit_codes = _encode_target_rows(U_base)
    total = 1
    for grp in groups:
        xs = unit_codes[grp]
        _, counts = np.unique(xs, return_counts=True)
        if len(counts) <= 1:
            continue
        num = math.factorial(len(xs))
        den = 1
        for c in counts:
            den *= math.factorial(int(c))
        total *= num // den

    neg_sym = False
    if is_1d and total >= 2:
        u1 = _scale_norm_mat(U_base[:, 0])
        if len(np.unique(np.round(u1, 6))) >= 2:
            m_u = float(np.mean(u1))
            neg_sym = True
            for grp in groups:
                g_orig = np.sort(np.round(u1[grp], 6))
                g_neg = np.sort(np.round(2.0 * m_u - u1[grp], 6))
                if not np.array_equal(g_orig, g_neg):
                    neg_sym = False
                    break
    sym_order = 2 if neg_sym else 1
    if (not is_1d) and total >= 2:
        sym_order = _subspace_sym_order(U_base, unit_codes, groups)
        if sym_order > 1 and total % sym_order != 0:
            sym_order = 1

    b_orbit = total // sym_order
    b_nontrivial = max(b_orbit - 1, 0)
    p_min = 0.0 if b_orbit > 10**18 else (1.0 / float(b_orbit) if b_orbit > 0 else 0.0)
    return {
        "b_exact": int(total),
        "neg_symmetric": bool(neg_sym),
        "b_orbit": int(b_orbit),
        "b_nontrivial": int(b_nontrivial),
        "p_min_attainable": float(p_min),
        "mode": mode,
        "groups": groups,
        "blk_inv": blk_inv,
    }


def _unique_multiset_perms(vals_codes: np.ndarray):
    """Yield all distinct permutations of a 1D integer code array in deterministic lexicographic order."""
    uniq, counts = np.unique(vals_codes, return_counts=True)
    n = len(vals_codes)
    if len(uniq) <= 1:
        yield tuple(vals_codes.tolist())
        return
    if len(uniq) == 2:
        u0, u1 = int(uniq[0]), int(uniq[1])
        c1 = int(counts[1])
        for idxs in itertools.combinations(range(n), c1):
            arr = [u0] * n
            for idx in idxs:
                arr[idx] = u1
            yield tuple(arr)
        return
    rem = {int(u): int(c) for u, c in zip(uniq, counts)}
    keys_sorted = sorted(rem.keys())
    buf = [0] * n

    def _rec(pos: int):
        if pos == n:
            yield tuple(buf)
            return
        for k in keys_sorted:
            if rem[k] > 0:
                rem[k] -= 1
                buf[pos] = k
                yield from _rec(pos + 1)
                rem[k] += 1

    yield from _rec(0)


class StratifiedPermutationStream:
    """
    Exact sequential stream of distinct non-trivial stratified permutation orbits.
    Deduplicates symmetric 1-DoF sign-flip pairs {x, -x} into single canonical orbits and
    transitions seamlessly to deterministic exact exhaustion whenever cumulative draws cover
    the finite permutation space (zero arbitrary enum_cap).
    """

    def __init__(
        self,
        x_target: np.ndarray,
        batch_strata: np.ndarray,
        rng: np.random.Generator,
        sample_blocks: np.ndarray | None = None,
    ):
        arr = np.asarray(x_target, dtype=np.float64)
        self.is_1d = arr.ndim == 1
        X2 = arr[:, None] if self.is_1d else arr
        self.D, self.q = X2.shape
        self.rng = rng
        info = exact_permutation_space_info(x_target, batch_strata, True, sample_blocks=sample_blocks)
        self.info = info
        self.mode = info["mode"]
        self.groups = info["groups"]
        self.blk_inv = info["blk_inv"]
        self.neg_symmetric = bool(info["neg_symmetric"])
        self.b_nontrivial = int(info["b_nontrivial"])
        if self.is_1d:
            _raw_enum = int(info["b_exact"]) // (2 if self.neg_symmetric else 1)
            self.b_enum_total = max(_raw_enum - 1, 0)
        else:
            self.b_enum_total = self.b_nontrivial

        if self.mode == "between_block":
            n_blks = int(self.blk_inv.max()) + 1
            blk_first = np.array([np.where(self.blk_inv == g)[0][0] for g in range(n_blks)], dtype=np.int64)
            self.U_base = X2[blk_first].copy()
        else:
            self.U_base = X2.copy()

        self.mean_u = float(np.mean(self.U_base[:, 0])) if self.neg_symmetric else 0.0
        self.seen: set[tuple] = {self._canon_key(self.U_base)}
        self.n_emitted = 0
        self.exact_complete = self.b_nontrivial <= 0

    def _canon_key(self, U_arr: np.ndarray) -> tuple:
        if self.is_1d:
            Un = _scale_norm_mat(U_arr)
            if self.neg_symmetric:
                u = Un[:, 0]
                m_u = float(np.mean(u))
                k1 = tuple(np.round(u, 6).tolist())
                k2 = tuple(np.round(2.0 * m_u - u, 6).tolist())
                return k1 if k1 <= k2 else k2
            return tuple(np.round(Un.ravel(), 6).tolist())
        return _canon_subspace_key(U_arr, self.groups)

    def _enumerate_remaining(self) -> np.ndarray:
        t_codes = _encode_target_rows(self.U_base)
        code_to_row: dict[int, np.ndarray] = {}
        for idx_u, cd in enumerate(t_codes):
            icd = int(cd)
            if icd not in code_to_row:
                code_to_row[icd] = self.U_base[idx_u].copy()
        per_grp_lists = [list(_unique_multiset_perms(t_codes[grp])) for grp in self.groups]
        plist: list[np.ndarray] = []
        for combo in itertools.product(*per_grp_lists):
            Up = self.U_base.copy()
            for grp, perm_codes in zip(self.groups, combo):
                for pos_j, cd in enumerate(perm_codes):
                    Up[grp[pos_j]] = code_to_row[cd]
            key = self._canon_key(Up)
            if key not in self.seen:
                self.seen.add(key)
                Xp_draw = Up[self.blk_inv] if self.mode == "between_block" else Up
                plist.append(Xp_draw[:, 0] if self.is_1d else Xp_draw)
        self.n_emitted += len(plist)
        self.exact_complete = True
        if len(plist) == 0:
            shape = (0, self.D) if self.is_1d else (0, self.D, self.q)
            return np.empty(shape, dtype=np.float64)
        return np.stack(plist, axis=0)

    def draw_batch(self, n_want: int) -> tuple[np.ndarray, bool]:
        """Draw up to n_want new distinct non-trivial orbits; returns (draws, exact_complete)."""
        if self.exact_complete or n_want <= 0 or self.mode == "none" or len(self.groups) == 0:
            self.exact_complete = True
            shape = (0, self.D) if self.is_1d else (0, self.D, self.q)
            return np.empty(shape, dtype=np.float64), True

        if self.n_emitted + n_want > (self.b_enum_total // 2):
            return self._enumerate_remaining(), True

        plist: list[np.ndarray] = []
        max_tries = max(n_want * 25, 2000)
        for _ in range(max_tries):
            Up = self.U_base.copy()
            for grp in self.groups:
                if len(grp) > 1:
                    Up[grp] = self.U_base[self.rng.permutation(grp)]
            key = self._canon_key(Up)
            if key not in self.seen:
                self.seen.add(key)
                Xp_draw = Up[self.blk_inv] if self.mode == "between_block" else Up
                plist.append(Xp_draw[:, 0] if self.is_1d else Xp_draw)
                if len(plist) >= n_want:
                    break
        self.n_emitted += len(plist)
        if self.n_emitted >= self.b_enum_total:
            self.exact_complete = True
        elif len(plist) < n_want:
            # Rejection sampling saturated a small finite space; finish exact deterministic enumeration
            rem = self._enumerate_remaining()
            if len(plist) == 0:
                return rem, True
            if rem.shape[0] > 0:
                return np.concatenate([np.stack(plist, axis=0), rem], axis=0), True
            return np.stack(plist, axis=0), True
        if len(plist) == 0:
            shape = (0, self.D) if self.is_1d else (0, self.D, self.q)
            return np.empty(shape, dtype=np.float64), self.exact_complete
        return np.stack(plist, axis=0), self.exact_complete


    def sample_random_batch(self, n_want: int) -> np.ndarray:
        """Draw n_want exchangeable random stratified permutations (for hybrid continuation after exact exhaustion)."""
        shape = (0, self.D) if self.is_1d else (0, self.D, self.q)
        if n_want <= 0 or self.mode == "none" or len(self.groups) == 0:
            return np.empty(shape, dtype=np.float64)
        plist: list[np.ndarray] = []
        for _ in range(int(n_want)):
            Up = self.U_base.copy()
            for grp in self.groups:
                if len(grp) > 1:
                    Up[grp] = self.U_base[self.rng.permutation(grp)]
            Xp_draw = Up[self.blk_inv] if self.mode == "between_block" else Up
            plist.append(Xp_draw[:, 0] if self.is_1d else Xp_draw)
        return np.stack(plist, axis=0)

def weighted_bh_qvals(pvals: np.ndarray) -> np.ndarray:
    """Standard unweighted Benjamini-Hochberg step-up adjusted p-values."""
    p = np.clip(np.asarray(pvals, dtype=np.float64), 0.0, 1.0)
    M = len(p)
    if M == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    ranks = np.arange(1, M + 1, dtype=np.float64)
    q_ranked = ranked * float(M) / ranks
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q = np.empty(M, dtype=np.float64)
    q[order] = q_ranked
    return q

def grenander_lfdr(pvals: np.ndarray) -> np.ndarray:
    """
    Monotone Grenander local FDR estimator from the least concave majorant (LCM) of the empirical
    p-value CDF: lfdr_m = min(1, 1 / f_G(p_m)), where f_G is the left derivative of the LCM.
    Strictly alpha-independent and monotone; by concavity of the LCM, f_G(p_(k)) <= F_LCM(p_(k)) / p_(k)
    = 1 / q_(k)^BH, so lfdr_m >= q_m^BH for every leaf m (guaranteeing zero global-null FWER inflation
    under any convex cell-level posterior projection sum_m P_im * lfdr_m).
    """
    raw = np.asarray(pvals, dtype=np.float64)
    p = np.where(np.isfinite(raw), np.clip(raw, 0.0, 1.0), 1.0)
    M = len(p)
    if M == 0:
        return np.array([], dtype=np.float64)
    if M == 1:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    xs = [0.0]
    ys = [0.0]
    i = 0
    while i < M:
        j = i + 1
        while j < M and ps[j] == ps[i]:
            j += 1
        x_cur = float(ps[i])
        y_cur = float(j) / float(M)
        if x_cur > 0.0:
            while len(xs) >= 2 and (ys[-1] - ys[-2]) * (x_cur - xs[-1]) <= (y_cur - ys[-1]) * (xs[-1] - xs[-2]):
                xs.pop()
                ys.pop()
            xs.append(x_cur)
            ys.append(y_cur)
        else:
            ys[0] = y_cur
        i = j
    if xs[-1] < 1.0:
        while len(xs) >= 2 and (ys[-1] - ys[-2]) * (1.0 - xs[-1]) <= (1.0 - ys[-1]) * (xs[-1] - xs[-2]):
            xs.pop()
            ys.pop()
        xs.append(1.0)
        ys.append(1.0)

    lfdr_s = np.empty(M, dtype=np.float64)
    seg = 0
    n_seg = len(xs) - 1
    for k in range(M):
        pk = ps[k]
        if pk <= 0.0:
            lfdr_s[k] = 0.0
            continue
        while seg < n_seg - 1 and pk > xs[seg + 1]:
            seg += 1
        slope = (ys[seg + 1] - ys[seg]) / max(xs[seg + 1] - xs[seg], 1e-30)
        lfdr_s[k] = min(1.0, 1.0 / max(slope, 1e-30))
    out = np.empty(M, dtype=np.float64)
    out[order] = np.clip(lfdr_s, 0.0, 1.0)
    return out


def _wilson_score_interval(p_hat: np.ndarray, n_eff: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact Wilson (1927) binomial score confidence interval (valid at both K=0 and K>0)."""
    z2 = z * z
    n_s = np.maximum(n_eff, 1e-12)
    denom = 1.0 + z2 / n_s
    center = (p_hat + 0.5 * z2 / n_s) / denom
    rad = (z / denom) * np.sqrt(np.maximum(p_hat * (1.0 - p_hat) / n_s + 0.25 * z2 / (n_s * n_s), 0.0))
    return np.clip(center - rad, 0.0, 1.0), np.clip(center + rad, 0.0, 1.0)


def _initial_batch_size(alpha: float, n_groups: int = 16, delta_mc: float = 0.01) -> int:
    """
    Derived initial batch size from the Wilson zero-exceedance resolution bound at stage 1:
    smallest power-of-2 >= ceil(z_1^2 / alpha) and >= 4 * n_groups (256 at alpha=0.05).
    """
    delta_1 = (6.0 / (math.pi * math.pi)) * delta_mc
    z_1 = float(norm.isf(0.5 * delta_1))
    raw = int(math.ceil((z_1 * z_1) / max(float(alpha), 1e-6)))
    target = max(raw, 4 * int(n_groups))
    p2 = 1
    while p2 < target:
        p2 <<= 1
    return p2


class SequentialCalibrationTracker:
    """
    Exact O(G * M)-memory online sequential calibration tracker for pooled empirical p-values.
    Maintains bit-for-bit exact Phipson-Smyth pooled exceedances plus Kish within-draw design effect,
    exact finite-population correction, monotone Wilson-BH envelopes, and balanced G-group
    delete-1 jackknife standard errors for BH q-values and Grenander local FDR.
    """

    def __init__(
        self,
        obs_vals: np.ndarray,
        p_min_attainable: float = 0.0,
        b_nontrivial: int = 0,
        n_groups: int = 16,
        delta_mc: float = 0.01,
    ):
        self.obs = np.asarray(obs_vals, dtype=np.float64)
        self.M = len(self.obs)
        self.ord_m = np.argsort(self.obs, kind="mergesort")
        self.obs_s = self.obs[self.ord_m]
        self.p_min = float(p_min_attainable)
        self.b_nontrivial = int(b_nontrivial)
        self.G = int(n_groups)
        self.delta_mc = float(delta_mc)
        self.B_done = 0
        self.N_pool = 0
        self.K_tot = np.zeros(self.M, dtype=np.int64)
        self.sum_Y = np.zeros(self.M, dtype=np.float64)
        self.sum_Y2 = np.zeros(self.M, dtype=np.float64)
        self.K_grp = np.zeros((self.G, self.M), dtype=np.int64)
        self.N_grp = np.zeros(self.G, dtype=np.int64)
        self.last_mc_se_q = 0.0
        self.last_mc_se_lfdr = 0.0

    def update(self, null_blk: np.ndarray) -> None:
        """Ingest a (nb, M_cols) block of null statistics (NaN entries skipped cleanly)."""
        arr = np.asarray(null_blk, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        nb = arr.shape[0]
        M = self.M
        if nb == 0 or M == 0:
            return
        obs_s = self.obs_s
        ord_m = self.ord_m
        for bi in range(nb):
            row = arr[bi]
            fin = row[~np.isnan(row)]
            mb = len(fin)
            if mb == 0:
                continue
            idx = np.searchsorted(obs_s, fin + 1e-12, side="right")
            bc = np.bincount(idx, minlength=M + 1)
            exc_s = np.cumsum(bc[1:][::-1])[::-1]
            exc = np.empty(M, dtype=np.int64)
            exc[ord_m] = exc_s
            g = self.B_done % self.G
            self.B_done += 1
            self.N_pool += mb
            self.K_tot += exc
            Y = exc.astype(np.float64) / float(mb)
            self.sum_Y += Y
            self.sum_Y2 += Y * Y
            self.K_grp[g] += exc
            self.N_grp[g] += mb

    def estimates(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return exact (leaf_pval, leaf_fdr, leaf_lfdr) with combinatorial randomization floor."""
        if self.M == 0:
            empty = np.array([], dtype=np.float64)
            return empty, empty, empty
        if self.N_pool == 0:
            ones = np.ones(self.M, dtype=np.float64)
            return ones, ones.copy(), ones.copy()
        p = np.clip((1.0 + self.K_tot.astype(np.float64)) / (1.0 + float(self.N_pool)), 0.0, 1.0)
        q = np.maximum(weighted_bh_qvals(p), self.p_min)
        lf = np.maximum(grenander_lfdr(p), q)
        return p, q, lf

    def _wilson_se_vectors(
        self,
        z: float,
        fpc: float,
        p: np.ndarray,
        q: np.ndarray,
        lf: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact monotone Wilson BH bounds (qL, qU) and smooth SE vectors (se_q_w, se_lf_w)."""
        y_bar = self.sum_Y / float(max(self.B_done, 1))
        v_emp = np.maximum((self.sum_Y2 - float(self.B_done) * y_bar * y_bar) / float(max(self.B_done - 1, 1)), 0.0)
        M_bar = float(self.N_pool) / float(max(self.B_done, 1))
        v_ind = y_bar * (1.0 - y_bar) / max(M_bar, 1.0)
        mask_d = (self.K_tot >= 5) & (v_ind > 1e-12)
        deff_raw = np.where(mask_d, v_emp / np.maximum(v_ind, 1e-30), np.nan)
        deff_coh = max(1.0, float(np.nanmedian(deff_raw))) if np.any(mask_d) else 1.0
        deff_m = np.clip(np.where(mask_d, deff_raw, deff_coh), 1.0, max(M_bar, 1.0))
        n_eff = float(self.N_pool) / np.maximum(deff_m * fpc, 1e-12)
        pL, pU = _wilson_score_interval(p, n_eff, z)
        qL = np.maximum(weighted_bh_qvals(pL), self.p_min)
        qU = np.maximum(weighted_bh_qvals(pU), self.p_min)
        se_q_w = 0.5 * (qU - qL) / max(z, 1e-12)
        se_lf_w = np.minimum(se_q_w * (lf / np.maximum(q, 1e-12)), 1.0)
        return qL, qU, se_q_w, se_lf_w

    def achieved_mc_se(self, exact_complete: bool = False) -> tuple[float, float]:
        """Return achieved worst-case Monte Carlo SE (mc_se_q, mc_se_lfdr); exactly (0.0, 0.0) on exact exhaustion."""
        if exact_complete or self.N_pool == 0 or self.M == 0 or self.B_done == 0:
            self.last_mc_se_q = 0.0
            self.last_mc_se_lfdr = 0.0
            return 0.0, 0.0
        fpc = max(1.0 - float(self.B_done) / (float('inf') if self.b_nontrivial > 10**18 else float(self.b_nontrivial)), 0.0) if self.b_nontrivial > 0 else 1.0
        if fpc <= 0.0:
            self.last_mc_se_q = 0.0
            self.last_mc_se_lfdr = 0.0
            return 0.0, 0.0
        p, q, lf = self.estimates()
        _, _, se_q_w, se_lf_w = self._wilson_se_vectors(1.0, fpc, p, q, lf)
        self.last_mc_se_q = float(np.max(se_q_w))
        self.last_mc_se_lfdr = float(np.max(se_lf_w))
        return self.last_mc_se_q, self.last_mc_se_lfdr

    def is_settled(
        self,
        stage_k: int,
        alpha: float,
        mc_tol: float,
        exact_complete: bool = False,
        leaf_masses: np.ndarray | None = None,
    ) -> bool:
        """
        Return True iff the unsettled leaf mass whose BH q-value is not certified separated from
        alpha beyond adaptive sequential Wilson + jackknife Monte Carlo bounds (or within Monte Carlo
        standard error <= mc_tol) is <= mc_tol, or exact enumeration completed.
        """
        if exact_complete or self.N_pool == 0 or self.M == 0:
            self.last_mc_se_q = 0.0
            self.last_mc_se_lfdr = 0.0
            return True
        fpc = max(1.0 - float(self.B_done) / (float('inf') if self.b_nontrivial > 10**18 else float(self.b_nontrivial)), 0.0) if self.b_nontrivial > 0 else 1.0
        if fpc <= 0.0:
            self.last_mc_se_q = 0.0
            self.last_mc_se_lfdr = 0.0
            return True
        if self.p_min > alpha:
            self.achieved_mc_se(exact_complete=False)
            return True
        if self.B_done < self.G:
            return False

        p, q, lf = self.estimates()
        delta_k = (6.0 / (math.pi * math.pi * float(stage_k * stage_k))) * self.delta_mc
        z_k = float(norm.isf(0.5 * delta_k))
        qL, qU, se_q_w, se_lf_w = self._wilson_se_vectors(z_k, fpc, p, q, lf)
        self.last_mc_se_q = float(np.max(se_q_w))
        self.last_mc_se_lfdr = float(np.max(se_lf_w))

        q_jk = np.empty((self.G, self.M), dtype=np.float64)
        for g in range(self.G):
            n_g = self.N_pool - int(self.N_grp[g])
            p_g = np.clip((1.0 + (self.K_tot - self.K_grp[g]).astype(np.float64)) / (1.0 + float(max(n_g, 1))), 0.0, 1.0)
            q_g = np.maximum(weighted_bh_qvals(p_g), self.p_min)
            q_jk[g] = q_g

        fac = fpc * float(self.G - 1) / float(self.G)
        se_q = np.sqrt(np.maximum(fac * np.sum((q_jk - np.mean(q_jk, axis=0, keepdims=True)) ** 2, axis=0), 0.0))
        w_m = None
        if leaf_masses is not None:
            wm = np.asarray(leaf_masses, dtype=np.float64)
            ws = float(np.sum(wm))
            if ws > 1e-30:
                w_m = wm / ws

        q_sep = ((qU <= alpha) | (qL > alpha)) & (np.abs(q - alpha) > z_k * se_q)
        q_prec = (se_q_w <= mc_tol) & (se_q <= mc_tol)
        q_settled = q_sep | q_prec
        if w_m is not None:
            if float(np.sum(w_m[~q_settled])) > mc_tol:
                return False
        elif not bool(np.all(q_settled)):
            return False

        return True


def correlated_sure_witness_batch(
    beta_mat: np.ndarray,      # (B, M)
    se_mat: np.ndarray,        # (B, M)
    Psi_mat: np.ndarray,       # (B, n_units, M) exact donor/block sandwich score contributions
    eigvals_L: np.ndarray,     # (M,)
    eigvecs_L: np.ndarray,     # (M, M)
    tau_cap: float,
    leaf_degrees: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Correlated-Noise SURE Spectral Witness across a block of B draws simultaneously.
    When leaf_degrees D is provided, uses the exact row-stochastic random-walk Markov resolvent
      H_rw(lam) = D^{-1/2} V (I + lam Lambda)^{-1} V^T D^{1/2},
    preserving constant vectors identically (H_rw @ 1 = 1), evaluating the exact non-commuting
    SURE divergence tr(D_se^{-2} H_rw Sigma), and updating the smoothed sandwich covariance
    diag(H_rw Sigma H_rw^T) consistently while preserving EB dispersion scaling.
    """
    B, M = beta_mat.shape
    if M <= 2 or tau_cap <= 1e-6:
        t_raw = np.abs(beta_mat / np.maximum(se_mat, 1e-12))
        return np.zeros(B, dtype=np.float64), beta_mat.copy(), se_mat.copy(), t_raw

    pos_mu = eigvals_L[eigvals_L > 1e-8]
    if len(pos_mu) == 0:
        t_raw = np.abs(beta_mat / np.maximum(se_mat, 1e-12))
        return np.zeros(B, dtype=np.float64), beta_mat.copy(), se_mat.copy(), t_raw

    lam_min = min(0.05 / float(np.max(pos_mu)), 0.1 * tau_cap)
    lam_grid = np.concatenate([[0.0], np.geomspace(max(lam_min, 1e-4), max(tau_cap, 2e-4), 15)])

    use_rw = leaf_degrees is not None
    inv_se2 = 1.0 / np.maximum(se_mat * se_mat, 1e-12)
    n_u = Psi_mat.shape[1]
    if use_rw:
        sd = np.sqrt(np.maximum(np.asarray(leaf_degrees, dtype=np.float64), 1e-30))
        isd = 1.0 / sd
        beta_u = (beta_mat * sd[None, :]) @ eigvecs_L
        Psi_u = ((Psi_mat * sd[None, None, :]).reshape(B * n_u, M) @ eigvecs_L).reshape(B, n_u, M)
        Psi_w2u = ((Psi_mat * (inv_se2 * isd[None, :])[:, None, :]).reshape(B * n_u, M) @ eigvecs_L).reshape(B, n_u, M)
    else:
        sd = isd = None
        beta_u = beta_mat @ eigvecs_L
        Psi_u = (Psi_mat.reshape(B * n_u, M) @ eigvecs_L).reshape(B, n_u, M)
        Psi_w2u = ((Psi_mat * inv_se2[:, None, :]).reshape(B * n_u, M) @ eigvecs_L).reshape(B, n_u, M)
    cross_ev = np.sum(Psi_w2u * Psi_u, axis=1)  # (B, M)
    del Psi_w2u

    best_sure = np.full(B, np.inf, dtype=np.float64)
    best_lam = np.zeros(B, dtype=np.float64)
    best_beta = beta_mat.copy()

    eigvecs_T = np.ascontiguousarray(eigvecs_L.T)
    for lam in lam_grid:
        h_ev = 1.0 / (1.0 + lam * eigvals_L)
        b_s = (beta_u * h_ev[None, :]) @ eigvecs_T
        if use_rw:
            b_s = b_s * isd[None, :]
        diff = b_s - beta_mat
        rss = np.sum((diff * diff) * inv_se2, axis=1)
        cov_tr = cross_ev @ h_ev
        sure = rss + 2.0 * cov_tr
        imp = sure < best_sure
        if np.any(imp):
            best_sure[imp] = sure[imp]
            best_lam[imp] = lam
            best_beta[imp] = b_s[imp]

    # Hoist Psi_s O(B D M^2) projection out of the lam loop (evaluate once per draw at its final best_lam)
    best_se = se_mat.copy()
    nz_lam = best_lam > 0.0
    if np.any(nz_lam):
        var_raw = np.maximum(np.sum(Psi_mat[nz_lam] * Psi_mat[nz_lam], axis=1), 1e-12)
        h_best = 1.0 / (1.0 + best_lam[nz_lam, None] * eigvals_L[None, :])  # (Bn, M)
        Bn = int(np.sum(nz_lam))
        Psi_s = ((Psi_u[nz_lam] * h_best[:, None, :]).reshape(Bn * n_u, M) @ eigvecs_T).reshape(Bn, n_u, M)
        if use_rw:
            Psi_s = Psi_s * isd[None, None, :]
        var_s = np.sum(Psi_s * Psi_s, axis=1)
        ratio = np.sqrt(np.maximum(var_s, 1e-12) / var_raw)
        best_se[nz_lam] = se_mat[nz_lam] * ratio

    t_sure = np.abs(best_beta / np.maximum(best_se, 1e-12))
    return best_lam, best_beta, best_se, t_sure


def _as_block_csr(G_mat):
    """Convert a dense or sparse (n_units, D) block-incidence matrix to CSR for O(D * M) aggregation."""
    return G_mat if sp.isspmatrix_csr(G_mat) else sp.csr_matrix(G_mat, dtype=np.float64)


def _block_contrast_leverage_1dof(
    G_mat,
    W0: np.ndarray,
    x_orth: np.ndarray,
    X0: np.ndarray,
    X0W0X0_inv: np.ndarray,
    info: np.ndarray,
    w_blk: np.ndarray,
    return_bm: bool = False,
    df_cap: float | None = None,
):
    """
    Contrast-space Rayleigh-quotient block leverage in [0, 0.90] for 1-DoF cluster HC2.
    """
    Bb, _, M = x_orth.shape
    G_sp = _as_block_csr(G_mat)
    n_units = G_sp.shape[0]
    P0 = X0.shape[1]
    cap_df = max(float(n_units - 2), 1.0) if df_cap is None else float(df_cap)
    h_cap = np.empty((Bb, n_units, M), dtype=np.float64)
    df_bm = np.empty((Bb, M), dtype=np.float64) if return_bm else None
    m_step = max(1, int(2_000_000 // max(n_units * max(P0, 1), 1)))
    for bi in range(Bb):
        for m0 in range(0, M, m_step):
            m1 = min(m0 + m_step, M)
            mc = m1 - m0
            Wx_sub = W0[:, m0:m1] * x_orth[bi, :, m0:m1]  # (D, mc)
            A_p = np.empty((P0, n_units, mc), dtype=np.float64)
            for p in range(P0):
                A_p[p] = G_sp @ (Wx_sub * X0[:, p : p + 1])
            A_t = np.ascontiguousarray(A_p.transpose(2, 1, 0))  # (mc, n_units, P0)
            K_sub = X0W0X0_inv[m0:m1]  # (mc, P0, P0)
            QA = np.matmul(A_t, K_sub)  # (mc, n_units, P0)
            h0_sub = np.maximum(np.sum(A_t * QA, axis=2), 0.0).T / info[bi, None, m0:m1]  # (n_units, mc)
            w_sub = w_blk[bi, :, m0:m1]
            act = w_sub > 1e-12
            h_raw_sub = np.where(act, h0_sub / np.maximum(w_sub, 1e-12) + w_sub, 0.0)
            h_cap_sub = np.clip(h_raw_sub, 0.0, 0.90)
            h_cap[bi, :, m0:m1] = h_cap_sub
            if return_bm and df_bm is not None:
                inv_sub = np.where(act, 1.0 / (1.0 - h_cap_sub), 0.0)  # (n_units, mc)
                s_sub = w_sub * inv_sub
                h_raw_c = np.clip(h_raw_sub, 0.0, 1.0)
                tr_g = np.sum(s_sub * (1.0 - h_raw_c), axis=0)
                wt_a = inv_sub.T / info[bi, m0:m1, None]  # (mc, n_units)
                C0_b = np.matmul(np.swapaxes(A_t, 1, 2), A_t * wt_a[:, :, None])  # (mc, P0, P0)
                KC0 = np.matmul(K_sub, C0_b)
                tr_c0 = np.sum(KC0 * np.swapaxes(KC0, 1, 2), axis=(1, 2))
                wt_v = s_sub.T / np.sqrt(info[bi, m0:m1, None])
                v0_b = np.sum(A_t * wt_v[:, :, None], axis=1)  # (mc, P0)
                kv0 = np.matmul(K_sub, v0_b[:, :, None])[:, :, 0]
                v0kv0 = np.sum(v0_b * kv0, axis=1)
                tu = np.sum(s_sub * w_sub, axis=0) ** 2
                tr2_g = np.sum(s_sub * s_sub * (1.0 - 2.0 * h_raw_c), axis=0) + tr_c0 + 2.0 * v0kv0 + tu
                df_bm[bi, m0:m1] = np.clip((tr_g * tr_g) / np.maximum(tr2_g, 1e-30), 1.0, cap_df)
    if return_bm:
        return h_cap, df_bm
    return h_cap


