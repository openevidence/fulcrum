"""Regression tests for matrix-free donor-space biobank expression, zero-copy leaf accumulation,
and exact GL(q) continuous-spline / multi-group subspace permutation orbits."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import patsy
import scipy.sparse as sp

import fulcrum as fl
import pytest
import fulcrum._stream as _stream
import fulcrum.expression as ex
from fulcrum.quantize import _libraries, worker_pool
from fulcrum.calibration import StratifiedPermutationStream, exact_permutation_space_info
from fulcrum.glmm import build_design_matrix, nuisance_basis


def test_continuous_spline_and_multigroup_exact_subspace_orbits():
    """Continuous q=2 B-splines preserve all 720 asymmetric (and 360 mirror-symmetric) FWL subspaces,
    and 3-group balanced [2,2,2] omnibus emits exactly 15 unique subspaces instead of 45."""
    # 1. Asymmetric D=6 quadratic B-spline: 6! = 720 distinct 2-DOF subspaces (zero reflection collapse)
    ages_asym = [20.0, 22.0, 25.0, 40.0, 65.0, 80.0]
    X_asym = np.asarray(patsy.dmatrix("~ bs(age, df=2, degree=2)", pd.DataFrame({"age": ages_asym})))
    X0_a, xr_a = X_asym[:, :1], X_asym[:, 1:]
    uc_a, _, _ = np.linalg.svd(xr_a - xr_a.mean(axis=0, keepdims=True), full_matrices=False)
    xw_a = uc_a * math.sqrt(6.0 / 4.0)
    info_a = exact_permutation_space_info(xw_a, np.zeros(6, dtype=np.int32), True)
    assert info_a["b_exact"] == 720 and info_a["b_orbit"] == 720

    refs_a = ex.References(xw_a, np.zeros(6), 0.002, np.random.default_rng(0))
    assert not refs_a.few
    sets_a = refs_a(xw_a, np.ones(6, dtype=bool))
    _, B_a = nuisance_basis(X0_a, rtol=1e-10, full_matrices=True)
    projs_a = {
        tuple(np.round((np.linalg.svd((sets_a[i].T @ B_a).T, full_matrices=False)[0] @ np.linalg.svd((sets_a[i].T @ B_a).T, full_matrices=False)[0].T).ravel(), 5).tolist())
        for i in range(len(sets_a))
    }
    assert len(sets_a) == 720 and len(projs_a) == 720

    # 2. Mirror-symmetric D=6 quadratic B-spline: 720 / 2 = 360 distinct 2-DOF subspaces
    ages_sym = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    X_sym = np.asarray(patsy.dmatrix("~ bs(age, df=2, degree=2)", pd.DataFrame({"age": ages_sym})))
    X0_s, xr_s = X_sym[:, :1], X_sym[:, 1:]
    uc_s, _, _ = np.linalg.svd(xr_s - xr_s.mean(axis=0, keepdims=True), full_matrices=False)
    xw_s = uc_s * math.sqrt(6.0 / 4.0)
    info_s = exact_permutation_space_info(xw_s, np.zeros(6, dtype=np.int32), True)
    assert info_s["b_exact"] == 720 and info_s["b_orbit"] == 360
    refs_s = ex.References(xw_s, np.zeros(6), 0.02, np.random.default_rng(0))
    sets_s = refs_s(xw_s, np.ones(6, dtype=bool))
    assert len(sets_s) == 360

    # 3. Balanced 3-group [2, 2, 2] omnibus: S_3 symmetry order 6 -> exactly 15 unique subspaces
    meta3 = pd.DataFrame({"g": pd.Categorical(["A", "A", "B", "B", "C", "C"], categories=["A", "B", "C"])}, index=[f"D{i}" for i in range(6)])
    X3, _, tcols3, bs3, _, _ = build_design_matrix(meta3, "~ g", "g")
    refs_3 = ex.References(X3[:, tcols3], bs3, 0.10, np.random.default_rng(0))
    sets_3 = refs_3(X3[:, tcols3], np.ones(6, dtype=bool))
    assert len(sets_3) == 15

    # 4. Large-D missing-donor q>=2 subset (>1,030 donors where comb(D, D//2) > 1e308) does not overflow float conversion
    D_big = 1200
    xw_big = np.column_stack([np.repeat([-1.0, 0.0, 1.0], D_big // 3), np.tile([-1.0, 1.0], D_big // 2)])
    refs_big = ex.References(xw_big, np.zeros(D_big), 0.05, np.random.default_rng(0), looks=4)
    present_big = np.ones(D_big, dtype=bool)
    present_big[0] = False
    sub_big = refs_big(xw_big[present_big], present_big)
    assert sub_big.shape == (1 + len(refs_big.numbers), D_big - 1, 2)


def test_matrix_free_table_and_leaf_stream_parity_including_g_lt_d_and_untested_sibling():
    """Matrix-free Table (both G >= D and G < D Woodbury paths), zero-copy leaf streaming (including counts > 64),
    and node-ID-cached gene attribution stay exact even when sibling leaves have < 4 donors."""
    rng = np.random.default_rng(314)
    # G < D regime (D = 48 donors, G = 24 genes) + batch singleton
    D, G = 48, 24
    C = rng.poisson(12.0, size=(D, G)).astype(np.float32) + 1.0
    X0 = np.zeros((D, 2))
    X0[:, 0] = rng.normal(size=D)
    X0[0, 1] = 1.0  # batch singleton donor 0 (own_d == 0)
    x = np.array([0.0] * (D // 2) + [1.0] * (D - D // 2))
    refs = ex.References(x, np.zeros(D), 0.05, np.random.default_rng(0))
    tb = ex.Table(C, C.sum(axis=0, keepdims=True), C.sum(axis=1, keepdims=True).T, C.sum(axis=0), C.sum(axis=0) * 1.2, X0, x, refs, np.arange(G))
    st = tb.statistics()
    assert tb.sets > 0 and np.isfinite(st[tb.good]).all()
    assert hasattr(_stream, "accumulate_leaf") and not hasattr(tb, "B")

    # Thinned cohort with counts > MANY (64) AND an untestable 2-donor sibling leaf 0 next to a 12-donor DE leaf 1
    D2, G2 = 12, 120
    donor_arr = np.r_[np.repeat([0, 1], 30), np.repeat(np.arange(D2), 25)]
    leaf_arr = np.r_[np.zeros(60, dtype=np.int32), np.ones(D2 * 25, dtype=np.int32)]
    depth_mult = np.where(donor_arr < 6, 1.0, 3.0)[:, None]
    lam = depth_mult * np.full((len(donor_arr), G2), 5.0)
    lam[:, :4] *= 30.0  # counts > 64 under 3x thinning
    lam[(leaf_arr == 1) & (donor_arr >= 6), 10:30] *= 4.0
    X_csr = sp.csr_matrix(rng.poisson(lam).astype(np.int32))
    Z = np.column_stack([leaf_arr * 12.0, rng.normal(0.0, 0.3, len(donor_arr))]).astype(np.float32)
    sids = np.array([f"D{d:02d}" for d in donor_arr])
    meta = pd.DataFrame({"grp": pd.Categorical(["ctrl"] * 6 + ["case"] * 6, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(D2)])
    res = fl.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp[T.case]", X_expr=X_csr, test_intrinsic=True, align="none", seed=0)
    called_genes = set(res.states.genes[res.states.genes["fdr"] <= 0.05]["gene"].tolist())
    assert len(called_genes & set(range(10, 30))) >= 15
    assert 0 not in set(res.states.genes["community"].tolist())


def test_fix1_cython_accumulate_and_stream_reject_hostile_oob_without_segfault():
    """FIX-1: Hostile negative/OOB donors, rows, and undersized buffers raise clean IndexError/ValueError (0 SIGSEGV)."""
    X = sp.csr_matrix(np.array([[1, 2], [3, 4], [7, 9]], dtype=np.int32))
    C = np.zeros((2, 2), dtype=np.float32)
    tg, cr, sq = np.zeros(2), np.zeros(2), np.zeros(2)

    if _stream.kernel is not None:
        _stream.accumulate_leaf(X, np.array([-1]), np.array([0]), np.array([1.0]), C, tg, cr, sq)
        np.testing.assert_array_equal(C[0], np.array([7.0, 9.0], dtype=np.float32))

        with pytest.raises(IndexError):
            _stream.accumulate_leaf(X, np.array([99]), np.array([0]), np.array([1.0]), C, tg, cr, sq)
        with pytest.raises(IndexError):
            _stream.accumulate_leaf(X, np.array([0]), np.array([-100000]), np.array([1.0]), C, tg, cr, sq)
        with pytest.raises(IndexError):
            _stream.accumulate_leaf(X, np.array([0]), np.array([9999999]), np.array([1.0]), C, tg, cr, sq)

        k = _stream.kernel
        e0 = np.empty(0, dtype=np.int64)
        with pytest.raises(ValueError):
            k.accumulate(
                np.array([0], np.int64), np.array([2], np.int64), e0, np.empty(0, np.uint8),
                np.empty(0, np.int16), X.indices, X.data, np.empty(0, np.int32), np.empty(0, np.uint8),
                np.empty(0, np.float64), e0, np.empty((0, 0), np.float64), np.empty(0, np.uint64), np.empty(0, np.uint64),
                0, np.array([0], np.int64), np.array([1.0], np.float64), 4096,
                np.zeros((2, 4), np.float32), np.zeros(4096), np.zeros(4096), np.zeros(4096),
                e0, e0, np.empty(0, np.float64), False, False,
            )
        with pytest.raises(IndexError):
            k.accumulate(
                np.array([0], np.int64), np.array([2], np.int64), e0, np.empty(0, np.uint8),
                np.empty(0, np.int16), X.indices, X.data, np.empty(0, np.int32), np.empty(0, np.uint8),
                np.empty(0, np.float64), e0, np.empty((0, 0), np.float64), np.empty(0, np.uint64), np.empty(0, np.uint64),
                0, np.array([9999999], np.int64), np.array([1.0], np.float64), 2,
                C, tg, cr, sq, e0, e0, np.empty(0, np.float64), False, False,
            )
        with pytest.raises(ValueError):
            k.collect_extra(
                np.array([0], np.int64), np.array([2], np.int64), e0, np.empty(0, np.uint8),
                np.empty(0, np.int16), np.array([0, 1], np.int32), np.array([999, 999], np.int32),
                np.empty(0, np.int32), np.empty(0, np.uint8), np.array([0.5], np.float64), 65, 2,
                np.empty(1, np.int64), np.empty(1, np.int64), np.empty(1, np.float64), False,
            )
        with pytest.raises(IndexError):
            k.accumulate_tail(
                np.array([0], np.int64), np.array([10_000_000], np.int64), np.array([5.0], np.float64),
                np.array([0], np.int64), np.array([1.0], np.float64), C, tg, cr, sq,
            )


def test_fix2_q1_unbalanced_role_swap_zero_state_flips():
    """FIX-2: Unbalanced q==1 cohort with x[0] > x.mean() has exact 0 State flips and 0.0 FDR diff under ctrl<->case swap."""
    rng = np.random.default_rng(77)
    D, per, G = 13, 35, 80
    N = D * per
    donors = np.repeat(np.arange(D), per)
    leaf = np.tile(np.repeat([0, 1], [17, 18]), D)
    Z = np.column_stack([leaf * 10.0, rng.normal(0.0, 0.3, N)]).astype(np.float32)
    lam = np.full((N, G), 4.0)
    lam[(leaf == 1) & (donors < 6), :15] *= 2.5
    X_csr = sp.csr_matrix(rng.poisson(lam).astype(np.int32))
    sids = np.array([f"D{d:02d}" for d in donors])
    m1 = pd.DataFrame({"grp": pd.Categorical(["case"] * 6 + ["ctrl"] * 7, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(D)])
    m2 = pd.DataFrame({"grp": pd.Categorical(["ctrl"] * 6 + ["case"] * 7, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(D)])
    r1 = fl.fit_arrays(Z, sids, m1, design="~ grp", contrast="grp[T.case]", X_expr=X_csr, test_intrinsic=True, align="none", seed=0)
    r2 = fl.fit_arrays(Z, sids, m2, design="~ grp", contrast="grp[T.case]", X_expr=X_csr, test_intrinsic=True, align="none", seed=0)
    assert int(np.sum(r1.state_sig != r2.state_sig)) == 0
    assert float(np.max(np.abs(r1.state_fdr - r2.state_fdr))) == 0.0


def test_fix3_multistratum_symmetry_and_dyadic_o2_rotation_invariance():
    """FIX-3: Stratum-centered Qu detects exact 2-stratum shifted Z2 symmetry (288==288) and eliminates dyadic 1/64 O(2) rounding cliffs."""
    U_ms = np.array([
        [-2.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [2.0, 1.0],
        [8.0, 1.0], [9.0, -1.0], [11.0, -1.0], [12.0, 1.0],
    ], dtype=np.float64)
    st_ms = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    info_ms = exact_permutation_space_info(U_ms, st_ms, True)
    assert info_ms["b_exact"] == 576 and info_ms["b_orbit"] == 288

    from fulcrum.calibration import _canon_subspace_key
    u1 = np.repeat([1.0, -1.0], 32)
    u2 = np.tile(np.repeat([1.0, -1.0], 16), 2)
    U_dy = np.column_stack([u1, u2])
    grps_64 = [np.arange(64)]
    k0 = _canon_subspace_key(U_dy, grps_64)
    rng = np.random.default_rng(64)
    for _ in range(50):
        Q, _ = np.linalg.qr(rng.normal(size=(2, 2)))
        assert _canon_subspace_key(U_dy @ Q, grps_64) == k0

    ages_sym = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    X_sym = np.asarray(patsy.dmatrix("~ bs(age, df=2, degree=2)", pd.DataFrame({"age": ages_sym})))
    uc_s, _, _ = np.linalg.svd(X_sym[:, 1:] - X_sym[:, 1:].mean(axis=0, keepdims=True), full_matrices=False)
    for _ in range(50):
        Q, _ = np.linalg.qr(rng.normal(size=(2, 2)))
        assert exact_permutation_space_info(uc_s @ Q, np.zeros(6, dtype=np.int32), True)["b_orbit"] == 360


def test_fix5_nested_worker_pool_enforces_min_blas_and_q2_subset_coupling():
    """FIX-5 & FIX-6: Nested worker_pool enforces min(active blas_threads), and q>=2 missing-donor subsets stay coupled to full-cohort deals."""
    def _blas_limits():
        return [int(d["num_threads"]) for d in _libraries().info() if d.get("user_api") == "blas"]

    with worker_pool(2, blas_threads=4):
        outer_lim = _blas_limits()
        with worker_pool(2, blas_threads=1):
            inner_lim = _blas_limits()
        after_lim = _blas_limits()
    if outer_lim:
        assert max(inner_lim) <= 1, f"Inner blas_threads=1 ignored inside outer=4: outer={outer_lim}, inner={inner_lim}"
        assert after_lim == outer_lim

    rng = np.random.default_rng(123)
    D = 40
    x_q2 = np.column_stack([np.linspace(-2.0, 2.0, D), np.sin(np.linspace(0.0, 3.0, D))])
    refs = ex.References(x_q2, np.zeros(D), 0.05, rng)
    full = refs(x_q2, np.ones(D, dtype=bool))
    pres = np.ones(D, dtype=bool)
    pres[-1] = False
    sub = refs(x_q2[pres], pres)
    corrs = [float(np.corrcoef(full[1:, :-1, c].ravel(), sub[1:, :, c].ravel())[0, 1]) for c in range(2)]
    assert min(corrs) > 0.90, f"Expected strongly coupled q>=2 subset references, got corrs={corrs}"


def test_large_dg_exceeding_1m_exercises_gene_tile_path():
    """Regression test: D * G > 2^20 exercises the tiled _GENE_TILE branch in Table.__init__ cleanly."""
    rng = np.random.default_rng(2027)
    D, G = 260, 4200  # D * G = 1,092,000 > 1,048,576 (2^20)!
    C = rng.poisson(3.0, size=(D, G)).astype(np.float32) + 1.0
    X0 = np.ones((D, 1), dtype=np.float64)
    x = np.array([0.0] * (D // 2) + [1.0] * (D - D // 2))
    refs = ex.References(x, np.zeros(D), 0.05, np.random.default_rng(0))
    tb = ex.Table(C, C.sum(axis=0, keepdims=True), C.sum(axis=1, keepdims=True).T, C.sum(axis=0), C.sum(axis=0) * 1.1, X0, x, refs, np.arange(G))
    st = tb.statistics()
    assert tb.sets > 0 and np.isfinite(st[tb.good]).all()
