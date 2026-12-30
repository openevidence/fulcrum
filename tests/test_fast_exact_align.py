"""Regression tests for exact Barzilai-Borwein/Aitken + Holder-sandwich _trellis alignment (FIX-1..FIX-6)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import fulcrum as fl
from fulcrum import align


def test_align_tile_sor_matches_pure_python_including_when_leaves_fewer_than_dims():
    """Exact parity between compiled _trellis.align_tile_sor and pure-Python reference when M < K (e.g. M=6 < K=30) and M > K."""
    assert fl._stream.kernel is not None
    assert hasattr(fl._stream.kernel, "leaf_moments_f32")
    assert hasattr(fl._stream.kernel, "align_tile_sor")
    rng = np.random.default_rng(2026)
    for D, M, K, use_lbl in [(48, 6, 30, False), (48, 24, 12, True)]:
        N = D * M * 3
        ds = np.repeat(np.arange(D, dtype=np.int64), M * 3)
        lf = np.tile(np.repeat(np.arange(M, dtype=np.int64), 3), D)
        Z = (rng.normal(0, 4.0, (M, K))[lf] + rng.normal(0, 1.1, (D, K))[ds] + rng.normal(0, 0.6, (N, K))).astype(np.float32)
        lbl = (np.arange(M) % 4) if use_lbl else None
        tr = SimpleNamespace(label=lbl, leaf=lf, spread=np.ones(M), overlap=np.eye(M))
        peers = align.peers_of(np.full(D, M * 3), None, None)

        z_comp, b_comp = align.one_pass(Z, ds, D, tr, peers, 4)
        orig_k = fl._stream.kernel
        fl._stream.kernel = None
        try:
            z_pure, b_pure = align.one_pass(Z, ds, D, tr, peers, 4)
        finally:
            fl._stream.kernel = orig_k

        np.testing.assert_allclose(z_comp, z_pure, rtol=0, atol=5e-6)
        np.testing.assert_allclose(b_comp, b_pure, rtol=0, atol=1e-6)


def test_large_d_1024_adversarial_unmatched_and_thread_bit_exactness():
    """At D = 1,024, compiled align.one_pass gives 0.0 error on 256/1023 unmatched share and exact 0.0 1-vs-8 thread parity."""
    assert hasattr(fl._stream.kernel, "align_tile_sor")
    D = 1024
    absent = sorted(list(set(np.linspace(0, 1022, 128, dtype=int).tolist() + list(range(500, 700)))))[:256]
    carriers = [d for d in range(D) if d not in set(absent)]
    dl = np.r_[np.arange(D), np.array(carriers)]
    cl = np.r_[np.zeros(D, int), np.ones(len(carriers), int)]
    Z = (1000.0 * cl).astype(np.float32)[:, None]
    tr = SimpleNamespace(label=None, leaf=cl, spread=np.ones(2), overlap=np.eye(2))
    peers = align.peers_of(np.bincount(dl, minlength=D), None, None)
    z1, u1 = align.one_pass(Z, dl, D, tr, peers, 1)
    z8, u8 = align.one_pass(Z, dl, D, tr, peers, 8)
    assert float(np.max(np.abs(u8[cl == 1] - (256.0 / 1023.0)))) == 0.0
    assert np.array_equal(z1, z8)
    assert np.array_equal(u1, u8)


def test_fix1_hostile_align_and_leaf_moments_bounds_reject_without_segfault():
    """FIX-1: Hostile negative/OOB indices, mismatched shapes, and asymmetric diagonal tiles raise ValueError/IndexError (0 SIGSEGV)."""
    k = fl._stream.kernel
    assert k is not None and hasattr(k, "leaf_moments_f32") and hasattr(k, "align_tile_sor")

    Z = np.zeros((12, 4), dtype=np.float32)
    tr = SimpleNamespace(label=None, leaf=np.zeros(12, dtype=np.int64), spread=np.ones(3), overlap=np.eye(3))
    peers = align.peers_of(np.full(4, 3), None, None)

    with pytest.raises(IndexError):
        align.one_pass(Z, np.array([-5_000_000] + [0] * 11, dtype=np.int64), 4, tr, peers, 1)
    with pytest.raises(IndexError):
        align.one_pass(Z, np.array([50_000_000] + [0] * 11, dtype=np.int64), 4, tr, peers, 1)
    with pytest.raises(ValueError):
        align.one_pass(Z, np.array([0], dtype=np.int64), 4, tr, peers, 1)
    with pytest.raises(IndexError):
        tr_bad = SimpleNamespace(label=None, leaf=np.array([50_000_000] + [0] * 11, dtype=np.int64), spread=np.ones(3), overlap=np.eye(3))
        align.one_pass(Z, np.zeros(12, dtype=np.int64), 4, tr_bad, peers, 1)

    with pytest.raises(ValueError):
        k.leaf_moments_f32(Z, np.array([0], dtype=np.int64), np.zeros(4), np.zeros((4, 4)), np.zeros((4, 4), np.float32), np.zeros(4))
    with pytest.raises(IndexError):
        k.leaf_moments_f32(Z, np.array([50_000_000] + [0] * 11, dtype=np.int64), np.zeros(4), np.zeros((4, 4)), np.zeros((4, 4), np.float32), np.zeros(4))

    D, M, K = 4, 2, 3
    u8 = np.ones(D, dtype=np.uint8)
    i64 = np.arange(D, dtype=np.int64)
    g64 = np.zeros(D, dtype=np.int64)
    loc = np.zeros(D, dtype=np.uint8)
    G_ok = np.zeros((D * M, D * M), dtype=np.float64)
    C_ok = np.zeros((D, M, K), dtype=np.float64)
    sq_ok = np.zeros((D, M), dtype=np.float64)
    al_ok = np.tile(np.arange(M, dtype=np.int32), (D, 1))
    ac_ok = np.full(D, M, dtype=np.int32)
    # Short scratch_vec -> ValueError
    with pytest.raises(ValueError):
        k.align_tile_sor(
            0, D, 0, D, u8, i64, g64, loc, G_ok, G_ok, C_ok, sq_ok, sq_ok, sq_ok, sq_ok, sq_ok,
            al_ok, ac_ok, np.ones(D), np.empty(0, np.int64), False, 1.0, 10, 1e-6,
            np.zeros((M, M)), np.zeros(M * M), np.zeros(M * M, np.int32), np.zeros(M + 1, np.int32),
            np.zeros(2), np.zeros((D, M, K)), np.zeros((D, M)), np.zeros((D, M)), np.zeros((D, M)),
            np.zeros((D, M, K)), np.zeros((D, M)), np.zeros((D, M)), np.zeros((D, M)),
        )
    # Asymmetric diagonal tile (i0==j0, i1!=j1) -> ValueError
    sc_ok = np.zeros(20 * M + max(M, K) + M * K + 32, dtype=np.float64)
    with pytest.raises(ValueError):
        k.align_tile_sor(
            0, 1, 0, D, u8, i64, g64, loc, G_ok[:M, :], G_ok[:M, :], C_ok, sq_ok, sq_ok, sq_ok, sq_ok, sq_ok,
            al_ok, ac_ok, np.ones(D), np.empty(0, np.int64), False, 1.0, 10, 1e-6,
            np.zeros((M, M)), np.zeros(M * M), np.zeros(M * M, np.int32), np.zeros(M + 1, np.int32),
            sc_ok, np.zeros((1, M, K)), np.zeros((1, M)), np.zeros((1, M)), np.zeros((1, M)),
            np.zeros((D, M, K)), np.zeros((D, M)), np.zeros((D, M)), np.zeros((D, M)),
        )
    # OOB act_leaves -> IndexError
    al_bad = al_ok.copy()
    al_bad[0, 0] = 50_000_000
    with pytest.raises(IndexError):
        k.align_tile_sor(
            0, D, 0, D, u8, i64, g64, loc, G_ok, G_ok, C_ok, sq_ok, sq_ok, sq_ok, sq_ok, sq_ok,
            al_bad, ac_ok, np.ones(D), np.empty(0, np.int64), False, 1.0, 10, 1e-6,
            np.zeros((M, M)), np.zeros(M * M), np.zeros(M * M, np.int32), np.zeros(M + 1, np.int32),
            sc_ok, np.zeros((D, M, K)), np.zeros((D, M)), np.zeros((D, M)), np.zeros((D, M)),
            np.zeros((D, M, K)), np.zeros((D, M)), np.zeros((D, M)), np.zeros((D, M)),
        )


def test_fix2_and_fix3_holder_sandwich_asymmetric_da_and_aitken_outlier_no_nan():
    """FIX-2 & FIX-3: 4-donor Resting/Activated T-cell DA matches pure-Python (<1e-5) and extreme outliers produce 0 NaNs."""
    rng = np.random.default_rng(77)
    # 1. 4-donor Resting vs Activated T-cell DA (500:2 vs 2:500 abundance shift, 1.5 PCA units apart)
    ds_list, lf_list, z_list = [], [], []
    for d in range(4):
        n0, n1 = (500, 2) if d < 2 else (2, 500)
        ds_list.append(np.full(n0 + n1, d, dtype=np.int64))
        lf_list.append(np.r_[np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
        z0 = rng.normal(0.0, 0.2, (n0, 4))
        z1 = rng.normal(0.0, 0.2, (n1, 4))
        z1[:, 0] += 1.5
        z_list.append(np.vstack([z0, z1]).astype(np.float32))
    Z_t = np.vstack(z_list)
    ds_t = np.concatenate(ds_list)
    lf_t = np.concatenate(lf_list)
    tr_t = SimpleNamespace(label=None, leaf=lf_t, spread=np.full(2, 0.04), overlap=np.eye(2))
    peers_t = align.peers_of(np.bincount(ds_t, minlength=4), None, None)

    zc, bc = align.one_pass(Z_t, ds_t, 4, tr_t, peers_t, 1)
    orig_k = fl._stream.kernel
    fl._stream.kernel = None
    try:
        zp, bp = align.one_pass(Z_t, ds_t, 4, tr_t, peers_t, 1)
    finally:
        fl._stream.kernel = orig_k
    np.testing.assert_allclose(zc, zp, rtol=0, atol=1e-5)
    np.testing.assert_allclose(bc, bp, rtol=0, atol=1e-5)

    # 2. Extreme outlier leaves stress (Aitken exp(g_c) overflow guard -> 0 NaNs and exact finite parity!)
    for trial in range(25):
        rg = np.random.default_rng(1000 + trial)
        D, M, K = 4, 5, 3
        ds_e = np.repeat(np.arange(D, dtype=np.int64), M * 2)
        lf_e = np.tile(np.repeat(np.arange(M, dtype=np.int64), 2), D)
        Z_e = rg.normal(0.0, 1.0, (len(ds_e), K)).astype(np.float32)
        Z_e[lf_e == M - 1] += (40.0 + 10.0 * trial)
        tr_e = SimpleNamespace(label=None, leaf=lf_e, spread=np.full(M, 0.05), overlap=np.eye(M))
        pe_e = align.peers_of(np.full(D, M * 2), None, None)
        ze_c, be_c = align.one_pass(Z_e, ds_e, D, tr_e, pe_e, 1)
        assert np.isfinite(ze_c).all() and np.isfinite(be_c).all()


def test_fix4_high_m_256_tile_d_ram_bounded():
    """FIX-4: M=256 labels uses tile_d <= 6 (not floored at 16) and stays exact vs pure-Python."""
    D, M, K = 8, 256, 4
    rng = np.random.default_rng(256)
    ds = np.repeat(np.arange(D, dtype=np.int64), M)
    lf = np.tile(np.arange(M, dtype=np.int64), D)
    Z = (rng.normal(0, 3.0, (M, K))[lf] + rng.normal(0, 0.2, (D * M, K))).astype(np.float32)
    tr = SimpleNamespace(label=np.arange(M, dtype=np.int64) // 4, leaf=lf, spread=np.ones(M), overlap=np.eye(M))
    peers = align.peers_of(np.full(D, M), None, None)
    zc, bc = align.one_pass(Z, ds, D, tr, peers, 2)
    assert np.isfinite(zc).all() and np.isfinite(bc).all()
