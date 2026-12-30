"""Expert workflow P0/P1/P2 contract tests (FL-01..FL-05, FL-07..FL-10)."""
from __future__ import annotations

import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import fulcrum as fl
from fulcrum import FulcrumResult
from fulcrum._packed import CompactCSR
from fulcrum.quantize import _cpu_worker_budget


def _make_cohort(seed: int = 0, D: int = 12, per: int = 80, K: int = 8, G: int = 120, depth_ratio: float = 1.0, planted_da: float = 1.0):
    rng = np.random.default_rng(seed)
    cents = rng.normal(0.0, 1.0, (3, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 7.0
    rates = np.exp(rng.normal(-4.2, 0.8, G))
    rates /= rates.sum()
    Zl, Cl, dl, cl = [], [], [], []
    for d in range(D):
        is_case = d >= D // 2
        probs = np.array([planted_da, 1.0, 1.0]) if is_case else np.array([1.0, 1.0, 1.0])
        probs /= probs.sum()
        ass = rng.choice(3, per, p=probs)
        Zl.append((cents[ass] + rng.normal(0.0, 0.9, (per, K))).astype(np.float32))
        c_d = rng.poisson(rates[None, :] * 1500.0, (per, G)).astype(np.int32)
        if is_case and depth_ratio != 1.0:
            c_d = rng.binomial(c_d, 1.0 / depth_ratio).astype(np.int32)
        Cl.append(c_d)
        dl.append(np.full(per, f"D{d:02d}"))
        cl.append(np.full(per, "case" if is_case else "ctrl"))
    Z = np.vstack(Zl)
    X = sp.csr_matrix(np.vstack(Cl))
    obs = pd.DataFrame({
        "donor": np.concatenate(dl),
        "cond": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
    })
    return Z, X, obs


def test_fl01_high_core_budget_and_n_threads_determinism(monkeypatch):
    """FL-01: _cpu_worker_budget removes artificial 16-core cap and n_threads= is honored with 0-flip determinism."""
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(128)), raising=False)
    monkeypatch.delenv("OMP_THREAD_LIMIT", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    monkeypatch.delenv("FULCRUM_NUM_THREADS", raising=False)
    assert _cpu_worker_budget() == 64
    monkeypatch.setenv("OMP_NUM_THREADS", "128")
    assert _cpu_worker_budget() == 128
    assert _cpu_worker_budget(n_threads=48) == 48
    monkeypatch.setenv("OMP_THREAD_LIMIT", "2")
    assert _cpu_worker_budget() == 2
    monkeypatch.delenv("OMP_THREAD_LIMIT", raising=False)

    Z, X, obs = _make_cohort(seed=101, D=8, per=60, planted_da=3.0)
    a = ad.AnnData(X=X, obs=obs, obsm={"X_pca": Z})
    r1 = fl.fit(a, design="~ cond", sample_key="donor", contrast="cond", n_threads=1, seed=0, device="cpu")
    r4 = fl.fit(a, design="~ cond", sample_key="donor", contrast="cond", n_threads=4, seed=0, device="cpu")
    assert int(np.sum(r1.da_sig != r4.da_sig)) == 0
    assert float(np.max(np.abs(r1.da_fdr - r4.da_fdr))) == 0.0


def test_fl02_scanpy_anndata_auto_detects_raw_counts_for_depth_and_state():
    """FL-02: Standard Scanpy AnnData (log1p in X, raw counts in layers['counts'] or raw.X) auto-selects raw counts with warning."""
    Z, X_raw, obs = _make_cohort(seed=202, D=12, per=90, G=120, depth_ratio=3.0, planted_da=1.0)
    X_log = X_raw.astype(np.float32).copy()
    tot = np.maximum(np.asarray(X_log.sum(axis=1)).ravel(), 1.0)
    X_log = sp.diags(1e4 / tot) @ X_log
    X_log.data = np.log1p(X_log.data)
    # Build standard Scanpy object: log1p in X + uns['log1p'], raw integer counts in layers['counts']
    a = ad.AnnData(X=X_log.tocsr(), obs=obs.copy(), obsm={"X_pca": Z})
    a.uns["log1p"] = {"base": None}
    a.layers["counts"] = X_raw.copy()

    # 1. Default layer=None, test_intrinsic=False MUST auto-select layers['counts'] for depth equalization!
    with warnings.catch_warnings(record=True) as w1:
        warnings.simplefilter("always")
        r_da = fl.fit(a, design="~ cond", sample_key="donor", contrast="cond", seed=0, device="cpu")
    assert any("counts" in str(w.message) for w in w1), [str(w.message) for w in w1]
    r_da_expl = fl.fit(a, design="~ cond", sample_key="donor", contrast="cond", layer="counts", seed=0, device="cpu")
    assert float(np.max(np.abs(r_da.da_fdr - r_da_expl.da_fdr))) == 0.0
    assert not r_da.da_sig.any()

    # 2. layer=None, test_intrinsic=True MUST auto-select layers['counts'] instead of skipping!
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        r_st = fl.fit(a, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, seed=0, device="cpu")
    assert any("counts" in str(w.message) for w in w2)
    assert r_st.states is not None and r_st.state_fdr is not None and not r_st.intrinsic_skipped_non_count
    r_st_expl = fl.fit(a, design="~ cond", sample_key="donor", contrast="cond", layer="counts", test_intrinsic=True, seed=0, device="cpu")
    assert float(np.max(np.abs(r_st.state_fdr - r_st_expl.state_fdr))) == 0.0

    # 3. Also falls back to adata.raw.X when layers['counts'] is absent!
    a_raw = ad.AnnData(X=X_log.tocsr(), obs=obs.copy(), obsm={"X_pca": Z})
    a_raw.uns["log1p"] = {"base": None}
    a_raw.raw = ad.AnnData(X=X_raw.copy(), obs=obs.copy())
    with warnings.catch_warnings(record=True) as w3:
        warnings.simplefilter("always")
        r_raw = fl.fit(a_raw, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, seed=0, device="cpu")
    assert any("raw.X" in str(w.message) for w in w3)
    assert r_raw.states is not None and not r_raw.intrinsic_skipped_non_count
    assert float(np.max(np.abs(r_raw.state_fdr - r_st_expl.state_fdr))) == 0.0


def test_fl03_backed_exporters_nhood_anndata_and_save_load(tmp_path):
    """FL-03: Backed AnnData fit exports clean obs/counts/AnnData/nhood AnnData and round-trips losslessly via save()/load()."""
    Z, X, obs = _make_cohort(seed=303, D=10, per=70, G=100, planted_da=3.0)
    h5 = tmp_path / "cohort.h5ad"
    ad.AnnData(X=X, obs=obs, obsm={"X_pca": Z}).write_h5ad(h5)

    ab = ad.read_h5ad(h5, backed="r")
    try:
        res = fl.fit(ab, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, seed=0, device="cpu")
        obs_df = res.to_obs_df(index=ab.obs_names)
        assert len(obs_df) == ab.n_obs
        for col in ("fulcrum_da_lfc", "fulcrum_da_fdr", "fulcrum_da_sig", "fulcrum_da_score", "fulcrum_leaf_id", "fulcrum_state_fdr"):
            assert col in obs_df.columns
        np.testing.assert_array_equal(obs_df["fulcrum_da_fdr"].to_numpy(), res.da_fdr)

        dlc = res.donor_leaf_counts()
        assert dlc.shape == (10, res.n_leaves)
        np.testing.assert_allclose(dlc.to_numpy(), res.manifold.C_leaf)

        out_ad = res.to_anndata(ab)
        assert not out_ad.isbacked and out_ad.n_obs == ab.n_obs
        assert "fulcrum" in out_ad.uns and "fulcrum_da_fdr" in out_ad.obs

        nh = res.to_nhood_anndata()
        assert nh.shape == (10, res.n_leaves)
        assert "nhood_connectivities" in nh.varp
        assert nh.varp["nhood_connectivities"].shape == (res.n_leaves, res.n_leaves)
        assert "lfc_log2" in nh.var.columns and "fdr" in nh.var.columns
        # TD-405: HDF5 write_h5ad -> read_h5ad round-trip on both to_anndata() and to_nhood_anndata()!
        out_ad.write_h5ad(tmp_path / "out_ad.h5ad")
        assert ad.read_h5ad(tmp_path / "out_ad.h5ad").n_obs == ab.n_obs
        nh.write_h5ad(tmp_path / "nh.h5ad")
        assert ad.read_h5ad(tmp_path / "nh.h5ad").shape == (10, res.n_leaves)

        save_dir = tmp_path / "saved_res"
        res.save(save_dir)
        loaded = FulcrumResult.load(save_dir)
        np.testing.assert_array_equal(loaded.da_fdr, res.da_fdr)
        np.testing.assert_array_equal(loaded.da_lfc, res.da_lfc)
        np.testing.assert_array_equal(loaded.da_sig, res.da_sig)
        np.testing.assert_array_equal(loaded.state_fdr, res.state_fdr)
        np.testing.assert_allclose(loaded.manifold.C_leaf, res.manifold.C_leaf)
        assert loaded.input_sha256 == res.input_sha256
        assert loaded.n_leaves == res.n_leaves
        assert len(loaded.leaf_table) == len(res.leaf_table)
        if res.states is not None:
            pd.testing.assert_frame_equal(loaded.gene_table(top_n=10), res.gene_table(top_n=10))
    finally:
        ab.file.close()


def test_fl04_multifile_pbx_rotated_latents_recompute_shared_pca(tmp_path):
    """FL-04: Multi-file .pbx with independently rotated per-file X_latent refuses stacking by default and yields 0 false DA on null."""
    from tests.test_pbx import write_synthetic_pbx
    Z, X, obs = _make_cohort(seed=404, D=12, per=70, G=120, planted_da=1.0)
    rng = np.random.default_rng(404)
    Q, _ = np.linalg.qr(rng.normal(size=(Z.shape[1], Z.shape[1])))
    m1 = obs["cond"].to_numpy() == "ctrl"
    m2 = ~m1
    p1, p2 = tmp_path / "ctrl.pbx", tmp_path / "case.pbx"
    gnames = np.array([f"G{i:03d}" for i in range(X.shape[1])])
    is_dbl = np.zeros(len(obs), dtype=bool); is_dbl[::17] = True
    dbl_p = np.linspace(0.01, 0.99, len(obs), dtype=np.float32)
    write_synthetic_pbx(p1, X[m1], list(gnames), {"donor": obs["donor"].to_numpy()[m1], "cond": obs["cond"].astype(str).to_numpy()[m1], "is_doublet": is_dbl[m1], "doublet_prob": dbl_p[m1]}, latent=Z[m1])
    write_synthetic_pbx(p2, X[m2], list(gnames), {"donor": obs["donor"].to_numpy()[m2], "cond": obs["cond"].astype(str).to_numpy()[m2], "is_doublet": is_dbl[m2], "doublet_prob": dbl_p[m2]}, latent=(Z[m2] @ Q).astype(np.float32))
    # TD-404: read_pbx preserves cell/is_doublet & cell/doublet_prob non-destructively (0 cells dropped)!
    ad_pbx = fl.read_pbx([p1, p2], as_anndata=True)
    assert ad_pbx.n_obs == len(obs) and "is_doublet" in ad_pbx.obs and "doublet_prob" in ad_pbx.obs
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        r = fl.fit([p1, p2], design="~ cond", sample_key="donor", contrast="cond", seed=0, device="cpu")
    assert any("separate" in str(w.message).lower() for w in wrec)
    assert not r.da_sig.any()


def test_fl05_backed_csc_ingest_bit_exact_and_fast(tmp_path):
    """FL-05: Backed HDF5 CSC ingest uses sequential 2-pass column scan and matches backed CSR bit-for-bit."""
    rng = np.random.default_rng(505)
    N, G = 4000, 1200
    X_csr = sp.random(N, G, density=0.05, format="csr", random_state=rng, dtype=np.float32)
    X_csr.data = rng.integers(1, 20, size=X_csr.nnz).astype(np.int32)
    X_csc = X_csr.tocsc()

    p_csr, p_csc = tmp_path / "csr.h5ad", tmp_path / "csc.h5ad"
    ad.AnnData(X=X_csr).write_h5ad(p_csr)
    ad.AnnData(X=X_csc).write_h5ad(p_csc)

    a_csr = ad.read_h5ad(p_csr, backed="r")
    a_csc = ad.read_h5ad(p_csc, backed="r")
    try:
        pk_csr, nc1, _ = CompactCSR.ingest_backed(a_csr.X, chunk_rows=512)
        class _NoRowSliceCSC:
            def __init__(self, inner): self._inner = inner; self.shape = inner.shape; self.group = inner.group
            def __getitem__(self, key): raise AssertionError("CSC fast-path must never call row-slicing X[r0:r1]!")
        pk_csc, nc2, _ = CompactCSR.ingest_backed(_NoRowSliceCSC(a_csc.X), chunk_rows=512)
        assert not nc1 and not nc2 and pk_csr is not None and pk_csc is not None
        np.testing.assert_array_equal(pk_csc._orig_indptr, pk_csr._orig_indptr)
        np.testing.assert_array_equal(pk_csc._orig_esc_ptr, pk_csr._orig_esc_ptr)
        np.testing.assert_array_equal(pk_csc._q, pk_csr._q)
        np.testing.assert_array_equal(pk_csc._dc, pk_csr._dc)
        np.testing.assert_array_equal(pk_csc._dx, pk_csr._dx)
        np.testing.assert_array_equal(pk_csc.row_totals, pk_csr.row_totals)
        np.testing.assert_array_equal(pk_csc.row_pos, pk_csr.row_pos)
        np.testing.assert_array_equal(pk_csc.cell_h0, pk_csr.cell_h0)
        np.testing.assert_array_equal(pk_csc.raw_gene_sum, pk_csr.raw_gene_sum)
    finally:
        a_csr.file.close()
        a_csc.file.close()


def test_fl07_many_fine_labels_exceeding_effective_depth_do_not_crash():
    """FL-07: Passing 60 cell types on a cohort with 45 cells/donor abstains/keeps sparse types gracefully without ValueError."""
    Z, _, obs = _make_cohort(seed=707, D=10, per=45, K=6, G=20)
    rng = np.random.default_rng(707)
    obs["cell_type"] = np.array([f"CT_{i:02d}" for i in rng.integers(0, 60, size=len(obs))])
    a = ad.AnnData(X=np.zeros((len(obs), 2), dtype=np.float32), obs=obs, obsm={"X_pca": Z})
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        res = fl.fit(a, design="~ cond", sample_key="donor", contrast="cond", label_key="cell_type", seed=0, device="cpu")
    assert res.n_leaves >= 1 and np.all(np.isfinite(res.da_fdr))


def test_fl08_and_fl10_use_rep_nan_sample_patsy_literals_and_wide_obs():
    """FL-08 & FL-10: X_pca_harmony auto-detect, empty-obsm auto-PCA, NaN sample_key ValueError, Patsy string literals, and wide-obs subsetting."""
    Z, X, obs = _make_cohort(seed=808, D=8, per=50, K=6, G=80, planted_da=1.0)
    # 1. X_pca_harmony auto-detect + Patsy literal 'ctrl' colliding with an obs column named 'ctrl' that varies within donor!
    obs1 = obs.copy()
    obs1["ctrl"] = np.arange(len(obs1))  # varies per cell; MUST NOT be treated as a design covariate!
    for j in range(60):
        obs1[f"unused_qc_{j}"] = np.arange(len(obs1), dtype=np.float32)  # wide unused obs
    a1 = ad.AnnData(X=X, obs=obs1, obsm={"X_pca_harmony": Z})
    r1 = fl.fit(a1, design="~ C(cond, Treatment(reference='ctrl'))", sample_key="donor", contrast="cond", seed=0, device="cpu")
    assert r1.n_leaves >= 1

    # 2. Empty obsm with raw counts auto-computes PCA!
    a2 = ad.AnnData(X=X, obs=obs.copy())
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        r2 = fl.fit(a2, design="~ cond", sample_key="donor", contrast="cond", seed=0, device="cpu")
    assert r2.n_leaves >= 1 and any("pca" in str(w.message).lower() for w in w2)

    # 3. NaN in sample_key raises explicit ValueError mentioning NaN!
    obs_nan = obs.copy()
    obs_nan.loc[obs_nan.index[0], "donor"] = np.nan
    a_nan = ad.AnnData(X=X, obs=obs_nan, obsm={"X_pca": Z})
    with pytest.raises(ValueError, match="(?i)nan|missing"):
        fl.fit(a_nan, design="~ cond", sample_key="donor", contrast="cond", seed=0, device="cpu")


def test_fl09_cli_entrypoint_runs_end_to_end(tmp_path):
    """FL-09: `python -m fulcrum.cli fit ...` writes leaf_table.tsv, obs.tsv, and saved result directory."""
    Z, X, obs = _make_cohort(seed=909, D=8, per=50, K=6, G=80, planted_da=3.0)
    h5 = tmp_path / "in.h5ad"
    out_dir = tmp_path / "out"
    ad.AnnData(X=X, obs=obs, obsm={"X_pca": Z}).write_h5ad(h5)

    p = subprocess.run(
        [sys.executable, "-m", "fulcrum.cli", "fit", str(h5),
         "--design", "~ cond", "--sample-key", "donor", "--contrast", "cond",
         "--n-threads", "2", "-o", str(out_dir)],
        capture_output=True, text=True, check=False,
    )
    assert p.returncode == 0, p.stdout + "\n" + p.stderr
    assert (out_dir / "leaf_table.tsv").exists()
    assert (out_dir / "obs.tsv").exists()
    loaded = FulcrumResult.load(out_dir / "result")
    assert loaded.n_leaves >= 1 and len(loaded.da_fdr) == len(obs)


def test_openblas_1_vs_4_thread_determinism_with_depth_equalization(tmp_path):
    """Varying OMP_NUM_THREADS/OPENBLAS_NUM_THREADS (1 vs 4) yields exact 0 leaf/DA/State flips with raw counts."""
    script = tmp_path / "run_det.py"
    script.write_text(
        "import sys, numpy as np, pandas as pd, scipy.sparse as sp, fulcrum as fl\n"
        "rng = np.random.default_rng(707)\n"
        "D, per, K, G = 12, 60, 12, 120\n"
        "N = D * per\n"
        "don = np.repeat(np.arange(D), per)\n"
        "cl = rng.integers(0, 3, size=N)\n"
        "Z = (rng.normal(0, 4.0, (3, K))[cl] + rng.normal(0, 0.7, (N, K))).astype(np.float32)\n"
        "lam = np.where(don >= D // 2, 1.8, 1.0)[:, None]\n"
        "X = sp.csr_matrix(rng.poisson(lam * 1.5, size=(N, G)).astype(np.int32))\n"
        "sids = np.array([f'D{d:02d}' for d in don])\n"
        "meta = pd.DataFrame({'cond': ['ctrl']*(D//2) + ['case']*(D//2)}, index=[f'D{d:02d}' for d in range(D)])\n"
        "r = fl.fit_arrays(Z, sids, meta, design='~ cond', contrast='cond', X_expr=X, test_intrinsic=True, seed=0, device='cpu')\n"
        "np.savez(sys.argv[1], da_sig=r.da_sig, da_fdr=r.da_fdr, st_sig=r.state_sig, st_fdr=r.state_fdr, n_leaves=np.array([r.n_leaves]))\n",
        encoding="utf-8",
    )
    outs = {}
    for nt in ("1", "4"):
        oz = tmp_path / f"t{nt}.npz"
        env = {**os.environ, "OMP_NUM_THREADS": nt, "OPENBLAS_NUM_THREADS": nt, "MKL_NUM_THREADS": nt}
        subprocess.run([sys.executable, str(script), str(oz)], env=env, check=True)
        outs[nt] = np.load(oz)
    assert int(outs["1"]["n_leaves"][0]) == int(outs["4"]["n_leaves"][0])
    assert int(np.sum(outs["1"]["da_sig"] != outs["4"]["da_sig"])) == 0
    assert int(np.sum(outs["1"]["st_sig"] != outs["4"]["st_sig"])) == 0
    assert float(np.max(np.abs(outs["1"]["da_fdr"] - outs["4"]["da_fdr"]))) == 0.0
    assert float(np.max(np.abs(outs["1"]["st_fdr"] - outs["4"]["st_fdr"]))) == 0.0


def test_ingest_backed_inmemory_unsorted_duplicate_csc_does_not_mutate_caller():
    """CompactCSR.ingest_backed on an in-memory unsorted/duplicate int32 CSC must not mutate caller buffers and must match X.tocsr()."""
    from fulcrum._packed import CompactCSR

    # Deliberately unsorted row indices with duplicate (row, col) entries in int32 CSC
    data = np.array([2, 3, 1, 4, 5, 2, 1, 3], dtype=np.int32)
    indices = np.array([3, 1, 3, 0, 2, 2, 1, 0], dtype=np.int32)
    indptr = np.array([0, 3, 5, 8], dtype=np.int32)
    X = sp.csc_matrix((data, indices, indptr), shape=(4, 3), dtype=np.int32)
    assert not X.has_sorted_indices or not X.has_canonical_format

    snap_data = X.data.copy()
    snap_indices = X.indices.copy()
    snap_indptr = X.indptr.copy()
    expected = X.copy().tocsr()
    expected.sum_duplicates()
    expected.eliminate_zeros()

    packed, skipped, reason = CompactCSR.ingest_backed(X)
    assert not skipped and packed is not None, reason
    # Caller arrays must be 100% byte-identical!
    np.testing.assert_array_equal(X.data, snap_data)
    np.testing.assert_array_equal(X.indices, snap_indices)
    np.testing.assert_array_equal(X.indptr, snap_indptr)
    # Reconstructed rows must match canonical X.tocsr() bit-for-bit!
    got = packed[np.arange(X.shape[0], dtype=np.int64)].toarray()
    np.testing.assert_array_equal(got, expected.toarray())


def test_cli_rejects_invalid_align_force_option():
    """CLI --align accepts only 'auto' and 'none' (matching api.py) and rejects 'force' cleanly."""
    from fulcrum.cli import _build_parser

    parser = _build_parser()
    for good in ("auto", "none"):
        ns = parser.parse_args(["fit", "in.h5ad", "--design", "~cond", "--sample-key", "donor", "--align", good, "-o", "out"])
        assert ns.align == good
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["fit", "in.h5ad", "--design", "~cond", "--sample-key", "donor", "--align", "force", "-o", "out"])
    assert exc.value.code == 2
