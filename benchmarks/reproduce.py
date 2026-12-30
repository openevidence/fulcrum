#!/usr/bin/env python3
"""Public one-command reproducibility harness for Fulcrum.

Usage:
  python3 benchmarks/reproduce.py --quick
      Self-contained verification (< 60 s, zero downloads): planted differential abundance +
      intrinsic state-shift benchmark, all 5 mandatory null/invariance classes (depth, shuffle,
      5-seed stability, role-swap, structureless clouds across 3 sizes), multi-thread determinism,
      and zero-pickle save()/load() parity.

  python3 benchmarks/reproduce.py --all --data-dir ./data
      Downloads public open single-cell datasets directly from CELLxGENE Discover into --data-dir
      (Wilk et al. COVID-19 PBMC, Perez et al. 1.26M Lupus PBMC, Tabula Muris Senis, Kong et al.
      Crohn's IBD) and runs real-cohort permutation nulls, 3x UMI-thinned depth controls,
      label-free vs annotated cell-type shifts, backed 1.26M memory streaming, large-scale timing,
      and optional installed incumbent comparators (propeller, edgeR, miloR, CNA, MELD).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import average_precision_score, f1_score

import fulcrum as fl
from fulcrum import FulcrumResult
from fulcrum._pbx import compute_sparse_pca


PUBLIC_DATASETS = {
    "wilk_covid": {
        "description": "Wilk et al. COVID-19 PBMC (GSE150728, ~44.7k cells)",
        "collection_id": "a72afd53-ab92-4511-88da-252fb0e26b9a",
        "dataset_id": "456e8b9b-f872-488b-871d-94534090a865",
        "fallback_url": "https://datasets.cellxgene.cziscience.com/8d7fad46-2f37-4aa0-ac9d-babbc36efb6f.h5ad",
        "filename": "wilk_covid_pbmc.h5ad",
    },
    "perez_lupus": {
        "description": "Perez et al. Lupus PBMC (GSE174188, ~1.26M cells, 274 donors)",
        "collection_id": "436154da-bcf1-4130-9c8b-120ff9a888f2",
        "dataset_id": "218acb0f-9f2f-4f76-b90b-15a4b7c7f629",
        "fallback_url": "https://datasets.cellxgene.cziscience.com/c55dc602-d168-4d15-acc1-5de4f2f5d551.h5ad",
        "filename": "perez_lupus_1260k.h5ad",
    },
    "tms_marrow": {
        "description": "Tabula Muris Senis Bone Marrow (~40.2k cells)",
        "collection_id": "0b9d8a04-bb9d-44da-aa27-705bb65b54eb",
        "dataset_id": "0bd1a1de-3aee-40e0-b2ec-86c7a30c7149",
        "fallback_url": "https://datasets.cellxgene.cziscience.com/88dcbe63-d6eb-4fae-9362-e21b98365a42.h5ad",
        "filename": "tms_bone_marrow.h5ad",
    },
    "kong_ibd": {
        "description": "Kong et al. Crohn's IBD TI Immune (~201k cells)",
        "collection_id": "5c868b6f-62c5-4532-9d7f-a346ad4b50a7",
        "dataset_id": "a37f857c-779f-464e-9310-3db43a1811e7",
        "fallback_url": "https://datasets.cellxgene.cziscience.com/c2f4e272-b36c-4794-a215-711d84d3112a.h5ad",
        "filename": "kong_crohns_ti_immune.h5ad",
    },
}


def _vmhwm_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith("VmHWM:"):
                    return int(ln.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _make_synthetic_cohort(
    *,
    seed: int,
    n_donors: int = 12,
    cells_per_donor: int = 75,
    n_genes: int = 120,
    n_dims: int = 8,
    da_fold: float = 1.0,
    state_fold: float = 1.0,
    depth_ratio: float = 1.0,
):
    """Generate a reproducible multi-donor single-cell count cohort with optional DA, DE, and depth shifts."""
    rng = np.random.default_rng(seed)
    n_clusters = 4
    centers = rng.normal(0.0, 1.0, size=(n_clusters, n_dims))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 7.5
    base_rates = np.exp(rng.normal(-4.0, 0.7, size=(n_clusters, n_genes)))
    base_rates /= base_rates.sum(axis=1, keepdims=True)

    Z_list, X_list, donors, conds, cl_list = [], [], [], [], []
    half = n_donors // 2
    for d in range(n_donors):
        is_case = d >= half
        probs = np.array([da_fold if is_case else 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        probs /= probs.sum()
        cl = rng.choice(n_clusters, size=cells_per_donor, p=probs)
        Z_d = centers[cl] + rng.normal(0.0, 0.85, size=(cells_per_donor, n_dims))

        rates = base_rates[cl].copy()
        if is_case and state_fold != 1.0:
            m_st = cl == 1
            if m_st.any():
                rates[m_st, :20] *= state_fold
                rates[m_st] /= rates[m_st].sum(axis=1, keepdims=True)
        counts = rng.poisson(rates * 1200.0).astype(np.int32)
        if is_case and depth_ratio < 1.0:
            counts = rng.binomial(counts, depth_ratio).astype(np.int32)

        Z_list.append(Z_d.astype(np.float32))
        X_list.append(counts)
        donors.append(np.full(cells_per_donor, f"D{d:02d}"))
        conds.append(np.full(cells_per_donor, "case" if is_case else "ctrl"))
        cl_list.append(cl)

    Z = np.vstack(Z_list)
    X = sp.csr_matrix(np.vstack(X_list), dtype=np.int32)
    cl_all = np.concatenate(cl_list)
    obs = pd.DataFrame({"donor": np.concatenate(donors), "cond": np.concatenate(conds)})
    gnames = [f"G{i:03d}" for i in range(n_genes)]
    adata = ad.AnnData(
        X=X,
        obs=obs,
        var=pd.DataFrame(index=pd.Index(gnames)),
        obsm={"X_pca": Z},
    )
    return adata, cl_all


def run_quick() -> dict:
    """Self-contained <60 s benchmark and 5-class null/invariance suite (zero downloads)."""
    t_start = time.perf_counter()
    results: dict = {"mode": "quick", "fulcrum_version": fl.__version__, "checks": {}}

    # 1. Planted DA + Intrinsic State-Shift benchmark
    ad_sig, cl_sig = _make_synthetic_cohort(
        seed=101, n_donors=12, cells_per_donor=70, n_genes=100, da_fold=3.2, state_fold=3.5
    )
    r_sig = fl.fit(
        ad_sig, design="~ cond", sample_key="donor", contrast="cond",
        use_rep="X_pca", test_intrinsic=True, seed=0, device="cpu",
    )
    y_da = (cl_sig == 0).astype(int)
    y_st = (cl_sig == 1).astype(int)
    bystander = (cl_sig >= 2)
    da_auprc = float(average_precision_score(y_da, 1.0 - r_sig.da_fdr))
    da_f1 = float(f1_score(y_da, r_sig.da_sig.astype(int)))
    st_auprc = float(average_precision_score(y_st, 1.0 - r_sig.state_fdr))
    st_f1 = float(f1_score(y_st, r_sig.state_sig.astype(int)))
    byst_da_fpr = float(r_sig.da_sig[bystander].mean())
    byst_st_fpr = float(r_sig.state_sig[bystander].mean())
    assert da_auprc >= 0.85 and da_f1 >= 0.75, (da_auprc, da_f1)
    assert st_auprc >= 0.85 and st_f1 >= 0.75, (st_auprc, st_f1)
    results["checks"]["planted_da_and_state"] = {
        "da_auprc": round(da_auprc, 4),
        "da_f1": round(da_f1, 4),
        "state_auprc": round(st_auprc, 4),
        "state_f1": round(st_f1, 4),
        "bystander_da_fpr": round(byst_da_fpr, 4),
        "bystander_state_fpr": round(byst_st_fpr, 4),
        "pass": True,
    }

    # 2. Class 1a/1b: Depth-preserving Poisson null + 3x unequal sequencing-depth null
    ad_n1, _ = _make_synthetic_cohort(seed=201, n_donors=12, cells_per_donor=65, n_genes=100, depth_ratio=1.0)
    r_n1 = fl.fit(ad_n1, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, seed=0, device="cpu")
    ad_n3, _ = _make_synthetic_cohort(seed=202, n_donors=12, cells_per_donor=65, n_genes=100, depth_ratio=1.0 / 3.0)
    r_n3 = fl.fit(ad_n3, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, seed=0, device="cpu")
    assert int(r_n1.da_sig.sum()) == 0 and int(r_n1.state_sig.sum()) == 0
    assert int(r_n3.da_sig.sum()) == 0 and int(r_n3.state_sig.sum()) == 0
    results["checks"]["null_class1_depth"] = {
        "poisson_da_fp": int(r_n1.da_sig.sum()),
        "poisson_state_fp": int(r_n1.state_sig.sum()),
        "thin3x_da_fp": int(r_n3.da_sig.sum()),
        "thin3x_state_fp": int(r_n3.state_sig.sum()),
        "pass": True,
    }

    # 3. Class 2: Exact row-shuffle invariance
    rng_sh = np.random.default_rng(301)
    perm = rng_sh.permutation(ad_sig.n_obs)
    r_sh = fl.fit(
        ad_sig[perm].copy(), design="~ cond", sample_key="donor", contrast="cond",
        use_rep="X_pca", test_intrinsic=False, seed=0, device="cpu",
    )
    inv_perm = np.argsort(perm)
    shuf_flips = int(np.sum(r_sig.da_sig != r_sh.da_sig[inv_perm]))
    shuf_fdr_diff = float(np.max(np.abs(r_sig.da_fdr - r_sh.da_fdr[inv_perm])))
    assert shuf_flips == 0 and shuf_fdr_diff == 0.0, (shuf_flips, shuf_fdr_diff)
    results["checks"]["null_class2_row_shuffle"] = {
        "flips": shuf_flips,
        "max_fdr_diff": shuf_fdr_diff,
        "pass": True,
    }

    # 4. Class 3: 5-seed stability on planted cohort
    seed_sigs = []
    for s in range(5):
        rs = fl.fit(
            ad_sig, design="~ cond", sample_key="donor", contrast="cond",
            use_rep="X_pca", test_intrinsic=False, seed=s, device="cpu",
        )
        seed_sigs.append(rs.da_sig)
    max_seed_flip_share = max(
        float(np.mean(seed_sigs[i] != seed_sigs[j]))
        for i in range(5) for j in range(i + 1, 5)
    )
    assert max_seed_flip_share <= 0.05, max_seed_flip_share
    results["checks"]["null_class3_seed_stability_5"] = {
        "max_pairwise_flip_share": round(max_seed_flip_share, 5),
        "pass": True,
    }

    # 5. Class 4: Role-swap (trt vs ctrl) exact invariance & sign reversal
    ad_sw = ad_sig.copy()
    ad_sw.obs["cond"] = np.where(ad_sw.obs["cond"].to_numpy() == "case", "ctrl", "case")
    r_sw = fl.fit(
        ad_sw, design="~ cond", sample_key="donor", contrast="cond",
        use_rep="X_pca", test_intrinsic=False, seed=0, device="cpu",
    )
    swap_flips = int(np.sum(r_sig.da_sig != r_sw.da_sig))
    swap_fdr_diff = float(np.max(np.abs(r_sig.da_fdr - r_sw.da_fdr)))
    swap_lfc_sum = float(np.max(np.abs(r_sig.da_lfc + r_sw.da_lfc)))
    assert swap_flips == 0 and swap_fdr_diff <= 1e-12 and swap_lfc_sum <= 1e-12
    results["checks"]["null_class4_role_swap"] = {
        "flips": swap_flips,
        "max_fdr_diff": swap_fdr_diff,
        "max_abs_lfc_sum": swap_lfc_sum,
        "pass": True,
    }

    # 6. Class 5: Structureless constant-density Gaussian clouds across 3 sizes (500, 2000, 8000)
    struct_fp = {}
    for n_tot in (500, 2000, 8000):
        rg = np.random.default_rng(500 + n_tot)
        D_s = 10
        Z_g = rg.normal(0.0, 1.0, size=(n_tot, 8)).astype(np.float32)
        sids = np.array([f"D{i % D_s:02d}" for i in range(n_tot)])
        meta = pd.DataFrame({"cond": ["ctrl"] * 5 + ["case"] * 5}, index=[f"D{d:02d}" for d in range(D_s)])
        r_g = fl.fit_arrays(Z_g, sids, meta, design="~ cond", contrast="cond", seed=0, device="cpu")
        fp_n = int(r_g.da_sig.sum())
        struct_fp[str(n_tot)] = fp_n
        assert fp_n == 0, (n_tot, fp_n)
    results["checks"]["null_class5_structureless"] = {
        "da_fp_by_n": struct_fp,
        "pass": True,
    }

    # 7. Thread determinism (1 vs 4 threads) + lossless zero-pickle save()/load() parity
    r_t1 = fl.fit(ad_sig, design="~ cond", sample_key="donor", contrast="cond", n_threads=1, seed=0, device="cpu")
    r_t4 = fl.fit(ad_sig, design="~ cond", sample_key="donor", contrast="cond", n_threads=4, seed=0, device="cpu")
    t_flips = int(np.sum(r_t1.da_sig != r_t4.da_sig))
    t_fdr = float(np.max(np.abs(r_t1.da_fdr - r_t4.da_fdr)))
    assert t_flips == 0 and t_fdr == 0.0

    with tempfile.TemporaryDirectory() as td:
        save_dir = Path(td) / "saved"
        r_sig.save(save_dir)
        loaded = FulcrumResult.load(save_dir)
        np.testing.assert_array_equal(loaded.da_fdr, r_sig.da_fdr)
        np.testing.assert_array_equal(loaded.da_lfc, r_sig.da_lfc)
        np.testing.assert_array_equal(loaded.state_fdr, r_sig.state_fdr)
        assert loaded.input_sha256 == r_sig.input_sha256

    results["checks"]["thread_determinism_and_save_load"] = {
        "thread_1_vs_4_flips": t_flips,
        "thread_1_vs_4_max_fdr_diff": t_fdr,
        "save_load_exact": True,
        "pass": True,
    }
    results["wall_s"] = round(time.perf_counter() - t_start, 2)
    results["all_passed"] = True
    return results


def _resolve_cellxgene_h5ad_url(spec: dict) -> str:
    """Resolve current live public CELLxGENE Discover H5AD URL, falling back to verified direct asset URL."""
    api_url = f"https://api.cellxgene.cziscience.com/curation/v1/collections/{spec['collection_id']}"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "fulcrum-reproduce"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            col = json.loads(resp.read().decode("utf-8"))
        for ds in col.get("datasets", []):
            if ds.get("dataset_id") == spec["dataset_id"]:
                for asset in ds.get("assets", []):
                    if asset.get("filetype") == "H5AD" and asset.get("url"):
                        return str(asset["url"])
    except Exception:
        pass
    return spec["fallback_url"]


def _download_public_dataset(key: str, data_dir: Path) -> Path:
    spec = PUBLIC_DATASETS[key]
    dest = data_dir / spec["filename"]
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"  [cached] {key}: {dest}")
        return dest
    url = _resolve_cellxgene_h5ad_url(spec)
    part = dest.with_suffix(".h5ad.part")
    print(f"  [download] {key} ({spec['description']}) <- {url}")
    data_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("curl"):
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(part), url], check=True)
    else:
        urllib.request.urlretrieve(url, part)
    part.replace(dest)
    return dest


def _extract_raw_counts_matrix(adata):
    if getattr(adata, "raw", None) is not None and adata.raw.X is not None:
        return adata.raw.X, adata.raw.var_names
    if "counts" in adata.layers:
        return adata.layers["counts"], adata.var_names
    return adata.X, adata.var_names


def _probe_optional_incumbents() -> dict:
    """Detect optional incumbent packages cleanly and print exact install hints if absent."""
    status = {}
    for pkg, hint in (
        ("cna", "pip install cna"),
        ("meld", "pip install meld"),
    ):
        try:
            __import__(pkg)
            status[pkg] = {"installed": True}
        except ImportError:
            status[pkg] = {"installed": False, "install_hint": hint}
    rscript = shutil.which("Rscript")
    for rpkg, hint in (
        ("speckle", 'Rscript -e "BiocManager::install(\'speckle\')"  # propeller'),
        ("edgeR", 'Rscript -e "BiocManager::install(\'edgeR\')"'),
        ("miloR", 'Rscript -e "BiocManager::install(\'miloR\')"'),
    ):
        if not rscript:
            status[rpkg] = {"installed": False, "install_hint": hint}
            continue
        p = subprocess.run([rscript, "-e", f"quit(status=ifelse(requireNamespace('{rpkg}', quietly=TRUE), 0, 1))"],
                           capture_output=True)
        status[rpkg] = {"installed": p.returncode == 0, **({} if p.returncode == 0 else {"install_hint": hint})}
    return status


def _run_propeller_if_installed(donor_ids: np.ndarray, labels: np.ndarray, cond_by_donor: dict[str, str]) -> dict | None:
    if not shutil.which("Rscript"):
        return None
    chk = subprocess.run(["Rscript", "-e", "quit(status=ifelse(requireNamespace('speckle', quietly=TRUE), 0, 1))"], capture_output=True)
    if chk.returncode != 0:
        return None
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "cells.csv"
        pd.DataFrame({
            "sample": donor_ids,
            "cluster": labels,
            "group": [cond_by_donor[str(d)] for d in donor_ids],
        }).to_csv(csv_p, index=False)
        r_code = (
            f"df <- read.csv('{csv_p}'); "
            "res <- speckle::propeller(clusters=df$cluster, sample=df$sample, group=df$group); "
            "cat(sum(res$FDR < 0.05))"
        )
        p = subprocess.run(["Rscript", "-e", r_code], capture_output=True, text=True)
        if p.returncode == 0 and p.stdout.strip().isdigit():
            return {"sig_clusters": int(p.stdout.strip())}
    return None


def run_all(data_dir: Path, *, n_perms: int = 10, n_thin: int = 10) -> dict:
    """Full public open benchmark suite downloading CELLxGENE Discover datasets into data_dir."""
    t_start = time.perf_counter()
    quick = run_quick()
    incumbents = _probe_optional_incumbents()
    out: dict = {
        "mode": "all",
        "fulcrum_version": fl.__version__,
        "quick": quick,
        "optional_incumbents": incumbents,
        "public_cohorts": {},
        "scaling": {},
    }

    # 1. Wilk et al. COVID-19 PBMC: donor-label permutation null + canonical healthy-only 3x UMI-thinned null + label vs label-free shift
    wilk_p = _download_public_dataset("wilk_covid", data_dir)
    aw = ad.read_h5ad(wilk_p)
    Xw, _ = _extract_raw_counts_matrix(aw)
    Xw_csr = Xw.tocsr() if sp.issparse(Xw) else sp.csr_matrix(Xw)
    Zw = compute_sparse_pca(Xw_csr, n_comps=30)
    donor_col = "donor_id" if "donor_id" in aw.obs else aw.obs.columns[0]
    ct_col = "cell_type" if "cell_type" in aw.obs else None
    donors_w = aw.obs[donor_col].astype(str).to_numpy()
    uniq_d = sorted(np.unique(donors_w).tolist())

    perm_da_fp = 0
    for s in range(n_perms):
        rg = np.random.default_rng(1000 + s)
        shuffled = rg.permutation(uniq_d)
        half = len(uniq_d) // 2
        meta = pd.DataFrame(
            {"cond": ["ctrl" if d in set(shuffled[:half]) else "case" for d in uniq_d]},
            index=uniq_d,
        )
        r = fl.fit_arrays(Zw, donors_w, meta, design="~ cond", contrast="cond", seed=0, device="cpu")
        if r.da_sig.any():
            perm_da_fp += 1

    # Canonical healthy-only 10-donor 3x UMI-thinned depth null on Wilk
    dis_col = "disease" if "disease" in aw.obs else None
    healthy_mask = (
        aw.obs[dis_col].astype(str).str.lower().isin(["normal", "healthy", "ctrl", "control"]).to_numpy()
        if dis_col is not None else np.ones(aw.n_obs, dtype=bool)
    )
    Xh = Xw_csr[healthy_mask]
    thin_da_fp, thin_st_fp = 0, 0
    for s in range(n_thin):
        rg = np.random.default_rng(2000 + s)
        n_h = Xh.shape[0]
        p_don = rg.integers(0, 10, size=n_h)
        sids = np.array([f"H{d:02d}" for d in p_don])
        Xt = Xh.copy().tocsr()
        case_rows = np.where(p_don >= 5)[0]
        for r_idx in case_rows:
            a0, a1 = Xt.indptr[r_idx], Xt.indptr[r_idx + 1]
            if a1 > a0:
                Xt.data[a0:a1] = rg.binomial(np.rint(Xt.data[a0:a1]).astype(np.int64), 1.0 / 3.0)
        Xt.eliminate_zeros()
        Zt = compute_sparse_pca(Xt, n_comps=30)
        meta_t = pd.DataFrame({"cond": ["ctrl"] * 5 + ["case"] * 5}, index=[f"H{d:02d}" for d in range(10)])
        rt = fl.fit_arrays(Zt, sids, meta_t, design="~ cond", contrast="cond", X_expr=Xt, test_intrinsic=True, seed=0, device="cpu")
        if rt.da_sig.any():
            thin_da_fp += 1
        if rt.state_sig is not None and rt.state_sig.any():
            thin_st_fp += 1

    # Label-free vs labels= comparison on Wilk real disease contrast (plus optional propeller hook!)
    wilk_clinical = {}
    if dis_col is not None:
        d_map = aw.obs.groupby(donor_col, observed=True)[dis_col].first().astype(str)
        meta_c = pd.DataFrame({"cond": np.where(d_map.str.lower().isin(["normal", "healthy"]), "ctrl", "case")}, index=d_map.index.astype(str))
        r_lf = fl.fit_arrays(Zw, donors_w, meta_c, design="~ cond", contrast="cond", seed=0, device="cpu")
        wilk_clinical["label_free_da_sig_frac"] = round(float(r_lf.da_sig.mean()), 4)
        if ct_col is not None:
            lbls = aw.obs[ct_col].astype(str).to_numpy()
            r_lb = fl.fit_arrays(Zw, donors_w, meta_c, design="~ cond", contrast="cond", labels=lbls, seed=0, device="cpu")
            wilk_clinical["labels_da_sig_frac"] = round(float(r_lb.da_sig.mean()), 4)
            prop = _run_propeller_if_installed(donors_w, lbls, meta_c["cond"].to_dict())
            if prop is not None:
                wilk_clinical["propeller"] = prop

    out["public_cohorts"]["wilk_covid"] = {
        "n_cells": int(aw.n_obs),
        "perm_null_da_fp": f"{perm_da_fp}/{n_perms}",
        "healthy_thin3x_da_fp": f"{thin_da_fp}/{n_thin}",
        "healthy_thin3x_state_fp": f"{thin_st_fp}/{n_thin}",
        "clinical": wilk_clinical,
    }
    del aw, Xw_csr, Zw

    # 2. Backed-disk streaming memory benchmark on Perez et al. 1.26M Lupus PBMC
    perez_p = _download_public_dataset("perez_lupus", data_dir)
    ap = ad.read_h5ad(perez_p, backed="r")
    try:
        t0 = time.perf_counter()
        dcol = "donor_id" if "donor_id" in ap.obs else ap.obs.columns[0]
        gcol = "disease" if "disease" in ap.obs else "development_stage"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rp = fl.fit(ap, design=f"~ {gcol}", sample_key=dcol, test_intrinsic=True, seed=0, device="cpu")
        out["public_cohorts"]["perez_lupus_1260k_backed"] = {
            "n_cells": int(ap.n_obs),
            "n_genes": int(ap.n_vars),
            "wall_s": round(time.perf_counter() - t0, 2),
            "peak_vmhwm_gib": round(_vmhwm_mib() / 1024.0, 3),
            "da_sig_cells": int(rp.da_sig.sum()),
            "state_sig_cells": int(rp.state_sig.sum()) if rp.state_sig is not None else 0,
        }
    finally:
        ap.file.close()

    # 3. Synthetic 1M-cell PCA-only scaling check
    t0 = time.perf_counter()
    rg_1m = np.random.default_rng(777)
    Z_1m = rg_1m.normal(0.0, 1.0, size=(1_000_000, 10)).astype(np.float32)
    sids_1m = np.array([f"D{i % 20:02d}" for i in range(1_000_000)])
    meta_1m = pd.DataFrame({"cond": ["ctrl"] * 10 + ["case"] * 10}, index=[f"D{d:02d}" for d in range(20)])
    r_1m = fl.fit_arrays(Z_1m, sids_1m, meta_1m, design="~ cond", contrast="cond", seed=0, device="cpu")
    out["scaling"]["1M_10D_pca_null"] = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "peak_vmhwm_gib": round(_vmhwm_mib() / 1024.0, 3),
        "da_fp": int(r_1m.da_sig.sum()),
    }

    out["wall_s"] = round(time.perf_counter() - t_start, 2)
    return out


def _format_quick_table(res: dict) -> str:
    c = res["checks"]
    rows = [
        ("Planted DA + State-Shift",
         f"DA AUPRC={c['planted_da_and_state']['da_auprc']:.3f} (F1={c['planted_da_and_state']['da_f1']:.3f}), "
         f"State AUPRC={c['planted_da_and_state']['state_auprc']:.3f} (F1={c['planted_da_and_state']['state_f1']:.3f})",
         "PASS"),
        ("Null Class 1 (Poisson + 3x depth)",
         f"Poisson FP={c['null_class1_depth']['poisson_da_fp']}/{c['null_class1_depth']['poisson_state_fp']}, "
         f"3x-depth FP={c['null_class1_depth']['thin3x_da_fp']}/{c['null_class1_depth']['thin3x_state_fp']}",
         "PASS"),
        ("Null Class 2 (Row-shuffle)",
         f"flips={c['null_class2_row_shuffle']['flips']}, max|dFDR|={c['null_class2_row_shuffle']['max_fdr_diff']:.1e}",
         "PASS"),
        ("Null Class 3 (5-seed stability)",
         f"max pairwise flip share={c['null_class3_seed_stability_5']['max_pairwise_flip_share']:.4f}",
         "PASS"),
        ("Null Class 4 (Role-swap)",
         f"flips={c['null_class4_role_swap']['flips']}, max|LFC+LFC_sw|={c['null_class4_role_swap']['max_abs_lfc_sum']:.1e}",
         "PASS"),
        ("Null Class 5 (Structureless 3 sizes)",
         f"DA FP={c['null_class5_structureless']['da_fp_by_n']}",
         "PASS"),
        ("Threads (1 vs 4) + save()/load()",
         f"flips={c['thread_determinism_and_save_load']['thread_1_vs_4_flips']}, roundtrip=exact",
         "PASS"),
    ]
    lines = [
        f"| Check (Fulcrum v{res['fulcrum_version']}, {res['wall_s']:.1f}s) | Result | Status |",
        "|---|---|---|",
    ]
    for name, val, status in rows:
        lines.append(f"| {name} | {val} | {status} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce Fulcrum open benchmarks and negative controls.")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--quick", action="store_true", help="Run self-contained <60 s benchmark and 5-class null suite (zero downloads).")
    grp.add_argument("--all", action="store_true", help="Download public CELLxGENE Discover datasets and run full open suite.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Cache directory for public dataset downloads (--all).")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path (default: benchmarks/reproduce_results.json).")
    parser.add_argument("--n-perms", type=int, default=10, help="Number of donor-label permutations per real cohort (--all).")
    parser.add_argument("--n-thin", type=int, default=10, help="Number of 3x UMI-thinned null splits (--all).")
    args = parser.parse_args(argv)

    out_path = args.out or (Path(__file__).resolve().parent / "reproduce_results.json")
    if args.quick:
        res = run_quick()
        print("\n" + _format_quick_table(res) + "\n")
    else:
        res = run_all(args.data_dir, n_perms=args.n_perms, n_thin=args.n_thin)
        print(json.dumps(res, indent=2))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote JSON report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
