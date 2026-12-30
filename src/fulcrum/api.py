"""Public AnnData and NumPy API for Fulcrum."""
from __future__ import annotations
from dataclasses import dataclass, replace
import gc
import ast
import hashlib
import json
import os
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .abundance import changes
from .calibration import exact_permutation_space_info
from ._packed import CompactCSR, ThinnedView
from ._pbx import compute_sparse_pca, is_pbx_source, read_pbx
from .depth import _COMPACT_LOOKS, both_sides_alike, mixed, within_blocks
from .expression import StateChanges, StateTest, in_rows
from .forest import Forest, Look, bring_together
from .glmm import build_design_matrix
from .intrinsic import IntrinsicShiftResult, test_intrinsic_state_shift
from .looks import together
from .quantize import QuantizedManifold, _available_memory_bytes, _cpu_worker_budget, _deterministic_blas, _resolve_torch_device, bounded_map, project_leaf_values_streaming, worker_pool
from .trees import effective_depth

TREES = 32                       # of populations: the more, the less a call hangs on chance (by the square root), and the longer it takes
LOOKS = 8                        # at a study from which molecules or cells have to be left out at random, each with its share of the trees
STATES = 4                       # of these looks with a test of expression


@dataclass
class FulcrumResult:
    """Result container returned by fulcrum.fit() and fulcrum.fit_arrays()."""
    da_lfc: np.ndarray              # (N,) closure-invariant, EB-regularized log2 fold change (0 for multi-DoF omnibus)
    da_fdr: np.ndarray              # (N,) cell-level family-wise abundance p-value (assigned by hard leaf)
    da_score: np.ndarray            # (N,) continuous multi-resolution spectral-smoothed abundance shift score
    da_sig: np.ndarray              # (N,) bool significant DA calls (da_fdr <= alpha)
    birth_index: np.ndarray         # (N,) de novo state birth index in [0, 1]
    normal_disp: np.ndarray         # (N,) normal-bundle displacement magnitude
    did_align: bool                 # True if Macro-WFR pullback was applied (align='auto')
    contrast_name: str              # Tested contrast column, omnibus term, or linear contrast
    calibration_regime: str         # multires_wild_cluster_bootstrap or empty_latent
    n_leaves: int                   # Number of data-driven manifold leaves M
    q_star: float                   # Minimum leaf family-wise p-value across the manifold
    pi0_hat: float                  # Fraction of manifold leaves not called significant at alpha
    c_hat_log2: float               # Stage-2 compositional gauge shift (log2 scale)
    tau_comp: float                 # Closed-form spectral heat-trace relaxation scale
    elapsed_s: float                # Wall-clock runtime in seconds
    leaf_table: pd.DataFrame        # Per-leaf summary table (M rows)
    manifold: QuantizedManifold     # Fitted quantized manifold. Cells that were left out to even the numbers of cells have a leaf, but weight 0, and are not in its counts
    state_score: np.ndarray | None = None      # (N,) continuous score of a change of expression, to rank cells by
    state_fdr: np.ndarray | None = None        # (N,) cell-level family-wise p-value of a change of expression (linear test: BH q-value)
    state_sig: np.ndarray | None = None        # (N,) bool significant changes of expression (state_fdr <= alpha)
    state_mag: np.ndarray | None = None        # (N,) expected standard deviation of the genes' log2 fold-changes (linear test: size of the shift)
    intrinsic: IntrinsicShiftResult | None = None  # the linear test: contrasts with several degrees of freedom, and values that are not counts
    gene_names: np.ndarray | None = None
    p_min_attainable: float = 0.0   # Exact minimum attainable permutation p-value (1 / b_orbit for discrete designs)
    design_underpowered_for_alpha: bool = False  # True when p_min_attainable > alpha
    n_draws_used: int = 0           # Exact number of null draws evaluated
    mc_se_q: float = 0.0            # Monte Carlo SE estimate sqrt(alpha*(1-alpha)/n_draws) on DA p-values
    mc_se_lfdr: float = 0.0         # Monte Carlo SE estimate on DA p-values
    n_draws_capped: bool = False    # never: draws end when p-values are known well enough
    reference_weight_share: float = 1.0  # Spectral heat-trace gauge weight supporting chosen reference
    alt_reference_lfc_shift: float | None = None  # Alternative reference shift (log2) if ref share < 0.5
    da_neglog10_p: np.ndarray | None = None  # (N,) evidence for a change in abundance, on the scale of -log10 p, evened out among neighbours: to rank by; calls are made by da_fdr
    intrinsic_skipped_non_count: bool = False
    intrinsic_skipped_reason: str | None = None
    state_doubt: np.ndarray | None = None      # (N,) probability that the expression of the cell's population did not change
    state_community: np.ndarray | None = None  # (N,) the changed community a called cell belongs to, -1 elsewhere
    states: StateChanges | None = None         # changed communities and their genes (contrasts with one degree of freedom)
    input_sha256: str = ""                     # Deterministic <5ms backed-safe SHA-256 provenance digest of inputs

    def gene_table(self, top_n: int = 30) -> pd.DataFrame:
        """The top_n genes with the strongest evidence for every changed community, each gene where it most probably changed (community, gene, lfc, evidence: the logarithm of the odds that it
        changed there, fdr). From the linear test, that is for a contrast with several degrees of freedom or values that are not counts: the top_n genes over all populations (gene, tstat, lfc,
        pval, fdr). Genes without names are called gene_0, gene_1 and so on."""
        if self.states is not None:
            df = self.states.genes.groupby("community", sort=False).head(top_n).reset_index(drop=True)
            at = df["gene"].to_numpy(dtype=np.int64)
            df["gene"] = self.gene_names[at] if self.gene_names is not None else [f"gene_{i}" for i in at]
            return df
        if self.intrinsic is None:
            if self.intrinsic_skipped_non_count:
                raise ValueError(
                    f"Intrinsic state-shift testing was skipped ({self.intrinsic_skipped_reason}); "
                    "pass raw counts via layer= or set allow_non_count=True to opt in."
                )
            raise ValueError("Intrinsic state-shift testing was not enabled (pass test_intrinsic=True).")
        gnames = (
            self.gene_names
            if self.gene_names is not None
            else np.array([f"gene_{i}" for i in range(len(self.intrinsic.gene_tstat))])
        )
        df = pd.DataFrame({
            "gene": gnames,
            "tstat": self.intrinsic.gene_tstat,
            "lfc": self.intrinsic.gene_lfc,
            "pval": self.intrinsic.gene_pval,
            "fdr": self.intrinsic.gene_fdr,
        })
        df["abs_t"] = np.abs(df["tstat"])
        df = df.sort_values(["fdr", "pval", "abs_t"], ascending=[True, True, False]).drop(columns=["abs_t"])
        return df.head(top_n).reset_index(drop=True)

    def _summary_uns(self, expression_source: str | None = None) -> dict:
        uns = {
            "contrast_name": self.contrast_name,
            "calibration_regime": self.calibration_regime,
            "did_align": bool(self.did_align),
            "n_leaves": int(self.n_leaves),
            "q_star": float(self.q_star),
            "pi0_hat": float(self.pi0_hat),
            "c_hat_log2": float(self.c_hat_log2),
            "tau_comp": float(self.tau_comp),
            "elapsed_s": float(self.elapsed_s),
            "p_min_attainable": float(self.p_min_attainable),
            "design_underpowered_for_alpha": bool(self.design_underpowered_for_alpha),
            "n_draws_used": int(self.n_draws_used),
            "mc_se_q": float(self.mc_se_q),
            "mc_se_lfdr": float(self.mc_se_lfdr),
            "n_draws_capped": bool(self.n_draws_capped),
            "reference_weight_share": float(self.reference_weight_share),
            "intrinsic_skipped_non_count": bool(self.intrinsic_skipped_non_count),
            "input_sha256": self.input_sha256,
            "leaf_table": self.leaf_table.copy(),
        }
        if self.intrinsic_skipped_reason is not None:
            uns["intrinsic_skipped_reason"] = str(self.intrinsic_skipped_reason)
        if self.alt_reference_lfc_shift is not None:
            uns["alt_reference_lfc_shift"] = float(self.alt_reference_lfc_shift)
        if self.states is not None:
            uns["state_n_draws_used"] = int(self.states.sets)
            uns["state_communities"] = self.states.communities.copy()
            uns["state_community_holds"] = self.states.holds.copy()
            if expression_source is not None:
                uns["expression_source"] = expression_source
        if self.intrinsic is not None:
            uns["state_n_draws_used"] = int(self.intrinsic.n_draws_used)
            uns["state_mc_se"] = float(self.intrinsic.mc_se)
            uns["state_n_draws_capped"] = bool(self.intrinsic.n_draws_capped)
            uns["expression_source"] = self.intrinsic.expression_source
            uns["exposure_norm_applied"] = bool(self.intrinsic.exposure_norm_applied)
        return uns

    def to_obs_df(self, index=None) -> pd.DataFrame:
        """Per-cell abundance and state-shift results as a DataFrame (works seamlessly after backed='r' fits)."""
        data: dict[str, np.ndarray] = {
            "fulcrum_da_lfc": np.asarray(self.da_lfc),
            "fulcrum_da_fdr": np.asarray(self.da_fdr),
            "fulcrum_da_score": np.asarray(self.da_score),
            "fulcrum_da_sig": np.asarray(self.da_sig, dtype=bool),
            "fulcrum_leaf_id": np.asarray(self.manifold.cell_leaf_hard, dtype=np.int32),
            "fulcrum_birth_index": np.asarray(self.birth_index),
            "fulcrum_normal_disp": np.asarray(self.normal_disp),
        }
        if self.da_neglog10_p is not None:
            data["fulcrum_da_neglog10_p"] = np.asarray(self.da_neglog10_p)
        if self.state_score is not None:
            data["fulcrum_state_score"] = np.asarray(self.state_score)
            data["fulcrum_state_fdr"] = np.asarray(self.state_fdr)
            data["fulcrum_state_sig"] = np.asarray(self.state_sig, dtype=bool)
            data["fulcrum_state_mag"] = np.asarray(self.state_mag)
        if self.state_doubt is not None:
            data["fulcrum_state_doubt"] = np.asarray(self.state_doubt)
        if self.state_community is not None:
            data["fulcrum_state_community"] = np.asarray(self.state_community)
        df = pd.DataFrame(data)
        if index is not None:
            df.index = pd.Index(index)
        return df

    def donor_leaf_counts(self) -> pd.DataFrame:
        """Donor-by-leaf membership count table (D x M) from res.manifold.C_leaf."""
        cols = [f"leaf_{i}" for i in range(self.manifold.C_leaf.shape[1])]
        return pd.DataFrame(
            np.asarray(self.manifold.C_leaf, dtype=np.float64),
            index=pd.Index(self.manifold.donor_names.astype(str), name="sample"),
            columns=cols,
        )

    def to_anndata(self, adata=None):
        """Attach Fulcrum results to an in-memory AnnData, or build a lightweight in-memory AnnData for backed/None inputs."""
        import anndata as ad

        if adata is None:
            out = ad.AnnData(obs=self.to_obs_df())
        elif getattr(adata, "isbacked", False):
            obs = adata.obs.copy()
            res_obs = self.to_obs_df(index=obs.index)
            for col in res_obs.columns:
                obs[col] = res_obs[col].to_numpy()
            out = ad.AnnData(obs=obs)
            for k in adata.obsm.keys():
                try:
                    out.obsm[k] = np.asarray(adata.obsm[k])
                except Exception:
                    pass
        else:
            out = adata
            res_obs = self.to_obs_df(index=out.obs.index)
            for col in res_obs.columns:
                out.obs[col] = res_obs[col].to_numpy()
        out.uns["fulcrum"] = self._summary_uns()
        return out

    def to_nhood_anndata(self):
        """Export a pertpy/miloR-style (D samples x M neighborhoods) AnnData carrying C_leaf, leaf_table, and overlap graph."""
        import anndata as ad

        M = int(self.manifold.C_leaf.shape[1])
        leaf_idx = pd.Index([f"leaf_{i}" for i in range(M)], name="nhood")
        obs = pd.DataFrame(
            {"n_cells": np.asarray(self.manifold.donor_counts, dtype=np.int64)},
            index=pd.Index(self.manifold.donor_names.astype(str), name="sample"),
        )
        var = self.leaf_table.copy().reset_index(drop=True)
        if len(var) == M:
            var.index = leaf_idx
        nh = ad.AnnData(X=np.asarray(self.manifold.C_leaf, dtype=np.float64), obs=obs, var=var)
        nh.varp["nhood_connectivities"] = sp.csr_matrix(np.asarray(self.manifold.gram_leaves, dtype=np.float64))
        nh.uns["fulcrum"] = self._summary_uns()
        return nh

    def to_mudata(self, adata=None):
        """Export a MuData({'rna': ..., 'milo': nhood_anndata}) container when optional `mudata` is installed."""
        try:
            import mudata as md
        except ImportError as exc:
            raise ImportError(
                "Optional dependency 'mudata' is required for to_mudata() (`pip install mudata`). "
                "You can call result.to_nhood_anndata() directly without mudata."
            ) from exc
        nh = self.to_nhood_anndata()
        if adata is None:
            return md.MuData({"milo": nh})
        return md.MuData({"rna": self.to_anndata(adata), "milo": nh})

    def save(self, path: str | os.PathLike) -> Path:
        """Persist FulcrumResult losslessly to a self-contained directory (JSON + NPZ + CSV, zero pickle)."""
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "format_version": 1,
            "did_align": bool(self.did_align),
            "contrast_name": self.contrast_name,
            "calibration_regime": self.calibration_regime,
            "n_leaves": int(self.n_leaves),
            "q_star": float(self.q_star),
            "pi0_hat": float(self.pi0_hat),
            "c_hat_log2": float(self.c_hat_log2),
            "tau_comp": float(self.tau_comp),
            "elapsed_s": float(self.elapsed_s),
            "p_min_attainable": float(self.p_min_attainable),
            "design_underpowered_for_alpha": bool(self.design_underpowered_for_alpha),
            "n_draws_used": int(self.n_draws_used),
            "mc_se_q": float(self.mc_se_q),
            "mc_se_lfdr": float(self.mc_se_lfdr),
            "n_draws_capped": bool(self.n_draws_capped),
            "reference_weight_share": float(self.reference_weight_share),
            "alt_reference_lfc_shift": None if self.alt_reference_lfc_shift is None else float(self.alt_reference_lfc_shift),
            "intrinsic_skipped_non_count": bool(self.intrinsic_skipped_non_count),
            "intrinsic_skipped_reason": self.intrinsic_skipped_reason,
            "input_sha256": self.input_sha256,
            "manifold_n_eff_donor": float(self.manifold.n_eff_donor),
            "has_states": self.states is not None,
            "has_intrinsic": self.intrinsic is not None,
        }
        arrs: dict[str, np.ndarray] = {
            "da_lfc": np.asarray(self.da_lfc),
            "da_fdr": np.asarray(self.da_fdr),
            "da_score": np.asarray(self.da_score),
            "da_sig": np.asarray(self.da_sig, dtype=bool),
            "birth_index": np.asarray(self.birth_index),
            "normal_disp": np.asarray(self.normal_disp),
            "m_leaf_centroids": np.asarray(self.manifold.leaf_centroids),
            "m_leaf_iso_vars": np.asarray(self.manifold.leaf_iso_vars),
            "m_leaf_masses": np.asarray(self.manifold.leaf_masses),
            "m_cell_leaf_hard": np.asarray(self.manifold.cell_leaf_hard),
            "m_donor_codes": np.asarray(self.manifold.donor_codes),
            "m_donor_names": np.asarray(self.manifold.donor_names, dtype=str),
            "m_donor_counts": np.asarray(self.manifold.donor_counts),
            "m_cell_weights": np.asarray(self.manifold.cell_weights),
            "m_C_leaf": np.asarray(self.manifold.C_leaf),
            "m_C2_leaf": np.asarray(self.manifold.C2_leaf),
            "m_kappa_leaf": np.asarray(self.manifold.kappa_leaf),
            "m_gram_leaves": np.asarray(self.manifold.gram_leaves),
        }
        if self.manifold.origin is not None:
            arrs["m_origin"] = np.asarray(self.manifold.origin)
        if self.manifold.leaf_share is not None:
            arrs["m_leaf_share"] = np.asarray(self.manifold.leaf_share)
        for nm in ("da_neglog10_p", "state_score", "state_fdr", "state_sig", "state_mag", "state_doubt", "state_community", "gene_names"):
            val = getattr(self, nm)
            if val is not None:
                arrs[nm] = np.asarray(val, dtype=str) if nm == "gene_names" else np.asarray(val)
        if self.states is not None:
            meta["states_sets"] = int(self.states.sets)
            arrs["st_p"] = np.asarray(self.states.p)
            arrs["st_doubt"] = np.asarray(self.states.doubt)
            arrs["st_size"] = np.asarray(self.states.size)
            arrs["st_community"] = np.asarray(self.states.community)
            arrs["st_holds"] = np.asarray(self.states.holds)
            meta["states_communities_dtypes"] = {c: str(dt) for c, dt in self.states.communities.dtypes.items()}
            meta["states_genes_dtypes"] = {c: str(dt) for c, dt in self.states.genes.dtypes.items()}
            self.states.communities.to_csv(out / "state_communities.csv", index=False)
            self.states.genes.to_csv(out / "state_genes.csv", index=False)
        if self.intrinsic is not None:
            intr = self.intrinsic
            meta["intrinsic_meta"] = {
                "q_star": float(intr.q_star),
                "calibration_regime": intr.calibration_regime,
                "exposure_norm_applied": bool(intr.exposure_norm_applied),
                "p_min_attainable": float(intr.p_min_attainable),
                "design_underpowered_for_alpha": bool(intr.design_underpowered_for_alpha),
                "n_draws_used": int(intr.n_draws_used),
                "mc_se": float(intr.mc_se),
                "n_draws_capped": bool(intr.n_draws_capped),
                "expression_source": intr.expression_source,
            }
            for fn in ("leaf_f_stat", "leaf_pval", "leaf_fdr", "leaf_sig", "leaf_shift_mag",
                       "cell_score", "cell_fdr", "cell_sig", "cell_shift_mag",
                       "gene_tstat", "gene_lfc", "gene_pval", "gene_fdr"):
                arrs[f"intr_{fn}"] = np.asarray(getattr(intr, fn))
        self.leaf_table.to_csv(out / "leaf_table.csv", index=False)
        np.savez_compressed(out / "arrays.npz", **arrs)
        (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | os.PathLike) -> "FulcrumResult":
        """Load a FulcrumResult previously saved with result.save(path)."""
        src = Path(path)
        meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
        leaf_table = pd.read_csv(src / "leaf_table.csv")
        with np.load(src / "arrays.npz", allow_pickle=False) as z:
            arrs = {k: z[k] for k in z.files}
        qm = QuantizedManifold(
            leaf_centroids=arrs["m_leaf_centroids"],
            leaf_iso_vars=arrs["m_leaf_iso_vars"],
            leaf_masses=arrs["m_leaf_masses"],
            cell_leaf_hard=arrs["m_cell_leaf_hard"],
            donor_codes=arrs["m_donor_codes"],
            donor_names=arrs["m_donor_names"],
            donor_counts=arrs["m_donor_counts"],
            n_eff_donor=float(meta["manifold_n_eff_donor"]),
            cell_weights=arrs["m_cell_weights"],
            C_leaf=arrs["m_C_leaf"],
            C2_leaf=arrs["m_C2_leaf"],
            kappa_leaf=arrs["m_kappa_leaf"],
            gram_leaves=arrs["m_gram_leaves"],
            tree=None,
            origin=arrs.get("m_origin"),
            leaf_share=arrs.get("m_leaf_share"),
        )
        states = None
        if meta.get("has_states"):
            states = StateChanges(
                p=arrs["st_p"],
                doubt=arrs["st_doubt"],
                size=arrs["st_size"],
                community=arrs["st_community"],
                communities=pd.read_csv(src / "state_communities.csv", dtype=meta.get("states_communities_dtypes")),
                holds=arrs["st_holds"],
                genes=pd.read_csv(src / "state_genes.csv", dtype=meta.get("states_genes_dtypes")),
                sets=int(meta["states_sets"]),
            )
        intrinsic = None
        if meta.get("has_intrinsic"):
            im = meta["intrinsic_meta"]
            intrinsic = IntrinsicShiftResult(
                leaf_f_stat=arrs["intr_leaf_f_stat"],
                leaf_pval=arrs["intr_leaf_pval"],
                leaf_fdr=arrs["intr_leaf_fdr"],
                leaf_sig=arrs["intr_leaf_sig"],
                leaf_shift_mag=arrs["intr_leaf_shift_mag"],
                cell_score=arrs["intr_cell_score"],
                cell_fdr=arrs["intr_cell_fdr"],
                cell_sig=arrs["intr_cell_sig"],
                cell_shift_mag=arrs["intr_cell_shift_mag"],
                gene_tstat=arrs["intr_gene_tstat"],
                gene_lfc=arrs["intr_gene_lfc"],
                gene_pval=arrs["intr_gene_pval"],
                gene_fdr=arrs["intr_gene_fdr"],
                q_star=float(im["q_star"]),
                calibration_regime=im["calibration_regime"],
                exposure_norm_applied=bool(im["exposure_norm_applied"]),
                p_min_attainable=float(im["p_min_attainable"]),
                design_underpowered_for_alpha=bool(im["design_underpowered_for_alpha"]),
                n_draws_used=int(im["n_draws_used"]),
                mc_se=float(im["mc_se"]),
                n_draws_capped=bool(im["n_draws_capped"]),
                expression_source=im["expression_source"],
            )
        return cls(
            da_lfc=arrs["da_lfc"],
            da_fdr=arrs["da_fdr"],
            da_score=arrs["da_score"],
            da_sig=arrs["da_sig"],
            birth_index=arrs["birth_index"],
            normal_disp=arrs["normal_disp"],
            did_align=bool(meta["did_align"]),
            contrast_name=meta["contrast_name"],
            calibration_regime=meta["calibration_regime"],
            n_leaves=int(meta["n_leaves"]),
            q_star=float(meta["q_star"]),
            pi0_hat=float(meta["pi0_hat"]),
            c_hat_log2=float(meta["c_hat_log2"]),
            tau_comp=float(meta["tau_comp"]),
            elapsed_s=float(meta["elapsed_s"]),
            leaf_table=leaf_table,
            manifold=qm,
            state_score=arrs.get("state_score"),
            state_fdr=arrs.get("state_fdr"),
            state_sig=arrs.get("state_sig"),
            state_mag=arrs.get("state_mag"),
            intrinsic=intrinsic,
            gene_names=arrs.get("gene_names"),
            p_min_attainable=float(meta["p_min_attainable"]),
            design_underpowered_for_alpha=bool(meta["design_underpowered_for_alpha"]),
            n_draws_used=int(meta["n_draws_used"]),
            mc_se_q=float(meta["mc_se_q"]),
            mc_se_lfdr=float(meta["mc_se_lfdr"]),
            n_draws_capped=bool(meta["n_draws_capped"]),
            reference_weight_share=float(meta["reference_weight_share"]),
            alt_reference_lfc_shift=meta["alt_reference_lfc_shift"],
            da_neglog10_p=arrs.get("da_neglog10_p"),
            intrinsic_skipped_non_count=bool(meta["intrinsic_skipped_non_count"]),
            intrinsic_skipped_reason=meta["intrinsic_skipped_reason"],
            state_doubt=arrs.get("state_doubt"),
            state_community=arrs.get("state_community"),
            states=states,
            input_sha256=meta.get("input_sha256", ""),
        )


def _compute_input_sha256(
    Z: np.ndarray,
    sample_ids: np.ndarray,
    design: str,
    contrast: str | None,
    X_expr,
    seed: int,
    alpha: float,
    align: str,
    sample_blocks,
    labels=None,
) -> str:
    """Fast (<5 ms), backed-HDF5-safe, (N, 0)-safe deterministic SHA-256 provenance digest of fit inputs."""
    h = hashlib.sha256()
    Z_arr = np.asarray(Z)
    h.update(f"Z:{Z_arr.shape}:{Z_arr.dtype.str}|".encode("utf-8"))
    if Z_arr.size > 0:
        if Z_arr.size <= 2_000_000:
            h.update(np.ascontiguousarray(Z_arr).view(np.uint8).tobytes())
        else:
            idx = np.linspace(0, len(Z_arr) - 1, min(len(Z_arr), 16384), dtype=np.int64)
            h.update(np.ascontiguousarray(Z_arr[idx]).view(np.uint8).tobytes())
    s_raw = np.asarray(sample_ids)
    h.update(f"|S:{len(s_raw)}|".encode("utf-8"))
    if len(s_raw) > 0:
        s_idx = np.arange(len(s_raw)) if len(s_raw) <= 65536 else np.linspace(0, len(s_raw) - 1, 16384, dtype=np.int64)
        for item in s_raw[s_idx].tolist():
            sb = bytes(item) if isinstance(item, (bytes, bytearray, memoryview)) else str(item).encode("utf-8", errors="surrogatepass")
            h.update(len(sb).to_bytes(4, "little") + sb)
    h.update(f"|design={design}|contrast={contrast}|seed={int(seed)}|alpha={float(alpha):.12g}|align={align}|blk={sample_blocks is not None}".encode("utf-8"))
    if X_expr is not None:
        x_shape = getattr(X_expr, "shape", None)
        x_dtype = getattr(X_expr, "dtype", None)
        x_nnz = getattr(X_expr, "nnz", None) if (sp.issparse(X_expr) or isinstance(X_expr, (CompactCSR, ThinnedView))) else None
        h.update(f"|X:{type(X_expr).__name__}:{x_shape}:{x_dtype}:{x_nnz}".encode("utf-8"))
    if labels is not None:
        l_arr = np.asarray(labels)
        l_codes, l_uniques = pd.factorize(l_arr, sort=False) if l_arr.ndim == 1 else (np.zeros(0, dtype=np.int64), np.array([], dtype=object))
        l_idx = np.arange(len(l_codes)) if len(l_codes) <= 65536 else np.linspace(0, len(l_codes) - 1, 16384, dtype=np.int64)
        h.update(f"|L:{len(l_codes)}|".encode("utf-8"))
        h.update(np.ascontiguousarray(l_codes[l_idx], dtype="<i8").tobytes())
        for u in l_uniques:
            if isinstance(u, (bytes, bytearray, memoryview)):
                ub = b"bytes:" + bytes(u)
            else:
                ub = f"{type(u).__qualname__}:{u}".encode("utf-8", errors="surrogatepass")
            h.update(len(ub).to_bytes(8, "little") + ub)
    return h.hexdigest()


def _build_empty_latent_result(
    N: int,
    donor_labels: np.ndarray,
    X: np.ndarray,
    target_cols: list[int],
    batch_strata: np.ndarray | None,
    target_is_cat: bool,
    blocks_aligned: np.ndarray | None,
    contrast_label: str,
    alpha: float,
    test_intrinsic: bool,
    X_expr,
    gene_names,
    t0: float,
    input_sha256: str = "",
) -> FulcrumResult:
    """Return a valid, single-leaf no-structure FulcrumResult when Z has 0 latent columns (shape (N, 0))."""
    donor_names, donor_codes, donor_counts = np.unique(donor_labels, return_inverse=True, return_counts=True)
    donor_codes = donor_codes.astype(np.int32)
    D = len(donor_names)
    n_eff_donor = effective_depth(donor_counts)[0] if D > 0 else 0.0
    w = (1.0 / (float(D) * donor_counts[donor_codes].astype(np.float64))) if N > 0 and D > 0 else np.zeros(N, dtype=np.float64)
    C_leaf = donor_counts.astype(np.float64)[:, None]
    qm = QuantizedManifold(
        leaf_centroids=np.zeros((1, 0), dtype=np.float64),
        leaf_iso_vars=np.zeros(1, dtype=np.float64),
        leaf_masses=np.ones(1, dtype=np.float64),
        cell_leaf_hard=np.zeros(N, dtype=np.int32),
        donor_codes=donor_codes,
        donor_names=donor_names,
        donor_counts=donor_counts,
        n_eff_donor=n_eff_donor,
        cell_weights=w,
        C_leaf=C_leaf,
        C2_leaf=C_leaf.copy(),
        kappa_leaf=np.ones((D, 1), dtype=np.float64),
        gram_leaves=np.ones((1, 1), dtype=np.float64),
    )

    x_target_for_perm = X[:, target_cols[0]] if len(target_cols) == 1 else X[:, target_cols]
    pinfo = exact_permutation_space_info(
        x_target_for_perm, batch_strata, target_is_cat, sample_blocks=blocks_aligned
    )
    p_min = float(pinfo["p_min_attainable"])
    underpowered = bool(pinfo["b_exact"] > 0 and p_min > float(alpha))

    leaf_df = pd.DataFrame({
        "leaf_id": np.array([0], dtype=int),
        "mass": np.array([1.0], dtype=np.float64),
        "heat_trace_weight": np.array([1.0], dtype=np.float64),
        "lfc_log2": np.array([0.0], dtype=np.float64),
        "lfc_raw_log2": np.array([0.0], dtype=np.float64),
        "se_log2": np.array([0.0], dtype=np.float64),
        "pval": np.array([1.0], dtype=np.float64),
        "fdr": np.array([1.0], dtype=np.float64),
        "sig": np.array([False], dtype=bool),
    })

    intr_res: IntrinsicShiftResult | None = None
    if test_intrinsic and X_expr is not None:
        G = int(X_expr.shape[1])
        intr_res = IntrinsicShiftResult(
            leaf_f_stat=np.zeros(1, dtype=np.float64),
            leaf_pval=np.ones(1, dtype=np.float64),
            leaf_fdr=np.ones(1, dtype=np.float64),
            leaf_sig=np.zeros(1, dtype=bool),
            leaf_shift_mag=np.zeros(1, dtype=np.float64),
            cell_score=np.zeros(N, dtype=np.float64),
            cell_fdr=np.ones(N, dtype=np.float64),
            cell_sig=np.zeros(N, dtype=bool),
            cell_shift_mag=np.zeros(N, dtype=np.float64),
            gene_tstat=np.zeros(G, dtype=np.float64),
            gene_lfc=np.zeros(G, dtype=np.float64),
            gene_pval=np.ones(G, dtype=np.float64),
            gene_fdr=np.ones(G, dtype=np.float64),
            q_star=float(alpha),
            calibration_regime="empty_latent",
            exposure_norm_applied=False,
            p_min_attainable=p_min,
            design_underpowered_for_alpha=underpowered,
            n_draws_used=0,
        )
        leaf_df["state_f_stat"] = intr_res.leaf_f_stat
        leaf_df["state_pval"] = intr_res.leaf_pval
        leaf_df["state_fdr"] = intr_res.leaf_fdr
        leaf_df["state_sig"] = intr_res.leaf_sig
        leaf_df["state_mag"] = intr_res.leaf_shift_mag

    return FulcrumResult(
        input_sha256=input_sha256,
        da_lfc=np.zeros(N, dtype=np.float64),
        da_fdr=np.ones(N, dtype=np.float64),
        da_score=np.zeros(N, dtype=np.float64),
        da_sig=np.zeros(N, dtype=bool),
        birth_index=np.zeros(N, dtype=np.float64),
        normal_disp=np.zeros(N, dtype=np.float64),
        did_align=False,
        contrast_name=contrast_label,
        calibration_regime="empty_latent",
        n_leaves=1,
        q_star=float(alpha),
        pi0_hat=1.0,
        c_hat_log2=0.0,
        tau_comp=0.0,
        elapsed_s=time.perf_counter() - t0,
        leaf_table=leaf_df,
        manifold=qm,
        state_score=intr_res.cell_score if intr_res is not None else None,
        state_fdr=intr_res.cell_fdr if intr_res is not None else None,
        state_sig=intr_res.cell_sig if intr_res is not None else None,
        state_mag=intr_res.cell_shift_mag if intr_res is not None else None,
        intrinsic=intr_res,
        gene_names=np.asarray(gene_names, dtype=str) if gene_names is not None else None,
        p_min_attainable=p_min,
        design_underpowered_for_alpha=underpowered,
        n_draws_used=0,
    )




def _detect_non_count_matrix(X_expr) -> tuple[bool, str]:
    """Counts are whole numbers >= 0, and not only 0 and 1. Every value is looked at, block by block."""
    if X_expr is None:
        return False, ""
    if sp.issparse(X_expr):
        data = np.asarray(X_expr.data)
        blocks = (data[s : s + 2 ** 24] for s in range(0, data.size, 2 ** 24))
    else:
        blocks = (X_expr[s : s + 8192] for s in range(0, int(X_expr.shape[0]), 8192))
    lo, hi = np.inf, -np.inf
    for blk in blocks:
        arr = np.asarray(blk.data) if sp.issparse(blk) else np.asarray(blk)
        if np.issubdtype(arr.dtype, np.floating) and not (np.isfinite(arr).all() and (arr >= 0).all() and np.array_equal(arr, np.floor(arr))):
            return True, "expression matrix contains non-integer or negative values"
        nz = arr[arr != 0]
        if nz.size > 0:
            lo, hi = min(lo, float(np.min(nz))), max(hi, float(np.max(nz)))
        if lo < 0.0:
            return True, "expression matrix contains negative values"
    if lo == 1.0 and hi == 1.0:
        return True, "expression matrix is strictly binary (0/1 only)"
    return False, ""


def _by_content(Z: np.ndarray, donor: np.ndarray, D: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """What hangs on the cells alone, not on where they stand in the table, what they are called, how the axes lie, or how many all-zero columns are appended ([Z, 0...0] bit-exact invariance):
    drops exact-zero ambient columns before hashing and projects onto active non-zero eigen-axes scaled by dimension-invariant Euclidean row-norm RMS sqrt(tr(spread)), while turn & middle map back cleanly to Z's full ambient dimension."""
    K_orig = Z.shape[1]
    parts = range(0, len(Z), 2 ** 16)
    col_nz = np.zeros(K_orig, dtype=bool)
    for i in parts:
        col_nz |= np.any(Z[i:i + 2 ** 16] != 0.0, axis=0)
    nz_cols = np.flatnonzero(col_nz)
    if len(nz_cols) == 0:
        nz_cols = np.arange(K_orig, dtype=np.int64)
    K_nz = len(nz_cols)
    key, axis = np.empty(len(Z), dtype=np.uint64), np.zeros(K_nz, dtype=np.uint64)
    for i in parts:
        zc = Z[i:i + 2 ** 16][:, nz_cols].astype(np.float64) + 0.0                                  # 0 is 0, whatever its sign
        nz_m = zc != 0.0
        bits = np.where(nz_m, mixed(zc.view(np.uint64)), np.uint64(0))                              # exact-zero entries contribute 0 to cell hash
        key[i:i + 2 ** 16] = mixed(bits.sum(axis=1))
        axis += mixed(bits + key[i:i + 2 ** 16, None]).sum(axis=0)
    axes_sub, some = np.argsort(axis, kind="stable"), np.argsort(key, kind="stable")                # sums are taken in this order: the same to the last digit
    axes = nz_cols[axes_sub]
    spread_nz = np.zeros((K_nz, K_nz))
    of = lambda i: Z[some[i:i + 2 ** 16]][:, axes].astype(np.float64)
    # Shift-subtracted two-pass float64 centering: cancels huge translations (e.g. Z + 1e12) before summing while staying bit-exact on [Z, 0...0]!
    anchor = of(0)[0].copy() if len(Z) else np.zeros(K_nz)
    mu1 = np.zeros(K_nz)
    for i in parts:
        mu1 += (of(i) - anchor).sum(axis=0) / len(Z)
    mu2 = np.zeros(K_nz)
    for i in parts:
        mu2 += ((of(i) - anchor) - mu1).sum(axis=0) / len(Z)
    d_mu = mu1 + mu2
    middle_nz = anchor + d_mu
    for i in parts:
        y = (of(i) - anchor) - d_mu
        spread_nz += y.T @ y / len(Z)
    evals, evecs = np.linalg.eigh(spread_nz)
    evals, evecs = evals[::-1], evecs[:, ::-1]
    keep_e = evals > 1e-12 * max(float(evals[0]) if len(evals) else 0.0, 1e-30)
    if not keep_e.any() and len(keep_e) > 0:
        keep_e[0] = True
    turn_nz = evecs[:, keep_e]
    K_eff = int(turn_nz.shape[1])
    # Zero-padding-invariant per-active-axis RMS: matches full-rank v0.19.0 scale bit-for-bit while staying strictly invariant to [Z, 0...0]!
    rms = float(np.sqrt(max(float(np.trace(spread_nz)) / max(K_eff, 1), 0.0)))
    scale_rms = rms if rms > 0.0 else 1.0
    places = np.empty((len(Z), K_eff), dtype=np.float64 if Z.dtype == np.float64 else np.float32)
    far, tail, n = np.empty(len(Z)), np.zeros(K_eff), np.bincount(donor, minlength=D)
    for i in parts:
        y = (((of(i) - anchor) - d_mu) @ turn_nz) / scale_rms
        far[some[i:i + 2 ** 16]] = np.einsum("ij,ij->i", y, y)
        places[some[i:i + 2 ** 16]] = y
        tail += (y ** 3).sum(axis=0)
    up = np.where(tail < 0, -1.0, 1.0)
    total = np.zeros(D, dtype=np.uint64)
    np.add.at(total, donor, key)
    order = np.lexsort((total, np.bincount(donor[some], far[some], D), n))
    turn_full = np.zeros((K_orig, K_eff), dtype=np.float64)
    turn_full[axes] = turn_nz * (up * scale_rms)
    middle_full = np.zeros(K_orig, dtype=np.float64)
    middle_full[axes] = middle_nz
    return order, some[np.lexsort((far[some], np.argsort(order)[donor[some]]))], (places * up).astype(np.float32), turn_full, middle_full


def _in_the_table(qm: QuantizedManifold, turn: np.ndarray, middle: np.ndarray) -> QuantizedManifold:
    """The manifold in the coordinates of the table (_by_content)."""
    s2 = float(np.square(turn[:, 0]).sum()) if turn.shape[1] else 1.0
    return replace(
        qm,
        leaf_centroids=qm.leaf_centroids @ turn.T + middle,
        leaf_iso_vars=qm.leaf_iso_vars * s2,
        tree=replace(qm.tree, centre=qm.tree.centre @ turn.T, spread=qm.tree.spread * s2),
        origin=qm.origin @ turn.T + middle,
    )


def _by_name(qm: QuantizedManifold, names: np.ndarray) -> QuantizedManifold:
    """The manifold with its samples in the order of their names again; names: those of the samples of qm, one after the other."""
    order = np.argsort(names)
    return replace(qm, donor_names=names[order], donor_codes=np.argsort(order)[qm.donor_codes].astype(qm.donor_codes.dtype), donor_counts=qm.donor_counts[order], C_leaf=qm.C_leaf[order],
                   C2_leaf=qm.C2_leaf[order], kappa_leaf=qm.kappa_leaf[order])


def _probe_is_raw_counts(M) -> bool:
    """Fast backed-safe check whether M looks like a non-trivial non-negative integer raw UMI count matrix."""
    if M is None or not hasattr(M, "shape") or len(M.shape) != 2 or M.shape[0] == 0 or M.shape[1] == 0:
        return False
    n_probe = min(int(M.shape[0]), 1024)
    try:
        sub = M[0:n_probe]
    except Exception:
        return False
    arr = np.asarray(sub.data if sp.issparse(sub) else sub)
    if arr.size == 0:
        return False
    if np.issubdtype(arr.dtype, np.floating):
        if not (np.isfinite(arr).all() and (arr >= 0).all() and np.array_equal(arr, np.floor(arr))):
            return False
    elif np.issubdtype(arr.dtype, np.integer):
        if int(np.min(arr)) < 0:
            return False
    else:
        return False
    nz = arr[arr != 0]
    if nz.size == 0:
        return False
    if float(np.min(nz)) == 1.0 and float(np.max(nz)) == 1.0:
        return False
    return True


def _extract_design_obs_columns(design: str, obs_columns, sample_key: str, block_key: str | None) -> list[str]:
    """Extract only actual variable names referenced by Patsy formula AST (never string literals like reference='ctrl')."""
    import patsy

    col_set = set(obs_columns)
    names: set[str] = set()
    try:
        desc = patsy.ModelDesc.from_formula(design)
        for term in desc.rhs_termlist + desc.lhs_termlist:
            for factor in term.factors:
                code = getattr(factor, "code", "")
                if not code:
                    continue
                try:
                    tree = ast.parse(code, mode="eval")
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Name):
                            names.add(node.id)
                        elif (
                            isinstance(node, ast.Call)
                            and isinstance(node.func, ast.Name)
                            and node.func.id == "Q"
                            and node.args
                            and isinstance(node.args[0], ast.Constant)
                            and isinstance(node.args[0].value, str)
                        ):
                            names.add(node.args[0].value)
                except SyntaxError:
                    if code in col_set:
                        names.add(code)
    except Exception:
        import re
        names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", design))
        names.update(m[1] for m in re.findall(r"""Q\(\s*(['"])([^'"]+)\1\s*\)""", design))
    if block_key is not None:
        names.add(block_key)
    return [c for c in obs_columns if c in names and c != sample_key]


def fit_arrays(
    Z: np.ndarray,
    sample_ids: np.ndarray,
    sample_meta: pd.DataFrame,
    design: str = "~ condition",
    contrast: str | np.ndarray | list[float] | None = None,
    X_expr=None,
    gene_names: np.ndarray | list[str] | None = None,
    test_intrinsic: bool = False,
    align: str = "auto",
    alpha: float = 0.05,
    n_draws: int | None = None,
    seed: int = 0,
    device: str = "auto",
    sample_blocks: np.ndarray | list | None = None,
    exposure_norm: str = "auto",
    expression_source: str = "X",
    allow_non_count: bool = False,
    labels: np.ndarray | None = None,
    n_threads: int | None = None,
) -> FulcrumResult:
    """Core NumPy/SciPy API for Fulcrum (runs under deterministic single-thread BLAS for 1..N-thread reproducibility)."""
    with _deterministic_blas():
        return _fit_arrays_impl(
            Z, sample_ids, sample_meta, design, contrast,
            X_expr=X_expr, gene_names=gene_names, test_intrinsic=test_intrinsic, align=align, alpha=alpha,
            n_draws=n_draws, seed=seed, device=device, sample_blocks=sample_blocks, exposure_norm=exposure_norm,
            expression_source=expression_source, allow_non_count=allow_non_count, labels=labels, n_threads=n_threads,
        )


def _fit_arrays_impl(
    Z: np.ndarray,
    sample_ids: np.ndarray,
    sample_meta: pd.DataFrame,
    design: str = "~ condition",
    contrast: str | np.ndarray | list[float] | None = None,
    X_expr=None,
    gene_names: np.ndarray | list[str] | None = None,
    test_intrinsic: bool = False,
    align: str = "auto",
    alpha: float = 0.05,
    n_draws: int | None = None,
    seed: int = 0,
    device: str = "auto",
    sample_blocks: np.ndarray | list | None = None,
    exposure_norm: str = "auto",
    expression_source: str = "X",
    allow_non_count: bool = False,
    labels: np.ndarray | None = None,
    n_threads: int | None = None,
) -> FulcrumResult:
    """
    Core NumPy/SciPy API for Fulcrum. Works directly on an embedding matrix Z (N, K),
    per-cell sample IDs (N,), and a sample-level metadata DataFrame indexed by sample ID.
    Pass sample_blocks (length D, aligned with sample_meta or unique sample IDs) for nested/repeated-measures designs.
    When n_draws=None (default), uses exact sequential self-stopping draws (or self-stopping wild cluster bootstrap on finite designs).

    X_expr: counts, cells x genes: whole numbers (if an estimate of ambient RNA was taken away, first round them up or down at random). With them both sides of a contrast with one degree of
    freedom are compared at the same sequencing depth and with the same numbers of cells per donor (fulcrum.depth), whether or not changes of expression are asked for (test_intrinsic,
    fulcrum.expression). Values that are not counts, and contrasts with several degrees of freedom, have a linear test (fulcrum.intrinsic); exposure_norm, and n_draws as far as expression is
    concerned, belong to that test.
    """
    t0 = time.perf_counter()
    if align not in ("auto", "none"):
        raise ValueError(f"align must be 'auto' or 'none', got {align!r}")
    if exposure_norm not in ("auto", "median_ratio", "none"):
        raise ValueError(f"exposure_norm must be 'auto', 'median_ratio', or 'none', got {exposure_norm!r}")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}")
    if not (isinstance(alpha, (int, float)) and np.isfinite(alpha) and 0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be finite in (0, 1), got {alpha!r}")
    if n_draws is not None:
        if isinstance(n_draws, bool) or not (isinstance(n_draws, (int, np.integer)) and int(n_draws) >= 1):
            raise ValueError(f"n_draws must be None or an integer >= 1, got {n_draws!r}")
    Z_chk = np.asarray(Z)
    _input_sha256 = _compute_input_sha256(Z_chk, sample_ids, design, contrast, X_expr, seed, alpha, align, sample_blocks, labels=labels)
    if Z_chk.ndim != 2:
        raise ValueError(f"Embedding Z must be 2D (N, K), got shape {Z_chk.shape}")
    if not np.all(np.isfinite(Z_chk)):
        raise ValueError("Embedding Z contains NaN or infinite values. Clean or impute before calling fulcrum.")

    # Safe finiteness check supporting sparse, dense, AND backed ('r') AnnData / h5py datasets!
    if test_intrinsic and X_expr is not None:
        if sp.issparse(X_expr):
            if not np.all(np.isfinite(X_expr.data)):
                raise ValueError("X_expr contains NaN or infinite values.")
        elif isinstance(X_expr, np.ndarray):
            if not np.all(np.isfinite(X_expr)):
                raise ValueError("X_expr contains NaN or infinite values.")

    donor_names, donor = np.unique(np.asarray(sample_ids, dtype=str), return_inverse=True)
    meta_str = sample_meta.copy()
    meta_str.index = meta_str.index.astype(str)
    missing = [d for d in donor_names if d not in meta_str.index]
    if missing:
        raise ValueError(f"Sample IDs missing from sample_meta: {missing[:5]}")
    # Samples, blocks and strata are put in an order that hangs on the cells alone, and the cells in a frame of their own: no result changes, not even in its last digit, if they are called something else
    order, cells, Z, turn, middle = _by_content(Z_chk, donor, len(donor_names))
    donor_names, donor = donor_names[order], np.argsort(order)[donor]
    if labels is not None:                                           # types are numbered as they turn up in this order, whatever they are called
        _lbl_arr = np.asarray(labels)
        if _lbl_arr.ndim != 1:
            raise ValueError(f"labels must be a 1-D array naming the type of every cell (got shape {_lbl_arr.shape}).")
        number, types = pd.factorize(_lbl_arr)
        if len(number) != len(Z_chk) or (number < 0).any():
            raise ValueError(f"labels must name the type of every cell: there are {len(number)} for {len(Z_chk)} cells, {int((number < 0).sum())} of them missing.")
        depth = effective_depth(np.bincount(donor))[0]
        if len(types) >= len(Z_chk):
            raise ValueError(
                f"labels name {len(types)} types for {len(Z_chk)} cells (a sample has only {depth:.0f} cells in effect): "
                "pass cell-type annotations rather than per-cell IDs, or leave labels out."
            )
        if len(types) > depth:
            warnings.warn(
                f"labels name {len(types)} types, exceeding the effective cells per sample ({depth:.0f}); "
                "sparse types will be retained as unsplit single leaves without crashing.",
                UserWarning,
                stacklevel=2,
            )
        number, first = pd.factorize(number[cells])
        labels, types = np.empty(len(cells), dtype=np.int64), types[first]
        labels[cells] = number
    meta_aligned = meta_str.loc[donor_names].copy()
    for col in meta_aligned.columns:
        if isinstance(meta_aligned[col].dtype, pd.CategoricalDtype):
            meta_aligned[col] = meta_aligned[col].cat.remove_unused_categories()

    # Resolve optional sample_blocks aligned to donor_names (D,)
    blocks_aligned: np.ndarray | None = None
    if sample_blocks is not None:
        if isinstance(sample_blocks, pd.Series):
            sb_s = sample_blocks.copy()
            sb_s.index = sb_s.index.astype(str)
            blocks_aligned = sb_s.loc[donor_names].to_numpy()
        else:
            sb_arr = np.asarray(sample_blocks)
            if len(sb_arr) == len(meta_str):
                sb_s = pd.Series(sb_arr, index=meta_str.index)
                blocks_aligned = sb_s.loc[donor_names].to_numpy()
            elif len(sb_arr) == len(donor_names):
                blocks_aligned = sb_arr[order]                       # they came in the order of the sorted names
            else:
                raise ValueError(f"sample_blocks length ({len(sb_arr)}) must match sample_meta ({len(meta_str)}) or unique samples ({len(donor_names)}).")
        if pd.isna(blocks_aligned).any():
            raise ValueError("sample_blocks contains missing/NaN values.")
        blocks_aligned = pd.factorize(blocks_aligned)[0]

    X, col_names, target_cols, batch_strata, target_is_cat, contrast_label = build_design_matrix(
        meta_aligned, design, contrast
    )
    batch_strata = None if batch_strata is None else pd.factorize(batch_strata)[0].astype(np.int32)

    # Handle empty (N, 0) latent embeddings cleanly without inventing structure
    if Z_chk.shape[1] == 0:
        warnings.warn(
            f"Embedding Z has 0 latent dimensions (shape {Z_chk.shape}); returning a single-leaf "
            f"no-structure FulcrumResult with zero differential abundance or state-shift calls.",
            UserWarning,
            stacklevel=2,
        )
        nothing = _build_empty_latent_result(
            N=int(Z_chk.shape[0]),
            donor_labels=np.array([f"{i:09d}" for i in range(len(order))])[donor],
            X=X,
            target_cols=target_cols,
            batch_strata=batch_strata,
            target_is_cat=target_is_cat,
            blocks_aligned=blocks_aligned,
            contrast_label=contrast_label,
            alpha=float(alpha),
            test_intrinsic=test_intrinsic,
            X_expr=X_expr,
            gene_names=gene_names,
            t0=t0,
            input_sha256=_input_sha256,
        )
        nothing.manifold = _by_name(nothing.manifold, donor_names)
        return nothing

    tset = set(target_cols)
    nuis_cols = [j for j in range(X.shape[1]) if j not in tset]
    X0 = X[:, nuis_cols]

    Xt, D, threads = X[:, target_cols].astype(np.float64), len(donor_names), (_cpu_worker_budget() if n_threads is None else _cpu_worker_budget(n_threads))

    torch_dev = _resolve_torch_device(device)

    # 1. Single-pass backed CompactCSR validation & ingest + equal-depth matching (zero temp files, zero 9.6 GB pre-load!)
    _backed_in = X_expr is not None and not sp.issparse(X_expr) and not isinstance(X_expr, (np.ndarray, CompactCSR))
    if _backed_in:
        _packed_x, _is_nc, _nc_reason = CompactCSR.ingest_backed(X_expr)
        if not _is_nc and _packed_x is not None:
            X_expr = _packed_x
    elif isinstance(X_expr, CompactCSR):
        _is_nc, _nc_reason = False, ""
    else:
        _is_nc, _nc_reason = _detect_non_count_matrix(X_expr)
    if _is_nc and not test_intrinsic:
        warnings.warn(f"Abundance is compared without bringing the donors to the same sequencing depth, because the {_nc_reason}.", UserWarning, stacklevel=2)
    fewer, test, looks, everyone = None, None, 1, slice(None)
    if X_expr is not None and not _is_nc:
        X_expr = in_rows(X_expr)
        _ctok = _COMPACT_LOOKS.set(True)
        try:
            fewer = both_sides_alike(Z, X_expr, donor, Look.at(Z, donor, D, cells, labels).plant(threads=threads)[0].leaf, Xt, within_blocks(Xt, X0, blocks_aligned), seed, threads, labels)
        finally:
            _COMPACT_LOOKS.reset(_ctok)
        looks = 1 if fewer is None else LOOKS
        if test_intrinsic and len(target_cols) >= 1:
            test = StateTest(X_expr, donor, X, target_cols[0] if len(target_cols) == 1 else target_cols, strata=batch_strata, sample_blocks=blocks_aligned, alpha=float(alpha), seed=seed, looks=min(looks, STATES))

    # 2. Trees of populations (zero simultaneous thinned CSR matrices: pre-align with counted=False, then stream ONE CompactCSR look at a time, running non-zero looks FIRST so look 0 is the ONLY retained States!)
    def _call_fewer(fn, lk: int, counted: bool):
        try:
            return fn(lk, counted)
        except TypeError:
            return fn(lk)

    seen, here, stands = [], [], []
    for look in range(looks):
        places, stay, stand, order = Z, everyone, everyone, cells
        if fewer is not None:
            places, _, stay, stand = _call_fewer(fewer, look, False)
            if len(places) < len(donor):
                order = (np.cumsum(stay) - 1)[cells[stay[cells]]]
        seen.append(Look.at(places, donor[stay], D, order, None if labels is None else labels[stay]))
        here.append(stay)
        stands.append(stand)
    if fewer is not None and hasattr(fewer, "drop_embed_state"):
        fewer.drop_embed_state()
        gc.collect()
    if align == "auto":
        bring_together(seen, here, len(donor), batch_strata, blocks_aligned, seed, threads, torch_dev=torch_dev)
    for one in seen:
        one.tree = one.plant(threads=threads)[0]
    n_st = min(looks, max(STATES, 1))
    looked_by_idx = {}
    linear = None
    in_first = None
    # Process looks in reverse order (n_st-1 .. 0) so non-zero looks drop their thinned CompactCSR immediately,
    # and base X_expr / fewer are freed right after extracting look 0 — at most ONE thinned CompactCSR ever in RAM!
    for look in range(n_st - 1, -1, -1):
        one, stay, stand = seen[look], here[look], stands[look]
        tree, origin, weights = one.tree, one.origin, np.zeros(len(donor))
        weights[stay] = one.weights
        part = QuantizedManifold.of(replace(tree, leaf=tree.leaf[stand]), origin, donor, donor_names, one.n, one.depth, weights)
        if look == 0:
            qm = part
        need_counts = (test is not None) or (look == 0 and test is None and test_intrinsic and X_expr is not None and not _is_nc and fewer is not None)
        counts = None
        if need_counts:
            if fewer is None:
                counts = X_expr
            else:
                _ctok = _COMPACT_LOOKS.set(True)
                try:
                    _, counts, _, _ = _call_fewer(fewer, look, True)
                finally:
                    _COMPACT_LOOKS.reset(_ctok)
        if look == 0 and test is None and test_intrinsic:
            linear = QuantizedManifold.of(tree, origin, donor[stay], donor_names, one.n, one.depth, one.weights), None if (X_expr is None or fewer is None or counts is None) else counts[stay]
        if look == 0 and fewer is not None and test is not None and not isinstance(counts, ThinnedView):
            fewer = None
            X_expr = None
            gc.collect()
        if test is not None:
            what_found = test.look(counts, part.cell_leaf_hard, part, look, stays=stay, threads=threads)
            looked_by_idx[look] = (part.cell_leaf_hard, {"state_p": what_found.p, "doubt": what_found.doubt, "expected": what_found.expected})
            if look == 0:
                in_first = what_found
            else:
                what_found = None
        counts = None
        if look > 0:
            gc.collect()
    looked = [looked_by_idx[k] for k in range(n_st) if k in looked_by_idx]
    M_leaves, found = len(qm.leaf_masses), {what: together(looked[::-1], what) for what in (looked[0][1] if looked else ())}
    # Compute StateChanges BEFORE building the 32-tree Forest so in_first's CompactCSR (~2 GiB at 1.26M)
    # is completely freed before Forest allocates any tree arrays (cuts peak RAM ~2.5 GiB with bit-exact parity!)
    states: StateChanges | None = None
    if test is not None:
        in_first.p, in_first.doubt, in_first.expected = (found[what][1] for what in ("state_p", "doubt", "expected"))
        states = test.result(in_first, qm, found["state_p"][0])
        in_first = None
        fewer = None
        X_expr = None
        gc.collect()
    trees, first, stand = Forest(seen, here, cells, TREES, seed, threads), seen[0], stands[0]

    # 3. One test of abundance over all trees (with universal contrast-leverage identifiability guard matching expression.py!)
    pinfo = exact_permutation_space_info(Xt if len(target_cols) > 1 else Xt[:, 0], batch_strata, bool(target_is_cat), sample_blocks=blocks_aligned)
    p_min_att = float(pinfo.get("p_min_attainable", 0.0))
    _xt_chk, _x0_chk = Xt.astype(np.float64), X0.astype(np.float64)
    if blocks_aligned is not None:
        _u_b = np.unique(blocks_aligned)
        _m_b = (blocks_aligned[:, None] == _u_b).astype(np.float64)
        if all(np.ptp(Xt[_m_b[:, j] > 0], axis=0).max() == 0 for j in range(len(_u_b))):
            _xt_chk = (_m_b.T @ _xt_chk) / np.maximum(_m_b.sum(axis=0)[:, None], 1.0)
            _x0_chk = (_m_b.T @ _x0_chk) / np.maximum(_m_b.sum(axis=0)[:, None], 1.0)
        else:
            _x0_chk = np.column_stack([_x0_chk, _m_b])
    _U0_c, _s0_c, _ = np.linalg.svd(_x0_chk, full_matrices=False)
    _Q0_c = _U0_c[:, _s0_c > 1e-10 * (_s0_c[0] if len(_s0_c) else 1.0)]
    _Xt_orth = _xt_chk - _Q0_c @ (_Q0_c.T @ _xt_chk)
    _Ux_c, _sx_c, _ = np.linalg.svd(_Xt_orth, full_matrices=False)
    _Bx_c = _Ux_c[:, _sx_c > 1e-10 * (_sx_c[0] if len(_sx_c) else 1.0)]
    _h0_c = np.square(_Q0_c).sum(axis=1)
    _hx_c = np.square(_Bx_c).sum(axis=1) if _Bx_c.size else np.zeros(len(_xt_chk))
    _active_lev = (_hx_c > 1e-10) & ((1.0 - _h0_c) > 1e-10)
    _min_res_lev = (
        float(np.min(((1.0 - _h0_c - _hx_c) / np.maximum(1.0 - _h0_c, 1e-30))[_active_lev]))
        if np.any(_active_lev) else 0.0
    )
    _eff_df = int(len(_xt_chk) - _Q0_c.shape[1] - _Bx_c.shape[1])
    # Universal conditional FWL residual-leverage identifiability: abstain whenever any contrast-active donor/block retains < 5% residual leverage after projecting out X0 ((1 - H_total) / (1 - h0) < 0.05, equivalently h_x / (1 - h0) > 0.95) or residual df < 2.
    _unidentifiable = (_min_res_lev < 0.05) or (_eff_df < 2)

    if _unidentifiable:
        warnings.warn(
            f"Design has an unidentifiable high-leverage donor or singleton arm (min residual leverage={_min_res_lev:.3f} < 0.05 or residual df={_eff_df} < 2; "
            f"p_min_attainable = {p_min_att:.3g}): abstaining from differential abundance calling.",
            UserWarning,
            stacklevel=2,
        )
        from .abundance import Changes
        da = Changes(np.ones(len(donor)), np.zeros(len(donor)), [None] * len(trees.trees), [None] * len(trees.trees), lambda level: np.ones(np.shape(level)), draws=0)
        da_lfc = np.zeros(len(donor), dtype=np.float64)
        da_score = np.zeros(len(donor), dtype=np.float64)
        da_fdr = np.ones(len(donor), dtype=np.float64)
        da_sig = np.zeros(len(donor), dtype=bool)
        da_neglog10_p = np.zeros(len(donor), dtype=np.float64)
    else:
        if p_min_att > float(alpha):
            warnings.warn(
                f"The labels can be dealt out in only {int(pinfo['b_orbit'])} ways that differ (p_min_attainable = {p_min_att:.3g}): no relabelling could bear out a call at alpha={float(alpha):.4g}. "
                "Abundance is calibrated by random signs and sizes for what the design leaves of the donors, which takes this to be as likely up as down.",
                UserWarning,
                stacklevel=2,
            )
        da = changes(trees.trees, [t.leaf[stands[l]] for t, l in zip(trees.trees, trees.of)], np.stack([seen[l].n for l in trees.of]), X0, Xt, batch_strata, blocks_aligned, float(alpha), seed, n_draws, cells,
                     threads, torch_dev=torch_dev, look_of=trees.of)
        of_cells, told = np.zeros((len(donor), 3)), [k for k, v in enumerate(da.leaf_values) if v is not None]
        if told:
            so_mem = max(1, int((_available_memory_bytes() * 0.20) // max(len(donor) * 24, 1)))
            so_flight = 1 if torch_dev is not None else max(1, min(threads, len(told), so_mem))
            with worker_pool(so_flight) as pool:
                if so_flight == 1:
                    for k in told:
                        of_cells += trees.spread_out(k, da.leaf_values[k], torch_dev=torch_dev)[stands[trees.of[k]]]
                else:
                    for part in bounded_map(pool, so_flight, lambda k: trees.spread_out(k, da.leaf_values[k])[stands[trees.of[k]]], told):
                        of_cells += part
        of_cells /= [TREES, TREES, max(len(told), 1)]
        da_lfc, da_score, da_fdr = of_cells[:, 0], np.maximum(of_cells[:, 1], 0.0), da.p
        da_sig = da_fdr <= float(alpha)
        da_neglog10_p = -np.log10(np.minimum(da.p_value(of_cells[:, 2]), 1 / (1 + np.exp(-np.minimum(of_cells[:, 2], 700.0)))))
    if da.other is not None:
        if da.reference < 0.5:
            warnings.warn(
                f"Compositional reference gauge is ambiguous from proportions alone: only {da.reference:.1%} (< 50%, the weighted-median breakdown point) of the reference weight supports the chosen "
                f"zero. Against the other mode all log2 fold-changes shift by {-da.other:+.3f} (stored on result.alt_reference_lfc_shift).",
                UserWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"Compositional reference gauge is ambiguous from proportions alone: cell-mass majority and spectral-component majority disagree by {-da.other:+.3f} log2 fold-change "
                f"(stored on result.alt_reference_lfc_shift). Supply spike-ins or absolute counts if the majority of cells may be unchanged.",
                UserWarning,
                stacklevel=2,
            )
    elif len(da_sig):
        _pos_frac = float((da_sig & (da_lfc > 0.0)).mean())
        _neg_frac = float((da_sig & (da_lfc < 0.0)).mean())
        if max(_pos_frac, _neg_frac) > 0.50:
            _dir_lbl = "up" if _pos_frac >= _neg_frac else "down"
            warnings.warn(
                f"More than half of cells ({max(_pos_frac, _neg_frac):.1%}) are called differentially abundant in one direction ({_dir_lbl}): "
                "from compositional proportions alone, majority expansion cannot be distinguished from minority contraction without an external anchor.",
                UserWarning,
                stacklevel=2,
            )

    # 4. Expression
    intr_res: IntrinsicShiftResult | None = None
    intrinsic_skipped_nc = False
    intrinsic_skipped_reason: str | None = None
    if test_intrinsic and X_expr is not None:
        if _is_nc and not allow_non_count:
            warnings.warn(
                f"Intrinsic state-shift testing skipped because {_nc_reason}. "
                "Pass raw integer UMI counts (or layer='counts'), or set allow_non_count=True to run anyway.",
                UserWarning,
                stacklevel=2,
            )
            intrinsic_skipped_nc = True
            intrinsic_skipped_reason = _nc_reason
    if test is None and test_intrinsic and X_expr is not None and not intrinsic_skipped_nc:
        intr_res = test_intrinsic_state_shift(
            first.table(), X_expr if linear[1] is None else linear[1], linear[0], X, target_cols, batch_strata, target_is_cat,
            alpha=alpha, n_draws=n_draws, seed=seed, device=device, sample_blocks=blocks_aligned, exposure_norm=exposure_norm, expression_source=expression_source,
        )
        intr_res = replace(intr_res, **{what: getattr(intr_res, what)[stand] for what in ("cell_score", "cell_fdr", "cell_sig", "cell_shift_mag")})

    # 5. The populations that are reported: those of the first tree, with the averages of their cells
    at = qm.cell_leaf_hard
    mean = lambda v: np.bincount(at, v, M_leaves) / np.maximum(np.bincount(at, minlength=M_leaves), 1)
    estimate = da.estimates[0] if da.estimates[0] is not None else np.zeros((M_leaves, 2))
    leaf_p = np.where(np.bincount(at, minlength=M_leaves) > 0, da.p_value(mean(da.odds)), 1.0)
    leaf_df = pd.DataFrame({
        "leaf_id": np.arange(M_leaves, dtype=int),
        "mass": qm.leaf_masses,
        "heat_trace_weight": first.tree.reference,
        "lfc_log2": mean(da_lfc),
        "lfc_raw_log2": estimate[:, 0],
        "se_log2": estimate[:, 1],
        "pval": leaf_p,
        "fdr": leaf_p,
        "sig": leaf_p <= float(alpha),
    })
    if labels is not None:
        leaf_df["label"] = types[qm.tree.label]
    if intr_res is not None:
        leaf_df["state_f_stat"] = intr_res.leaf_f_stat
        leaf_df["state_pval"] = intr_res.leaf_pval
        leaf_df["state_fdr"] = intr_res.leaf_fdr
        leaf_df["state_sig"] = intr_res.leaf_sig
        leaf_df["state_mag"] = intr_res.leaf_shift_mag
    state_score = state_fdr = state_sig = state_mag = state_doubt = state_community = None
    if states is not None:
        at = qm.cell_leaf_hard
        leaf_df["state_pval"], leaf_df["state_fdr"], leaf_df["state_sig"] = states.p, states.p, states.p <= alpha                  # family-wise, as for abundance
        leaf_df["state_doubt"], leaf_df["state_mag"], leaf_df["state_community"] = states.doubt, states.size, states.community
        state_fdr, state_doubt, state_mag = found["state_p"][0], found["doubt"][0], found["expected"][0] * test.per_unit
        state_sig = state_fdr <= alpha
        state_community = np.where(state_sig, states.community[at], -1)
        state_score = project_leaf_values_streaming(first.table(), qm, -np.log10(np.maximum(states.doubt, 1e-300)), device=device, label=first.label)[stand]
    elif intr_res is not None:
        state_score, state_fdr, state_sig, state_mag = intr_res.cell_score, intr_res.cell_fdr, intr_res.cell_sig, intr_res.cell_shift_mag

    return FulcrumResult(
        da_lfc=da_lfc,
        da_fdr=da_fdr,
        da_score=da_score,
        da_sig=da_sig,
        birth_index=first.birth[stand],
        normal_disp=first.moved[stand] * float(np.linalg.norm(turn[:, 0])),
        did_align=align == "auto" and M_leaves > 1 and len(np.unique(np.arange(D) if blocks_aligned is None else blocks_aligned)) > 1,
        contrast_name=contrast_label,
        calibration_regime="multires_wild_cluster_bootstrap",
        n_leaves=M_leaves,
        q_star=float(da_fdr.min(initial=1.0)),
        pi0_hat=float(np.mean(leaf_p > alpha)),
        c_hat_log2=-da.zero,
        tau_comp=float(first.tree.heat[2]),
        elapsed_s=time.perf_counter() - t0,
        leaf_table=leaf_df,
        manifold=_by_name(
            _in_the_table(replace(qm, tree=qm.tree if labels is None else replace(qm.tree, label=types[qm.tree.label])), turn, middle),
            donor_names,
        ),
        state_score=state_score,
        state_fdr=state_fdr,
        state_sig=state_sig,
        state_mag=state_mag,
        state_doubt=state_doubt,
        state_community=state_community,
        states=states,
        intrinsic=intr_res,
        gene_names=np.asarray(gene_names, dtype=str) if gene_names is not None else None,
        p_min_attainable=p_min_att,
        design_underpowered_for_alpha=bool((p_min_att > float(alpha)) or _unidentifiable),
        n_draws_used=da.draws,
        mc_se_q=float(np.sqrt(alpha * (1 - alpha) / da.draws)) if da.draws else 0.0,
        mc_se_lfdr=float(np.sqrt(alpha * (1 - alpha) / da.draws)) if da.draws else 0.0,
        reference_weight_share=da.reference,
        alt_reference_lfc_shift=None if da.other is None else -da.other,
        da_neglog10_p=da_neglog10_p,
        intrinsic_skipped_non_count=intrinsic_skipped_nc,
        intrinsic_skipped_reason=intrinsic_skipped_reason,
        input_sha256=_input_sha256,
    )


def fit(
    adata,
    design: str = "~ condition",
    sample_key: str = "donor",
    contrast: str | np.ndarray | list[float] | None = None,
    use_rep: str | None = None,
    layer: str | None = None,
    test_intrinsic: bool = False,
    align: str = "auto",
    alpha: float = 0.05,
    n_draws: int | None = None,
    seed: int = 0,
    device: str = "auto",
    block_key: str | None = None,
    exposure_norm: str = "auto",
    allow_non_count: bool = False,
    copy: bool = False,
    label_key: str | None = None,
    allow_separate_latents: bool = False,
    n_threads: int | None = None,
) -> FulcrumResult:
    """
    Drop-in AnnData API for zero-tuning continuous manifold DA and transcriptional state-shift testing.
    Supports nested/repeated-measures cohorts via block_key (e.g. block_key='patient_id' when sample_key='biopsy_id'),
    multi-DoF omnibus tests, linear contrast expressions, and backed ('r') AnnData objects.
    layer: where the counts are. Name it for the test of abundance, too: if donors on one side of the contrast were sequenced more deeply or have more cells, both sides are then compared at
    the same depth and with the same numbers of cells.
    """
    _from_pbx = is_pbx_source(adata)
    if _from_pbx:
        adata = read_pbx(adata, as_anndata=True, load_counts=True, allow_separate_latents=allow_separate_latents)
    elif copy:
        adata = adata.copy()

    _Z_auto: np.ndarray | None = None
    if use_rep is None:
        _rep_cands = (
            "X_pca", "X_latent", "X_scVI", "X_scvi", "X_scANVI",
            "X_harmony", "X_pca_harmony", "X_integrated", "X_lsi", "X_emb",
        )
        for cand in _rep_cands:
            if cand in adata.obsm:
                use_rep = cand
                break
        if use_rep is None:
            _pca_src = None
            if "counts" in adata.layers and _probe_is_raw_counts(adata.layers["counts"]):
                _pca_src = adata.layers["counts"]
            elif getattr(adata, "raw", None) is not None and _probe_is_raw_counts(adata.raw.X):
                _pca_src = adata.raw.X
            elif adata.X is not None and adata.shape[0] > 1 and adata.shape[1] > 1 and (_from_pbx or _probe_is_raw_counts(adata.X)):
                _pca_src = adata.X
            if _pca_src is not None and adata.shape[0] > 1 and _pca_src.shape[1] > 1:
                _Z_auto = compute_sparse_pca(_pca_src, n_comps=30)
                if not getattr(adata, "isbacked", False):
                    adata.obsm["X_pca"] = _Z_auto
                use_rep = "X_pca"
                if not _from_pbx:
                    warnings.warn(
                        "No embedding found in adata.obsm; automatically computed 30-component log1p sparse PCA from raw counts.",
                        UserWarning,
                        stacklevel=2,
                    )
            elif "X_xy" in adata.obsm:
                use_rep = "X_xy"
            elif "spatial" in adata.obsm:
                use_rep = "spatial"
        if use_rep is None:
            raise KeyError(
                f"No embedding found in adata.obsm (checked {', '.join(_rep_cands)}). "
                "Specify use_rep explicitly or supply raw counts for automatic PCA."
            )
    if _Z_auto is None and use_rep not in adata.obsm:
        raise KeyError(f"use_rep={use_rep!r} not found in adata.obsm ({list(adata.obsm.keys())})")
    if sample_key not in adata.obs:
        raise KeyError(f"sample_key={sample_key!r} not found in adata.obs")
    if block_key is not None and block_key not in adata.obs:
        raise KeyError(f"block_key={block_key!r} not found in adata.obs")
    if label_key is not None and label_key not in adata.obs:
        raise KeyError(f"label_key={label_key!r} not found in adata.obs")

    _s_col = adata.obs[sample_key]
    _n_na = int(_s_col.isna().sum())
    if _n_na > 0:
        raise ValueError(
            f"sample_key={sample_key!r} contains {_n_na} missing (NaN) values; "
            "filter or impute cells with missing sample IDs before calling fit()."
        )

    _Z_raw = _Z_auto if _Z_auto is not None else np.asarray(adata.obsm[use_rep])
    Z = _Z_raw if _Z_raw.dtype == np.float64 else _Z_raw.astype(np.float32, copy=False)
    sample_ids = _s_col.astype(str).to_numpy()

    design_obs_cols = _extract_design_obs_columns(design, adata.obs.columns, sample_key, block_key)
    obs_sub = adata.obs[[sample_key, *design_obs_cols]]
    grouped = obs_sub.groupby(sample_key, observed=True)
    for col in design_obs_cols:
        nunq = grouped[col].nunique(dropna=False)
        if int(nunq.max()) > 1:
            bad = nunq[nunq > 1].index.tolist()[:3]
            raise ValueError(
                f"Covariate {col!r} is not constant within sample_key={sample_key!r} (varying in {bad}). "
                f"All covariates in design and block_key must be constant within each biological sample."
            )
    sample_meta = grouped.first()
    sample_blocks = sample_meta[block_key] if block_key is not None else None
    if exposure_norm not in ("auto", "median_ratio", "none"):
        raise ValueError(f"exposure_norm must be 'auto', 'median_ratio', or 'none', got {exposure_norm!r}")

    X_expr = None
    gnames = None
    expr_source = "X"
    eff_exposure_norm = exposure_norm
    _auto_selected_raw = False
    if layer is not None:
        if layer == "raw" and "raw" not in adata.layers and getattr(adata, "raw", None) is not None:
            X_expr = adata.raw.X
            gnames = adata.raw.var_names.to_numpy(dtype=str)
            expr_source = "raw.X"
        else:
            if layer not in adata.layers:
                raise KeyError(f"layer={layer!r} not found in adata.layers ({list(adata.layers.keys())})")
            X_expr = adata.layers[layer]
            gnames = adata.var_names.to_numpy(dtype=str)
            expr_source = f"layers[{layer}]"
    else:
        _x_marked_log1p = (exposure_norm == "auto" and "log1p" in adata.uns)
        _x_is_raw = (not _x_marked_log1p) and _probe_is_raw_counts(adata.X)
        if not allow_non_count and not _x_is_raw:
            if "counts" in adata.layers and _probe_is_raw_counts(adata.layers["counts"]):
                X_expr = adata.layers["counts"]
                gnames = adata.var_names.to_numpy(dtype=str)
                expr_source = "layers[counts]"
                _auto_selected_raw = True
                warnings.warn(
                    "adata.X appears log-normalized or non-count; automatically using raw integer counts from "
                    "adata.layers['counts'] for depth equalization and expression testing. Pass layer='counts' explicitly to silence this warning.",
                    UserWarning,
                    stacklevel=2,
                )
            elif getattr(adata, "raw", None) is not None and _probe_is_raw_counts(adata.raw.X):
                X_expr = adata.raw.X
                gnames = adata.raw.var_names.to_numpy(dtype=str)
                expr_source = "raw.X"
                _auto_selected_raw = True
                warnings.warn(
                    "adata.X appears log-normalized or non-count; automatically using raw integer counts from "
                    "adata.raw.X for depth equalization and expression testing. Pass layer='raw' explicitly to silence this warning.",
                    UserWarning,
                    stacklevel=2,
                )
        if not _auto_selected_raw and test_intrinsic:
            X_expr = adata.X
            gnames = adata.var_names.to_numpy(dtype=str)
            expr_source = "X"
            if exposure_norm == "auto" and "log1p" in adata.uns:
                eff_exposure_norm = "none"
                if not allow_non_count:
                    warnings.warn(
                        "adata.uns['log1p'] is present with adata.X in use (layer=None) and no raw counts layer found: "
                        "skipping intrinsic state-shift testing on log-transformed input. Pass layer='counts' "
                        "with raw integer counts, exposure_norm='median_ratio' if adata.uns['log1p'] is stale "
                        "on integer counts, or allow_non_count=True to run anyway.",
                        UserWarning,
                        stacklevel=2,
                    )
                    X_expr = None
                else:
                    warnings.warn(
                        "adata.uns['log1p'] is present with adata.X in use (layer=None): skipping "
                        "fixed-point exposure normalization (allow_non_count=True).",
                        UserWarning,
                        stacklevel=2,
                    )

    res = fit_arrays(
        Z=Z,
        sample_ids=sample_ids,
        sample_meta=sample_meta,
        design=design,
        contrast=contrast,
        X_expr=X_expr,
        gene_names=gnames,
        test_intrinsic=test_intrinsic,
        align=align,
        alpha=alpha,
        n_draws=n_draws,
        seed=seed,
        device=device,
        sample_blocks=sample_blocks,
        exposure_norm=eff_exposure_norm,
        expression_source=expr_source,
        allow_non_count=allow_non_count,
        labels=None if label_key is None else adata.obs[label_key].to_numpy(),
        n_threads=n_threads,
    )

    # Write results cleanly into adata.obs and adata.uns when not backed read-only
    if not _from_pbx and not getattr(adata, "isbacked", False):
        adata.obs["fulcrum_da_lfc"] = res.da_lfc
        adata.obs["fulcrum_da_fdr"] = res.da_fdr
        adata.obs["fulcrum_da_score"] = res.da_score
        if res.da_neglog10_p is not None:
            adata.obs["fulcrum_da_neglog10_p"] = res.da_neglog10_p
        adata.obs["fulcrum_da_sig"] = res.da_sig
        adata.obs["fulcrum_birth_index"] = res.birth_index
        adata.obs["fulcrum_normal_disp"] = res.normal_disp
        if res.state_score is not None:
            adata.obs["fulcrum_state_score"] = res.state_score
            adata.obs["fulcrum_state_fdr"] = res.state_fdr
            adata.obs["fulcrum_state_sig"] = res.state_sig
            adata.obs["fulcrum_state_mag"] = res.state_mag
        if res.states is not None:
            adata.obs["fulcrum_state_doubt"] = res.state_doubt
            adata.obs["fulcrum_state_community"] = res.state_community
            adata.obs["fulcrum_leaf"] = res.manifold.cell_leaf_hard
        adata.uns["fulcrum"] = {
            "contrast_name": res.contrast_name,
            "calibration_regime": res.calibration_regime,
            "did_align": res.did_align,
            "n_leaves": res.n_leaves,
            "q_star": res.q_star,
            "pi0_hat": res.pi0_hat,
            "c_hat_log2": res.c_hat_log2,
            "tau_comp": res.tau_comp,
            "elapsed_s": res.elapsed_s,
            "p_min_attainable": res.p_min_attainable,
            "design_underpowered_for_alpha": res.design_underpowered_for_alpha,
            "n_draws_used": res.n_draws_used,
            "mc_se_q": res.mc_se_q,
            "mc_se_lfdr": res.mc_se_lfdr,
            "n_draws_capped": res.n_draws_capped,
            "reference_weight_share": res.reference_weight_share,
            "intrinsic_skipped_non_count": bool(res.intrinsic_skipped_non_count),
            **({"intrinsic_skipped_reason": str(res.intrinsic_skipped_reason)} if res.intrinsic_skipped_reason is not None else {}),
            **({"alt_reference_lfc_shift": float(res.alt_reference_lfc_shift)} if res.alt_reference_lfc_shift is not None else {}),
            "leaf_table": res.leaf_table,
        }
        if res.states is not None:
            adata.uns["fulcrum"]["state_n_draws_used"] = res.states.sets
            adata.uns["fulcrum"]["state_communities"] = res.states.communities
            adata.uns["fulcrum"]["state_community_holds"] = res.states.holds
            adata.uns["fulcrum"]["state_genes"] = res.gene_table(top_n=len(gnames))
            adata.uns["fulcrum"]["expression_source"] = expr_source
        if res.intrinsic is not None:
            adata.uns["fulcrum"]["state_n_draws_used"] = res.intrinsic.n_draws_used
            adata.uns["fulcrum"]["state_mc_se"] = res.intrinsic.mc_se
            adata.uns["fulcrum"]["state_n_draws_capped"] = res.intrinsic.n_draws_capped
            adata.uns["fulcrum"]["expression_source"] = res.intrinsic.expression_source
            adata.uns["fulcrum"]["exposure_norm_applied"] = res.intrinsic.exposure_norm_applied
    if test_intrinsic and X_expr is None and adata.X is not None and layer is None and exposure_norm == "auto" and "log1p" in adata.uns and not allow_non_count:
        res.intrinsic_skipped_non_count = True
        res.intrinsic_skipped_reason = "adata.uns['log1p'] is present with layer=None"
        if not getattr(adata, "isbacked", False) and "fulcrum" in adata.uns:
            adata.uns["fulcrum"]["intrinsic_skipped_non_count"] = True
            adata.uns["fulcrum"]["intrinsic_skipped_reason"] = res.intrinsic_skipped_reason
    return res
