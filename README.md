# Fulcrum

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/fulcrum/blob/main/paper/fulcrum.pdf)
[![PyPI](https://img.shields.io/pypi/v/fulcrum-sc.svg)](https://pypi.org/project/fulcrum-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Fulcrum finds which cell populations change in abundance and which change their gene expression across donors in single-cell studies, without requiring pre-defined clusters or dataset-specific tuning.

![Fulcrum overview: accuracy against existing methods, null calibration under unequal depth, optional cell-type labels, and million-cell memory scaling](figures/fulcrum_overview.png)

*Overview figure. **A**, Mean AUPRC on 16 held-out cohorts (>1.5M cells, 160 planted studies) and false-alarm rate across 32 unchanged studies (reference blind benchmark measured on v0.21.0). **B**, False-alarm rates across donor shuffles, 3× read-depth gaps, and simulated multi-group controls with 95% Wilson intervals; on the 80 held-out donor shuffles, Fulcrum called 8 abundance false alarms (propeller called 4). **C**, Fulcrum, propeller, and edgeR given the same cell-type labels across 46 held-out public cohorts (4M cells, 273 studies), alongside label-free Fulcrum. **D**, Peak memory and run time on CPU with zero temporary disk files; only the lupus atlas is real data (in-memory 45.1 GiB reference measured on v0.19.0, where backed mode used 12.6 GiB with identical gene calls).*

## Why Fulcrum

- **Finds fine-grained changes without clusters.** Cluster-based pseudobulk methods miss rare subpopulations, continuous trajectories, and shifts inside a broad cell type. Fulcrum partitions cells across a multi-scale forest of randomized trees and tests every population at the donor level.
- **Resists compositional closure.** When one large cell type expands sharply, neighborhood tests often flag most unchanged cells as depleted. Fulcrum anchors its baseline with a two-walker spectral gauge so unchanged populations stay centered at zero, and warns whenever the reference baseline is ambiguous.
- **Separates abundance, sequencing depth, and gene expression.** When you pass raw counts, Fulcrum equalizes sequencing depth and donor cell counts across conditions before testing both abundance and per-population gene expression, keeping false alarms near 5% across unequal-depth controls.
- **Scales to millions of cells on ordinary hardware.** Backed HDF5 inputs, a compact sparse count representation, a matrix-free donor-space solver, and optional compiled loops run a 1.26-million-cell, 30,000-gene lupus atlas in 17.3 GiB of RAM (50 min) and a 2,600-donor, 30,000-gene backed biobank in 2.8 GiB (5.4 min) with zero temporary disk files.

## Installation

```bash
pip install fulcrum-sc
```

Optional CUDA GPU acceleration (used automatically for large cohorts or with `device="cuda"`):

```bash
pip install "fulcrum-sc[gpu]"
```

## Quickstart

Fulcrum reads in-memory or backed `AnnData` objects (`.h5ad`), single or multi-file `.pbx` cell archives, and raw NumPy arrays.

```python
import anndata as ad
import fulcrum as fl

adata = ad.read_h5ad("cohort.h5ad", backed="r")  # or pass "cohort.pbx" directly

res = fl.fit(
    adata,
    design="~ condition + batch + age",
    sample_key="donor_id",
    contrast="condition",       # supports multi-group contrasts, splines, and paired designs
    block_key=None,             # set to patient_id for repeated biopsies or timepoints
    use_rep="X_pca",            # any cell embedding (X_pca, X_scVI, etc.)
    layer="counts",             # raw integer counts enable depth equalization and expression testing
    label_key=None,             # optional column of trusted cell-type labels
    test_intrinsic=True,
    align="auto",
    device="auto",
)

print(f"Abundance hits: {res.da_sig.mean():.1%}")
print(res.leaf_table.head())
if res.state_sig is not None:
    print(f"Expression hits: {res.state_sig.mean():.1%}")
    print(res.gene_table(top_n=20))
```

For raw arrays without `AnnData`:

```python
res = fl.fit_arrays(
    Z=embedding,                # (N, K) array of cell coordinates
    sample_ids=donor_ids,       # (N,) donor label per cell
    sample_meta=donor_df,       # DataFrame indexed by donor ID
    design="~ condition + batch",
    contrast="condition",
)
```

## Headline Results

Reproduce all open benchmarks and negative controls: `python3 benchmarks/reproduce.py --quick` (self-contained, <1 min) or `python3 benchmarks/reproduce.py --all --data-dir ./data` (downloads public datasets).

| Benchmark | Fulcrum | Reference / Comparator |
|---|---|---|
| Held-out abundance (16 cohorts, >1.5M cells) | **0.373** AUPRC, 0/32 unchanged nulls | propeller 0.279 AUPRC (2/32 unchanged; 4/80 vs 8/80 donor shuffles) |
| Unequal-depth controls (100 3× thinned splits, Wilk & Kong) | **2%** abundance, **0%** expression alarms | Nominal 5% error rate (3-arm held-out depth: 0/16 abundance, 1/16 expression) |
| Annotated cell types (46 public cohorts, 4M cells) | **0.649** AUPRC, **6%** false calls | propeller 0.614 AUPRC (32% false calls) |
| Multi-group expression (simulated 3–4 arm controls) | **5%** null alarms, **100%** planted recall | Exact multi-group quadratic contrast |
| Perez lupus atlas (1.26M cells, 274 donors, 30k genes) | **17.3 GiB** backed RAM, 0 temp files | 45.1 GiB in-memory (2.6× memory reduction) |

## How It Works

Fulcrum runs a single statistical pipeline across binary, continuous, paired, and multi-group designs. When raw integer counts are supplied, it equalizes sequencing depth and donor cell counts across multiple stratified looks without copying the count matrix. It then grows a 32-tree multi-scale forest along top local covariance eigenvectors, aligns technical donor shifts in streaming blocks, and anchors the compositional baseline with two-walker heat-trace weights:

$$
\tilde{v}_m \propto \left(1 - e^{-N_{\text{eff}} \omega_m}\right) \frac{D_{\text{eff}}(m)}{D} \left(e^{-2 \tau_{\text{comp}} L}\right)_{mm}
$$

Donor-level abundance shifts are scored across all 32 trees using multi-scale empirical-Bayes moderation and a wild cluster bootstrap that accounts for shared donor noise, while intrinsic gene-expression shifts are calibrated by donor-label permutations with per-population gene attribution. See [docs/DEPTH_AND_EXPRESSION.md](docs/DEPTH_AND_EXPRESSION.md) for the mathematical details.

## Important Usage Notes

- **Pass raw counts when sequencing depth differs.** Log-normalized or scaled inputs cannot be depth-equalized from embeddings alone; pass raw integer counts via `layer=` (or include `log_depth` in `design`).
- **Use `labels=` / `label_key=` only with trusted annotations.** Supplying cell-type labels improves accuracy when the biological shift aligns with those boundaries. When labels are uncertain or noisy, use the default label-free setting (`label_key=None`).
- **Multi-file `.pbx` inputs with separate embeddings.** When passing a list of `.pbx` files with per-file `latent` embeddings, Fulcrum omits them by default with a warning and computes one shared PCA from counts (pass `allow_separate_latents=True` only when files already share an aligned embedding).
- **Very small cohorts and majority shifts.** Singleton-arm designs abstain cleanly when the design cannot support a valid test, and Fulcrum warns via `result.alt_reference_lfc_shift` whenever no single baseline holds a majority of reference weight.

## Citation & Links

Full version history and historical release notes live in [CHANGELOG.md](CHANGELOG.md). For citation details see [CITATION.cff](CITATION.cff):

```bibtex
@software{tarashansky2026fulcrum,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {Fulcrum: Zero-Tuning Continuous Manifold Differential Abundance and Transcriptional State-Shift Inference},
  year    = {2026},
  url     = {https://github.com/openevidence/fulcrum},
  note    = {Corresponding author: OpenEvidence}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
