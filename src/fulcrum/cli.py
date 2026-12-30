"""Command-line interface for Fulcrum (Nextflow/Snakemake/HPC batch pipelines)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fulcrum",
        description="Fulcrum: zero-tuning continuous manifold differential abundance & state-shift testing.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    pf = sub.add_parser("fit", help="Fit Fulcrum on a .h5ad or .pbx single-cell cohort.")
    pf.add_argument("inputs", nargs="+", help="Input .h5ad path or one or more .pbx paths/URLs.")
    pf.add_argument("--design", required=True, help="Patsy design formula (e.g. '~ condition + batch').")
    pf.add_argument("--sample-key", required=True, help="Column in obs identifying biological donors/samples.")
    pf.add_argument("--contrast", default=None, help="Contrast term name or linear contrast expression.")
    pf.add_argument("--use-rep", default=None, help="Embedding key in obsm (auto-detected if omitted).")
    pf.add_argument("--layer", default=None, help="Raw count layer name (or 'raw' for adata.raw.X).")
    pf.add_argument("--label-key", default=None, help="Optional trusted cell-type annotation column in obs.")
    pf.add_argument("--block-key", default=None, help="Optional repeated-measures blocking column in obs.")
    pf.add_argument("--test-intrinsic", action="store_true", help="Also test per-population gene expression shifts.")
    pf.add_argument("--backed", action="store_true", help="Open .h5ad in read-only backed mode.")
    pf.add_argument("--align", default="auto", choices=["auto", "none"], help="Donor alignment mode.")
    pf.add_argument("--alpha", type=float, default=0.05, help="Family-wise error rate threshold.")
    pf.add_argument("--seed", type=int, default=0, help="Deterministic random seed.")
    pf.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Compute device.")
    pf.add_argument("--n-threads", type=int, default=None, help="CPU worker thread count.")
    pf.add_argument("--allow-separate-latents", action="store_true", help="Keep per-file latents when concatenating multiple .pbx files.")
    pf.add_argument("-o", "--out-dir", required=True, help="Output directory for tables and saved result.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "fit":
        import anndata as ad
        import fulcrum as fl
        from ._pbx import is_pbx_source

        src = args.inputs[0] if len(args.inputs) == 1 else list(args.inputs)
        opened = None
        if is_pbx_source(src):
            data = src
        else:
            if len(args.inputs) != 1:
                parser.error("Multiple input files are supported only for .pbx archives.")
            opened = ad.read_h5ad(args.inputs[0], backed="r" if args.backed else None)
            data = opened
        try:
            res = fl.fit(
                data,
                design=args.design,
                sample_key=args.sample_key,
                contrast=args.contrast,
                use_rep=args.use_rep,
                layer=args.layer,
                test_intrinsic=args.test_intrinsic,
                align=args.align,
                alpha=args.alpha,
                seed=args.seed,
                device=args.device,
                block_key=args.block_key,
                label_key=args.label_key,
                allow_separate_latents=args.allow_separate_latents,
                n_threads=args.n_threads,
            )
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            res.leaf_table.to_csv(out_dir / "leaf_table.tsv", sep="	", index=False)
            obs_idx = opened.obs_names if opened is not None else None
            res.to_obs_df(index=obs_idx).to_csv(out_dir / "obs.tsv", sep="	")
            if res.states is not None or res.intrinsic is not None:
                res.gene_table(top_n=200).to_csv(out_dir / "gene_table.tsv", sep="	", index=False)
            res.save(out_dir / "result")
        finally:
            if opened is not None and getattr(opened, "isbacked", False):
                opened.file.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
