"""Command-line interface for running scAnnonto on AnnData (.h5ad) files."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scannonto import ScAnnontoConfig, run_scannonto


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train scAnnonto on a reference .h5ad and annotate a query .h5ad across 2,209 Cell Ontology terms."
    )
    parser.add_argument("--ref", type=str, required=True, help="Path to reference AnnData (.h5ad).")
    parser.add_argument("--query", type=str, required=True, help="Path to query AnnData (.h5ad).")
    parser.add_argument(
        "--label-key",
        type=str,
        default="cell_ontology_id",
        help="Column in ref.obs containing Cell Ontology IDs (e.g., CL:0000576).",
    )
    parser.add_argument("--out-dir", type=str, default="results", help="Output directory.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=256, help="Training mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of Top-k candidates to export.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda:0, or cpu.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Skip normalize_total + log1p + HVG selection (use input matrices as-is).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adata_ref = ad.read_h5ad(args.ref)
    adata_query = ad.read_h5ad(args.query)

    config = ScAnnontoConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
        preprocess=not args.no_preprocess,
    )

    result = run_scannonto(
        adata_ref=adata_ref,
        adata_query=adata_query,
        label_key=args.label_key,
        config=config,
        top_k=args.top_k,
        verbose=True,
    )

    # Save full-vocabulary (n_query, 2209) native cosine score matrix
    np.save(out_dir / "scores_2209.npy", result["scores"])

    # Save human-readable Top-k annotation table
    top_ids = result[f"top{args.top_k}_ids"]
    top_names = result[f"top{args.top_k}_names"]
    df_out = pd.DataFrame({"cell_id": adata_query.obs_names.astype(str)})
    for k in range(args.top_k):
        df_out[f"top{k + 1}_cl_id"] = top_ids[:, k]
        df_out[f"top{k + 1}_name"] = top_names[:, k]
    df_out.to_csv(out_dir / "predictions.csv", index=False)

    print(f"[scAnnonto] Saved predictions to {out_dir / 'predictions.csv'} and scores to {out_dir / 'scores_2209.npy'}.")


if __name__ == "__main__":
    main()
