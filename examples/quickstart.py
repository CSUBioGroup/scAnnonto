"""Minimal self-contained quickstart verifying scAnnonto installation, training, and 2,209-term inference."""

import anndata as ad
import numpy as np
import pandas as pd

from scAnnonto import scAnnontoConfig, run_scannonto


def make_synthetic_anndata(n_cells: int, n_genes: int, cl_ids: list, seed: int) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    n_types = len(cl_ids)
    # Create distinct type-specific expression profiles
    base_profiles = rng.gamma(shape=1.5, scale=1.0, size=(n_types, n_genes)).astype(np.float32)
    for t in range(n_types):
        base_profiles[t, t * 20 : (t + 1) * 20] += 8.0

    type_idx = rng.integers(0, n_types, size=n_cells)
    X = rng.poisson(np.maximum(base_profiles[type_idx], 0.05)).astype(np.float32)
    obs = pd.DataFrame(
        {"cell_ontology_id": [cl_ids[i] for i in type_idx]},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=[f"Gene_{g}" for g in range(n_genes)])
    return ad.AnnData(X=X, obs=obs, var=var)


def main() -> None:
    # Four real Cell Ontology IDs (T cell, B cell, monocyte, neutrophil)
    demo_types = ["CL:0000084", "CL:0000236", "CL:0000576", "CL:0000775"]

    adata_ref = make_synthetic_anndata(n_cells=320, n_genes=200, cl_ids=demo_types[:3], seed=0)
    adata_query = make_synthetic_anndata(n_cells=80, n_genes=200, cl_ids=demo_types, seed=1)

    config = scAnnontoConfig(
        epochs=5,
        batch_size=64,
        queue_size=256,
        n_top_genes=None,
        device="auto",
        seed=0,
    )

    result = run_scannonto(
        adata_ref=adata_ref,
        adata_query=adata_query,
        label_key="cell_ontology_id",
        config=config,
        top_k=5,
        verbose=True,
    )

    print("Score matrix shape:", result["scores"].shape)
    print("First 3 Top-1 predictions:", list(zip(result["top1_ids"][:3], result["top1_names"][:3])))


if __name__ == "__main__":
    main()
