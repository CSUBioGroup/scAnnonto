"""Expression preprocessing, k-NN neighbor graph construction, and mini-batch utilities."""

import random
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import torch


def set_seed(seed: int) -> None:
    """Set deterministic random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    """Resolve 'auto' to CUDA if available, else CPU."""
    if device == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def preprocess_reference_and_query(
    adata_ref: ad.AnnData,
    adata_query: Optional[ad.AnnData] = None,
    n_top_genes: Optional[int] = 2000,
    preprocess: bool = True,
) -> Tuple[sp.csr_matrix, Optional[sp.csr_matrix], List[str]]:
    """Align genes and optionally apply normalize_total(1e4) + log1p + HVG selection.

    HVG selection is fitted strictly on the reference expression matrix to prevent
    any target-domain leakage, and the selected gene panel is applied identically to
    both reference and query datasets.
    """
    ref = adata_ref.copy()
    if adata_query is not None:
        common_genes = ref.var_names.intersection(adata_query.var_names, sort=False)
        if len(common_genes) == 0:
            raise ValueError("No overlapping genes found between reference and query AnnData.")
        ref = ref[:, common_genes].copy()
        qry = adata_query[:, common_genes].copy()
    else:
        qry = None

    if preprocess:
        sc.pp.normalize_total(ref, target_sum=1e4)
        sc.pp.log1p(ref)
        if qry is not None:
            sc.pp.normalize_total(qry, target_sum=1e4)
            sc.pp.log1p(qry)

        if n_top_genes is not None and ref.n_vars > n_top_genes:
            sc.pp.highly_variable_genes(ref, n_top_genes=n_top_genes, flavor="seurat")
            hv_mask = ref.var["highly_variable"].to_numpy()
            ref = ref[:, hv_mask].copy()
            if qry is not None:
                qry = qry[:, hv_mask].copy()

    X_ref = sp.csr_matrix(ref.X, dtype=np.float32)
    X_qry = sp.csr_matrix(qry.X, dtype=np.float32) if qry is not None else None
    return X_ref, X_qry, list(ref.var_names)


def build_within_type_neighbors(
    X: sp.csr_matrix,
    labels: Sequence[str],
    n_neighbors: int = 3,
    n_pcs: int = 50,
    seed: int = 0,
) -> np.ndarray:
    """Find n_neighbors expression-space nearest neighbors within each seen cell type."""
    n_cells = X.shape[0]
    n_comp = min(n_pcs, X.shape[1] - 1, max(2, n_cells - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    X_pca = svd.fit_transform(X).astype(np.float32)

    labels_arr = np.asarray(labels, dtype=str)
    neighbors = np.zeros((n_cells, n_neighbors), dtype=np.int64)

    for cl in np.unique(labels_arr):
        idx = np.flatnonzero(labels_arr == cl)
        if len(idx) == 1:
            neighbors[idx] = idx[0]
            continue
        k_eff = min(n_neighbors + 1, len(idx))
        nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
        nn.fit(X_pca[idx])
        local_nn = nn.kneighbors(X_pca[idx], return_distance=False)
        # Drop self (column 0) and pad by cycling if a rare type has < n_neighbors+1 cells
        nbrs = local_nn[:, 1:]
        if nbrs.shape[1] < n_neighbors:
            reps = (n_neighbors + nbrs.shape[1] - 1) // nbrs.shape[1]
            nbrs = np.tile(nbrs, (1, reps))[:, :n_neighbors]
        neighbors[idx] = idx[nbrs]

    return neighbors


def iter_training_batches(
    X: sp.csr_matrix,
    y_local: np.ndarray,
    labels_str: Sequence[str],
    neighbors: np.ndarray,
    weight_map: Dict[str, np.ndarray],
    batch_size: int = 256,
    seed: int = 0,
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield shuffled mini-batches of (anchor_X, neighbor_X, y_local, hierarchy_W)."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    perm = rng.permutation(n)
    labels_arr = np.asarray(labels_str, dtype=str)

    for start in range(0, n, batch_size):
        idx = perm[start : start + batch_size]
        if len(idx) < 2:
            continue
        bx = X[idx].toarray().astype(np.float32)
        bn_idx = neighbors[idx].reshape(-1)
        bn = X[bn_idx].toarray().astype(np.float32)
        by = y_local[idx]
        bw = np.stack([weight_map[cl] for cl in labels_arr[idx]], axis=0).astype(np.float32)
        yield bx, bn, by, bw
