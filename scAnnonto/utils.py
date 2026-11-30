"""Expression preprocessing, k-NN neighbor graph construction, and mini-batch utilities."""

import math
import random
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
import torch


def set_seed(seed: int) -> None:
    """Set deterministic random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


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
    seed: int = 0,
) -> np.ndarray:
    """Find top expression-space cosine neighbors filtered to matching seen cell types.

    Uses hnswlib cosine HNSW when available (exact match to the paper's benchmark
    pipeline), with a scikit-learn cosine NearestNeighbors fallback otherwise.
    """
    n_cells = X.shape[0]
    labels_arr = np.asarray(labels, dtype=str)
    X_dense = X.toarray().astype(np.float32) if sp.issparse(X) else np.asarray(X, dtype=np.float32)
    k_query = min(max(20, 2 * n_neighbors + 1), n_cells)

    try:
        import hnswlib

        index = hnswlib.Index(space="cosine", dim=X_dense.shape[1])
        index.init_index(
            max_elements=max(95536, n_cells),
            ef_construction=600,
            random_seed=seed,
            M=100,
        )
        index.set_num_threads(1)
        index.set_ef(600)
        index.add_items(X_dense)
        raw_nbrs, _ = index.knn_query(X_dense, k=k_query)
        raw_nbrs = raw_nbrs[:, 1:]
    except ImportError:
        nn = NearestNeighbors(n_neighbors=k_query, metric="cosine")
        nn.fit(X_dense)
        raw_nbrs = nn.kneighbors(X_dense, return_distance=False)[:, 1:]

    neighbors = np.zeros((n_cells, n_neighbors), dtype=np.int64)
    search_k = min(2 * n_neighbors, raw_nbrs.shape[1])
    for i in range(n_cells):
        count = 0
        yi = labels_arr[i]
        for j in range(search_k):
            if count == n_neighbors:
                break
            nb_idx = int(raw_nbrs[i, j])
            if labels_arr[nb_idx] == yi:
                neighbors[i, count] = nb_idx
                count += 1

    return neighbors


def iter_training_batches(
    X: sp.csr_matrix,
    y_local: np.ndarray,
    labels_str: Sequence[str],
    neighbors: np.ndarray,
    weight_map: Dict[str, np.ndarray],
    batch_size: int = 256,
    n_sample_neighbors: int = 2,
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield shuffled complete mini-batches of (anchor_X, neighbor_X, y_local, hierarchy_W)."""
    n = X.shape[0]
    perm = np.random.permutation(n)
    labels_arr = np.asarray(labels_str, dtype=str)

    n_complete = int(math.floor(n / batch_size))
    if n_complete == 0:
        starts = [(0, n)]
    else:
        starts = [(k * batch_size, (k + 1) * batch_size) for k in range(n_complete)]

    k_sample = min(n_sample_neighbors, neighbors.shape[1])
    for start, end in starts:
        idx = perm[start:end]
        if len(idx) < 2:
            continue
        bx = X[idx].toarray().astype(np.float32) if sp.issparse(X) else np.asarray(X[idx], dtype=np.float32)
        batch_nbrs = neighbors[idx]
        bn_idx = np.array([np.random.choice(nei, k_sample) for nei in batch_nbrs], dtype=np.int64).reshape(-1)
        bn = X[bn_idx].toarray().astype(np.float32) if sp.issparse(X) else np.asarray(X[bn_idx], dtype=np.float32)
        by = y_local[idx]
        bw = np.stack([weight_map[cl] for cl in labels_arr[idx]], axis=0).astype(np.float32)
        yield bx, bn, by, bw
