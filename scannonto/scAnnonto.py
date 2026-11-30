"""High-level scAnnonto training and full-vocabulary inference interface."""

from typing import Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch

from .config import ScAnnontoConfig
from .model import ScAnnontoNet
from .ontology import CellOntology
from .utils import (
    build_within_type_neighbors,
    iter_training_batches,
    preprocess_reference_and_query,
    resolve_device,
    set_seed,
)


class ScAnnonto:
    """Ontology-grounded open-set single-cell annotation model.

    Connects single-cell transcriptomes to 2,209 fixed structural-semantic Cell Ontology
    prototypes through multi-relation-guided representation learning.
    """

    def __init__(self, config: Optional[ScAnnontoConfig] = None) -> None:
        self.config = config or ScAnnontoConfig()
        self.device = resolve_device(self.config.device)
        self.ontology = CellOntology(
            obo_path=self.config.obo_path,
            prototype_path=self.config.prototype_path,
        )
        self.model: Optional[ScAnnontoNet] = None
        self.feature_genes: List[str] = []
        self.seen_terms: List[str] = []
        self.loss_history: List[Dict[str, float]] = []

    def fit(
        self,
        X_ref: sp.csr_matrix,
        labels: List[str],
        feature_genes: Optional[List[str]] = None,
        verbose: bool = True,
    ) -> "ScAnnonto":
        """Train scAnnonto on a preprocessed reference expression matrix and CL labels."""
        set_seed(self.config.seed)

        # Filter to cells whose labels belong to the 2,209-term Cell Ontology vocabulary
        labels_arr = np.asarray(labels, dtype=str)
        valid_mask = np.isin(labels_arr, self.ontology.cl_ids)
        if not valid_mask.all():
            n_drop = int((~valid_mask).sum())
            if verbose:
                print(f"[scAnnonto] Skipping {n_drop} reference cells outside the 2,209-term CL vocabulary.")
            X_ref = X_ref[valid_mask]
            labels_arr = labels_arr[valid_mask]

        if X_ref.shape[0] < 2:
            raise ValueError("Reference dataset must contain at least 2 valid CL-mapped cells.")

        self.feature_genes = list(feature_genes) if feature_genes is not None else []
        self.seen_terms = sorted(np.unique(labels_arr).tolist())
        seen_to_local = {cl: i for i, cl in enumerate(self.seen_terms)}
        seen_indices = np.asarray(
            [self.ontology.id_to_idx[cl] for cl in self.seen_terms], dtype=np.int64
        )
        y_local = np.asarray([seen_to_local[cl] for cl in labels_arr], dtype=np.int64)

        # Build expression-space neighbors and full-ontology signed hierarchy weights
        neighbors = build_within_type_neighbors(
            X_ref,
            labels_arr,
            n_neighbors=self.config.n_neighbors,
            seed=self.config.seed,
        )
        weight_map = self.ontology.build_signed_hierarchy_weights(self.seen_terms)

        self.model = ScAnnontoNet(
            in_features=X_ref.shape[1],
            prototypes=self.ontology.prototypes,
            struct_prototypes=self.ontology.struct_prototypes,
            seen_indices=seen_indices,
            config=self.config,
        ).to(self.device)

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        self.loss_history = []
        for epoch in range(self.config.epochs):
            self.model.train()
            sums = np.zeros(4, dtype=np.float64)
            n_batches = 0
            for bx, bn, by, bw in iter_training_batches(
                X_ref,
                y_local,
                labels_arr,
                neighbors,
                weight_map,
                batch_size=self.config.batch_size,
                seed=self.config.seed + epoch,
            ):
                bx_t = torch.as_tensor(bx, dtype=torch.float32, device=self.device)
                bn_t = torch.as_tensor(bn, dtype=torch.float32, device=self.device)
                by_t = torch.as_tensor(by, dtype=torch.long, device=self.device)
                bw_t = torch.as_tensor(bw, dtype=torch.float32, device=self.device)

                loss, l_ce, l_con, l_hie = self.model.compute_losses(bx_t, bn_t, by_t, bw_t)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                sums += np.array([loss.item(), l_ce.item(), l_con.item(), l_hie.item()])
                n_batches += 1

            avg = sums / max(1, n_batches)
            record = {
                "epoch": epoch + 1,
                "loss": float(avg[0]),
                "loss_ce": float(avg[1]),
                "loss_con": float(avg[2]),
                "loss_hie": float(avg[3]),
            }
            self.loss_history.append(record)
            if verbose and ((epoch + 1) == 1 or (epoch + 1) % 5 == 0 or (epoch + 1) == self.config.epochs):
                print(
                    f"[scAnnonto] Epoch {epoch + 1:02d}/{self.config.epochs} | "
                    f"loss={record['loss']:.4f} (CE={record['loss_ce']:.4f}, "
                    f"con={record['loss_con']:.4f}, hie={record['loss_hie']:.2f})"
                )

        self.model.eval()
        return self

    @torch.inference_mode()
    def predict(
        self,
        X_query: sp.csr_matrix,
        top_k: int = 5,
        batch_size: int = 2048,
    ) -> Dict[str, np.ndarray]:
        """Score query cells against all 2,209 fixed Cell Ontology prototypes."""
        if self.model is None:
            raise RuntimeError("Model must be trained with fit() before calling predict().")

        self.model.eval()
        n_cells = X_query.shape[0]
        parts = []
        for start in range(0, n_cells, batch_size):
            blk = X_query[start : start + batch_size]
            arr = blk.toarray() if sp.issparse(blk) else np.asarray(blk)
            xb = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
            parts.append(self.model.score_all_types(xb).cpu().numpy())

        scores = np.concatenate(parts, axis=0)
        top_ids, top_names = self.ontology.format_predictions(scores, top_k=top_k)
        return {
            "scores": scores,
            "cl_ids": np.asarray(self.ontology.cl_ids, dtype=object),
            "top1_ids": top_ids[:, 0],
            "top1_names": top_names[:, 0],
            f"top{top_k}_ids": top_ids,
            f"top{top_k}_names": top_names,
        }


def run_scannonto(
    adata_ref: ad.AnnData,
    adata_query: ad.AnnData,
    label_key: str = "cell_ontology_id",
    config: Optional[ScAnnontoConfig] = None,
    top_k: int = 5,
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """End-to-end convenience wrapper for reference training and query annotation."""
    cfg = config or ScAnnontoConfig()
    if label_key not in adata_ref.obs:
        raise KeyError(f"Column '{label_key}' not found in adata_ref.obs.")

    X_ref, X_qry, genes = preprocess_reference_and_query(
        adata_ref,
        adata_query,
        n_top_genes=cfg.n_top_genes,
        preprocess=cfg.preprocess,
    )
    labels = adata_ref.obs[label_key].astype(str).tolist()

    runner = ScAnnonto(config=cfg)
    runner.fit(X_ref, labels, feature_genes=genes, verbose=verbose)
    result = runner.predict(X_qry, top_k=top_k)
    result["model"] = runner
    return result
