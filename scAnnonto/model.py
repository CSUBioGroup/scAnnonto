"""Core scAnnonto neural architecture and multi-relation learning objectives."""

from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import scAnnontoConfig


class DualHeadCellEncoder(nn.Module):
    """Expression encoder with separate classification and contrastive projection heads.

    Maps single-cell expression profiles x_i -> h_i ->
      - classification projection z_i = [z_i^struct; z_i^sem] in R^1024
      - contrastive projection q_i in R^{d_c}
    """

    def __init__(self, in_features: int, config: scAnnontoConfig) -> None:
        super().__init__()
        self.struct_dim = config.struct_dim
        self.proto_dim = config.proto_dim

        # Shared cellular expression encoder
        enc_layers = [nn.Dropout(p=config.dropout)]
        prev = in_features
        for i, hdim in enumerate(config.encoder_dims):
            enc_layers.append(nn.Linear(prev, hdim))
            if i < len(config.encoder_dims) - 1:
                enc_layers.append(nn.ReLU())
            prev = hdim
        self.encoder = nn.Sequential(*enc_layers)

        # Classification projection head -> 1,024-D dual-block prototype space
        cls_layers = [nn.Dropout(p=config.dropout)]
        c_prev = prev
        for hdim in config.classifier_dims:
            cls_layers.append(nn.Linear(c_prev, hdim))
            cls_layers.append(nn.ReLU())
            cls_layers.append(nn.Dropout(p=config.dropout))
            c_prev = hdim
        cls_layers.append(nn.Linear(c_prev, config.proto_dim))
        self.classifier = nn.Sequential(*cls_layers)
        # Zero-initialize the semantic block so early gradients follow the fixed semantic prototypes cleanly
        with torch.no_grad():
            self.classifier[-1].weight[config.struct_dim :].zero_()
            self.classifier[-1].bias[config.struct_dim :].zero_()

        # Contrastive projection head
        if config.use_contrastive_mlp:
            self.contrastive_head = nn.Sequential(
                nn.Linear(prev, prev),
                nn.BatchNorm1d(prev),
                nn.ReLU(),
                nn.Linear(prev, prev),
            )
        else:
            self.contrastive_head = nn.Linear(prev, prev)

    def encode_contrastive(self, x: torch.Tensor) -> torch.Tensor:
        return self.contrastive_head(self.encoder(x))

    def encode_classification(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.contrastive_head(h), self.classifier(h)


class ScAnnontoNet(nn.Module):
    """scAnnonto network combining fixed dual-block prototypes with 3-relation learning.

    Three coordinated objectives:
      1. L_CE  (Cell-Type):  Seen-class cosine cross-entropy against fixed dual-block prototypes.
      2. L_con (Cell-Cell):  Neighbour-guided momentum contrast with FIFO negative key queue.
      3. L_hie (Type-Type):  Full-ontology signed hierarchy constraint on the 256-D structural block
                             across all 2,209 fixed structural prototypes.
    """

    def __init__(
        self,
        in_features: int,
        prototypes: np.ndarray,
        struct_prototypes: np.ndarray,
        seen_indices: np.ndarray,
        config: scAnnontoConfig,
    ) -> None:
        super().__init__()
        self.config = config
        self.rep_dim = config.encoder_dims[-1]

        self.encoder_q = DualHeadCellEncoder(in_features, config)
        self.encoder_k = DualHeadCellEncoder(in_features, config)
        for pk, pq in zip(self.encoder_k.parameters(), self.encoder_q.parameters()):
            pk.data.copy_(pq.data)
            pk.requires_grad = False

        # Fixed, unit-normalized 2,209-term prototypes (never updated during training)
        proto_t = F.normalize(torch.as_tensor(prototypes, dtype=torch.float32), dim=-1)
        struct_t = F.normalize(torch.as_tensor(struct_prototypes, dtype=torch.float32), dim=-1)
        seen_idx_t = torch.as_tensor(seen_indices, dtype=torch.long)

        self.register_buffer("prototypes", proto_t)               # (2209, 1024)
        self.register_buffer("struct_prototypes", struct_t)       # (2209, 256)
        self.register_buffer("seen_indices", seen_idx_t)          # (n_seen,)
        self.register_buffer("seen_prototypes", proto_t[seen_idx_t])  # (n_seen, 1024)

        # FIFO negative key queue for momentum contrast
        self.register_buffer(
            "queue",
            F.normalize(torch.randn(config.queue_size, self.rep_dim), dim=-1),
        )
        self.queue_ptr = 0

    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        m = self.config.momentum
        for pk, pq in zip(self.encoder_k.parameters(), self.encoder_q.parameters()):
            pk.data.mul_(m).add_(pq.data, alpha=1.0 - m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor) -> None:
        n_keys = keys.size(0)
        q_size = self.config.queue_size
        if n_keys >= q_size:
            self.queue.copy_(keys[-q_size:].detach())
            self.queue_ptr = 0
            return
        end = self.queue_ptr + n_keys
        if end <= q_size:
            self.queue[self.queue_ptr:end] = keys.detach()
        else:
            first = q_size - self.queue_ptr
            self.queue[self.queue_ptr:] = keys[:first].detach()
            self.queue[:n_keys - first] = keys[first:].detach()
        self.queue_ptr = end % q_size

    def compute_losses(
        self,
        x_anchor: torch.Tensor,
        x_neighbors: torch.Tensor,
        y_seen_local: torch.Tensor,
        hierarchy_weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute total loss and individual (L_CE, L_con, L_hie) components."""
        q_con, z_cls = self.encoder_q(x_anchor)
        q_con = F.normalize(q_con, dim=-1)

        # 1. Cell-Type classification loss (L_CE) over seen fixed prototypes
        z_norm = F.normalize(z_cls, dim=-1)
        seen_logits = self.config.cosine_scale * (z_norm @ self.seen_prototypes.T)
        loss_ce = F.cross_entropy(seen_logits, y_seen_local)

        # 2. Type-Type full-ontology signed hierarchy loss (L_hie) on 256-D structural block
        z_struct = F.normalize(z_cls[:, : self.config.struct_dim], dim=-1)
        u_struct = z_struct @ self.struct_prototypes.T  # (B, 2209)
        w_pos = hierarchy_weights.clamp_min(0.0)
        w_neg = (-hierarchy_weights).clamp_min(0.0)
        loss_hie = (w_pos * (1.0 - u_struct) + w_neg * F.relu(u_struct)).sum(dim=-1).mean()

        # 3. Cell-Cell neighbour-guided momentum contrastive loss (L_con)
        batch_size = x_anchor.size(0)
        c_nn = x_neighbors.size(0) // batch_size
        q_rep = q_con.unsqueeze(1).expand(-1, c_nn, -1).reshape(-1, q_con.size(1))

        with torch.no_grad():
            self._momentum_update_key_encoder()
            k_self = F.normalize(self.encoder_k.encode_contrastive(x_anchor), dim=-1)
            k_nn = F.normalize(self.encoder_k.encode_contrastive(x_neighbors), dim=-1)

        lam = self.config.neighbor_weight
        pos_self = (1.0 - lam) * (q_con * k_self).sum(dim=-1, keepdim=True)
        pos_nn = (lam / c_nn) * (q_rep * k_nn).sum(dim=-1).view(batch_size, c_nn)
        pos_sim = torch.cat([pos_self, pos_nn], dim=1)
        neg_sim = q_con @ self.queue.clone().detach().T

        temp = self.config.temperature
        loss_con = -(
            torch.logsumexp(pos_sim / temp, dim=1)
            - torch.logsumexp(neg_sim / temp, dim=1)
        ).mean()

        self._dequeue_and_enqueue(k_nn)

        total_loss = (
            self.config.alpha_ce * loss_ce
            + self.config.beta_con * loss_con
            + self.config.gamma_hie * loss_hie
        )
        return total_loss, loss_ce, loss_con, loss_hie

    @torch.inference_mode()
    def score_all_types(self, x: torch.Tensor) -> torch.Tensor:
        """Compute native full-vocabulary cosine scores s_{i,c} over all 2,209 prototypes."""
        z = F.normalize(self.encoder_q.encode_classification(x), dim=-1)
        return self.config.cosine_scale * (z @ self.prototypes.T)
