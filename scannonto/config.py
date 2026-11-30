"""Configuration dataclass for scAnnonto."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class ScAnnontoConfig:
    """Default hyperparameters and paths for scAnnonto training and inference.

    Attributes:
        encoder_dims: Hidden dimensions of the shared cellular expression encoder.
        classifier_dims: Hidden dimensions of the classification projection head.
        struct_dim: Dimensionality of the structural (PO2Vec) prototype block.
        text_dim: Dimensionality of the semantic (PubMedBERT) prototype block.
        dropout: Dropout probability applied in the encoder and classification head.
        use_contrastive_mlp: Whether to apply a 2-layer MLP contrastive projection head.
        queue_size: Capacity K of the MoCo FIFO negative key queue.
        momentum: Momentum coefficient m for key-encoder exponential moving average.
        temperature: Contrastive temperature T.
        neighbor_weight: Relative weight lambda assigned to k-NN positive keys vs self key.
        n_neighbors: Number of same-type expression neighbors sampled per cell for L_con.
        cosine_scale: Scale factor applied to unit-normalized cosine logits (default 30.0).
        alpha_ce: Weight for cell-type classification cross-entropy loss (L_CE).
        beta_con: Weight for neighbour-guided momentum contrastive loss (L_con).
        gamma_hie: Weight for full-ontology signed hierarchy constraint loss (L_hie).
        epochs: Number of training epochs.
        batch_size: Mini-batch size for training.
        lr: Learning rate for Adam optimizer.
        weight_decay: L2 weight decay for Adam optimizer.
        n_top_genes: Number of highly variable genes selected during preprocessing (None skips HVG filtering).
        preprocess: Whether to apply normalize_total(1e4) + log1p + HVG selection automatically.
        seed: Random seed for reproducibility.
        device: Computation device ('cuda:0', 'cuda', or 'cpu'; 'auto' selects CUDA if available).
        obo_path: Path to Cell Ontology OBO file (defaults to bundled data/cl.obo).
        prototype_path: Path to prebuilt dual-block prototype .npz (defaults to bundled data/cl2209_dual_prototypes.npz).
    """

    # Architecture
    encoder_dims: Tuple[int, ...] = (1024, 512, 128)
    classifier_dims: Tuple[int, ...] = (256,)
    struct_dim: int = 256
    text_dim: int = 768
    dropout: float = 0.1
    use_contrastive_mlp: bool = True

    # Neighbour-guided momentum contrast (MoCo)
    queue_size: int = 4096
    momentum: float = 0.999
    temperature: float = 0.1
    neighbor_weight: float = 0.5
    n_neighbors: int = 3

    # Loss weights & cosine logit scale
    cosine_scale: float = 30.0
    alpha_ce: float = 1.0
    beta_con: float = 0.1
    gamma_hie: float = 1e-4

    # Optimization & preprocessing
    epochs: int = 30
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    n_top_genes: Optional[int] = 2000
    preprocess: bool = True
    seed: int = 0
    device: str = "auto"

    # Bundled ontology & prototype assets
    obo_path: Path = field(default_factory=lambda: DEFAULT_DATA_DIR / "cl.obo")
    prototype_path: Path = field(
        default_factory=lambda: DEFAULT_DATA_DIR / "cl2209_dual_prototypes.npz"
    )

    @property
    def proto_dim(self) -> int:
        return self.struct_dim + self.text_dim
