"""scAnnonto: ontology-grounded open-set single-cell annotation."""

from .config import scAnnontoConfig
from .scAnnonto import scAnnonto, run_scannonto

__all__ = [
    "scAnnontoConfig",
    "scAnnonto",
    "run_scannonto",
]
__version__ = "1.0.0"
