"""scAnnonto: ontology-grounded open-set single-cell annotation."""

from .config import ScAnnontoConfig
from .scAnnonto import ScAnnonto, run_scannonto

__all__ = [
    "ScAnnontoConfig",
    "ScAnnonto",
    "run_scannonto",
]
__version__ = "1.0.0"
