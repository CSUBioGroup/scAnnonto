# scAnnonto

## Overview

scAnnonto is an ontology-grounded framework for single-cell identity annotation beyond reference labels. To address reference incompleteness, scAnnonto defines all 2,209 Cell Ontology identities through fixed structural–semantic dual-block prototypes that combine relational attributes (256-dimensional PO2Vec ontology graph embeddings) with intrinsic attributes (768-dimensional PubMedBERT embeddings of term names and definitions). On the cellular side, scAnnonto shapes transcriptomic representations through multi-relation-guided learning that coordinates seen-class classification supervision ($\mathcal{L}_{\mathrm{CE}}$), neighbour-guided momentum contrast ($\mathcal{L}_{\mathrm{con}}$), and a full-ontology signed hierarchy constraint ($\mathcal{L}_{\mathrm{hie}}$) acting directly on the structural coordinate block across all 2,209 ontology terms. At inference, query cells are matched natively against the full 2,209-term prototype vocabulary via cosine similarity without post-hoc routing.

## Installation

We recommend using a Conda environment to manage dependencies.

```bash
git clone https://github.com/CSUBioGroup/scAnnonto.git
cd scAnnonto
pip install -r requirements.txt
```

For editable installation:

```bash
pip install -e .
```

## Requirements

Core package versions used in the project environment are listed below.

```text
python==3.9.16
torch==2.0.1
anndata==0.10.4
scanpy==1.9.3
numpy==1.26.3
pandas==2.1.4
scipy==1.11.4
scikit-learn==1.3.2
```

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

## Package Structure

```text
scAnnonto/
|-- scannonto/
|   |-- __init__.py       Public package interface
|   |-- config.py         Default model and training hyperparameters
|   |-- ontology.py       Cell Ontology parsing, 2,209 dual-block prototypes, and signed hierarchy weights
|   |-- model.py          Dual-head cell encoder, MoCo momentum queue, and multi-relation losses
|   |-- utils.py          Expression preprocessing, k-NN neighbor construction, and mini-batch sampling
|   |-- scAnnonto.py      End-to-end training and full-vocabulary inference workflow
|-- data/
|   |-- cl.obo                        Cell Ontology release (2019-08-12)
|   |-- cl2209_dual_prototypes.npz    Prebuilt 2,209 x 1,024 fixed structural-semantic prototypes
|-- examples/
|   |-- quickstart.py     Minimal end-to-end verification script
|-- run_scannonto.py      Command-line training and annotation script
|-- pyproject.toml
|-- requirements.txt
```

## Quick Start

### Python API

Built-in Cell Ontology (`data/cl.obo`) and 2,209-term dual-block prototypes (`data/cl2209_dual_prototypes.npz`) are loaded automatically by default.

```python
import anndata as ad
from scannonto import ScAnnontoConfig, run_scannonto

adata_ref = ad.read_h5ad("reference.h5ad")
adata_query = ad.read_h5ad("query.h5ad")

config = ScAnnontoConfig(epochs=30, device="cuda:0")
result = run_scannonto(
    adata_ref=adata_ref,
    adata_query=adata_query,
    label_key="cell_ontology_id",
    config=config,
    top_k=5,
)

# result["scores"]:     (n_query, 2209) native cosine scores across all Cell Ontology terms
# result["top1_ids"]:   Top-1 predicted Cell Ontology ID per query cell
# result["top5_ids"]:   Top-5 predicted Cell Ontology IDs per query cell
# result["top5_names"]: Top-5 predicted Cell Ontology names per query cell
```

### Command-Line Interface

```bash
python run_scannonto.py \
    --ref reference.h5ad \
    --query query.h5ad \
    --label-key cell_ontology_id \
    --out-dir results \
    --device cuda:0
```

To verify the installation with a self-contained synthetic example:

```bash
python examples/quickstart.py
```

## Compared Tools

The following methods were used for performance benchmarking:

* [OnClass](https://github.com/wangshenguiuc/OnClass)
* [CeLLTra](https://github.com/Zhaoli1999/CeLLTra)
* [CellTypist](https://github.com/Teichlab/celltypist)
* [TOSICA](https://github.com/JackieHanLab/TOSICA)
* [SCLSC](https://github.com/yaozhang/SCLSC)
* [scSwinFormer](https://github.com/CSUBioGroup/scSwinFormer)

## Download Data

The prebuilt 2,209-term Cell Ontology dual-block prototypes (`data/cl2209_dual_prototypes.npz`) and `data/cl.obo` are included directly in this repository.

The benchmark datasets used in this study will be available on Zenodo:
* Zenodo record: *TBD*

## License

This project is covered under the **MIT License**.

## Contact

If you have any questions, please feel free to contact us at:

**Email:** [fkliu1023@csu.edu.cn](mailto:fkliu1023@csu.edu.cn)

## Cite

```bibtex
@article{scAnnonto2026,
  title   = {scAnnonto integrates ontology structure and text for reference-incomplete cell annotation},
  author  = {},
  journal = {},
  year    = {2026}
}
```
