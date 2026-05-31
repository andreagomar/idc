# `idc`: Minimal Metric Suite Selection for XAI Evaluation

> Research framework for evaluating and selecting minimal, non-redundant metric suites for XAI attribution methods.
> Part of the PhD in Artificial Intelligence at UPM.

### Provisional Thesis Title

**Bridging the Gap: Enhancing Trust and Transparency via Explainable AI in Complex Sequential Decision-Making and Generative Models**

---

## Project Goal

**IDC** (Informativeness, Dissociability, Coverage) is an axiom-based framework that answers: *which combination of XAI metrics is essential and non-redundant?*

Given a set of attribution methods (IG, SmoothGrad, DeepLIFT, LIME, KernelSHAP, TreeSHAP) evaluated over multiple metrics, IDC constructs a **minimal metric suite** that:

- **Informs**: each metric carries meaningful signal beyond a random baseline.
- **Dissociates**: selected metric pairs disagree enough to be non-redundant.
- **Covers**: the suite collectively covers the target XAI property families.

Evaluated on two datasets (D1: California Housing, D2: Adult Census Income) across three model seeds.

---

## Repository Structure

```
idc/
├── src/idc/              # Core library
│   ├── config.py         # Seeds, thresholds, metric families, property mappings
│   ├── data.py           # Dataset loaders (D1, D2)
│   ├── models.py         # MLP architectures + loading utilities
│   ├── xplainers.py      # Attribution method wrappers
│   ├── axioms.py         # Informativeness, independence, dissociability
│   ├── suite.py          # Greedy minimal suite selection
│   └── metrics/
│       ├── fidelity.py   # AOPC, Infidelity, Completeness
│       ├── robustness.py # Sensitivity-N, Local Lipschitz, Stability Rank
│       ├── sparsity.py   # Gini index, Sufficiency
│       └── pairwise.py   # Rank disagreement, Mutual information
├── tests/                # pytest unit tests
├── xperiment/            # Jupyter notebooks (full pipeline)
│   ├── 01_setup.ipynb
│   ├── 02_explanations.ipynb
│   ├── 03_metrics.ipynb
│   ├── 04_axioms.ipynb
│   ├── 05_meta_evaluation.ipynb
│   ├── 06_sensitivity.ipynb
│   └── 99_quantus_validation_layer.ipynb
├── artifacts/            # Serialized models, splits, metric scores, figures
├── pyproject.toml
└── uv.lock
```

---

## Experiment Pipeline

Each notebook corresponds to a phase of the evaluation pipeline:

| Notebook | Phase | Description |
| :--- | :--- | :--- |
| `01_setup.ipynb` | Setup | Train 3 models per dataset (MLP ×2, XGBoost ×1); verify functional equivalence; serialize weights and splits. |
| `02_explanations.ipynb` | Attribution | Generate attributions for IG, SmoothGrad, DeepLIFT, KernelSHAP, LIME, and RND baseline. |
| `03_metrics.ipynb` | Metrics | Compute AOPC, Infidelity, Completeness, Sensitivity-N, Lipschitz, Gini, and Sufficiency. |
| `04_axioms.ipynb` | Axioms | Evaluate informativeness per metric, independence per method, dissociability per pair, coverage per method. |
| `05_meta_evaluation.ipynb` | Meta-evaluation | Metric correlations, suite health checks, 3-case method ranking. |
| `06_sensitivity.ipynb` | Sensitivity | Parameter sweeps (λ_D, λ_I, τ), bootstrap stability, grid search. |
| `99_quantus_validation_layer.ipynb` | Validation | Cross-validate results against the [Quantus](https://github.com/understandable-machine-intelligence-lab/Quantus) library. |

---

## XAI Properties Measured

| ID | Property | Metrics |
| :--- | :--- | :--- |
| FF | Functional Fidelity | AOPC, Infidelity |
| CA | Class Alignment | AOPC |
| PM | Post-hoc Minimality | Gini, Sufficiency |
| CL | Completeness | Completeness |
| RB | Robustness | Sensitivity-N, Lipschitz, Stability Rank |

---

## Setup

**Requirements:** Python 3.11, [uv](https://github.com/astral-sh/uv)

```bash
git clone https://github.com/andreagomar/idc.git
cd idc

# Install dependencies
uv sync

# Activate the environment
source .venv/bin/activate       # Linux/macOS
.venv\Scripts\activate          # Windows
```

### Run tests

```bash
pytest tests/ --cov=idc
```

### Run pre-commit hooks

```bash
pre-commit install
pre-commit run --all-files
```

---

## Usage

```python
from idc.data import load_d1, load_d2
from idc.models import load_model
from idc.xplainers import get_xplainer
from idc.metrics.fidelity import aopc
from idc.axioms import metric_is_informative
from idc.suite import greedy_minimal_suite

# Load data and model
X_train, X_test, y_train, y_test = load_d2()
model = load_model("f1_d2")

# Compute attributions
ig = get_xplainer("ig", model)
phi = ig(X_test)

# Check informativeness and build suite
informative = metric_is_informative(scores, baseline_scores)
suite = greedy_minimal_suite(metric_scores, families, thresholds)
```

---

## Code Attribution

Some code fragments were drafted with the assistance of programming tools (Claude Code) and subsequently reviewed and validated manually.

*Algunos fragmentos de código fueron esbozados con ayuda de herramientas de autocompletado y asistentes de programación (Claude Code), y posteriormente corregidos y validados manualmente.*
