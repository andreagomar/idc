# `idc`: Minimal Metric Suite Selection for XAI Evaluation

> Research framework for evaluating and selecting minimal, non-redundant metric suites for XAI attribution methods.
> Part of the PhD in Artificial Intelligence at UPM.

### Provisional Thesis Title

**Bridging the Gap: Enhancing Trust and Transparency via Explainable AI in Complex Sequential Decision-Making and Generative Models**

---

## Project Goal

**IDC** (Independence, Dissociability, Coverage) is an axiom-based framework that answers: *which combination of XAI evaluation metrics is necessary, non-redundant, and sufficient?*

Given a set of attribution methods evaluated over a repertoire of metrics, IDC constructs a **minimal metric suite** that satisfies three formal requirements:

- **Independence**: each metric carries distinctive signal not replicated by any other metric in the suite.
- **Dissociability**: selected metric pairs disagree enough on method rankings to be considered non-redundant.
- **Coverage**: the suite collectively covers all target XAI property families; adding a metric that covers no new property is disallowed.

The framework is validated on two datasets (D1: California Housing regression, D2: Adult Census Income binary classification) across three model architectures (MLP x2 with different seeds, XGBoost x1), using seven attribution methods and eleven evaluation metrics. An external validation layer uses the [Quantus](https://github.com/understandable-machine-intelligence-lab/Quantus) library to cross-check findings.

---

## Repository Structure

```
idc/
├── src/idc/              # Core library
│   ├── config.py         # Seeds, thresholds, metric families, property mappings
│   ├── data.py           # Dataset loaders (D1, D2)
│   ├── models.py         # MLP architectures + loading utilities
│   ├── xplainers.py      # Attribution method wrappers
│   ├── axioms.py         # Informativeness, independence, dissociability, coverage
│   ├── suite.py          # Greedy minimal metric suite selection
│   └── metrics/
│       ├── fidelity.py   # AOPC, Infidelity, Completeness
│       ├── robustness.py # Sensitivity-N, Local Lipschitz, Stability Rank
│       ├── sparsity.py   # Gini index, Sufficiency
│       ├── causality.py  # Counterfactual Attribution Agreement (CAA)
│       ├── fairness.py   # Group fairness metrics (EQL, EQT)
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

| Notebook | Phase | Description |
| :--- | :--- | :--- |
| `01_setup.ipynb` | Setup | Train 3 models per dataset (MLP x2, XGBoost x1); verify functional equivalence (hard margin \|Δ\| < 0.04); serialize weights and splits. |
| `02_explanations.ipynb` | Attribution | Generate attributions for IG, SmoothGrad, DeepLIFT, KernelSHAP, LIME, TreeSHAP, and random baseline (RND) over N=150 sampled instances. |
| `03_metrics.ipynb` | Metrics | Compute AOPC, Infidelity, Completeness, Sensitivity-N, Lipschitz, Stability, Gini, Sufficiency, CAA, EQL, EQT; pairwise Rank-Disagreement and Mutual Information. |
| `04_axioms.ipynb` | Axioms | Evaluate informativeness per metric, independence per method, dissociability per pair, coverage per method; greedily select minimal method suite per context. |
| `05_meta_evaluation.ipynb` | Meta-evaluation | Apply IDC framework to metrics-as-subjects: identify redundant metrics, prove naive fidelity-only suite fails coverage, derive the minimal metric suite. |
| `06_sensitivity.ipynb` | Sensitivity | Parameter sweeps (λ_D, λ_I, τ_health), 2D grid search, bootstrap stability (B=500). |
| `99_quantus_validation_layer.ipynb` | Validation | Cross-validate findings against the Quantus library; document degeneracy failures on tabular regression; confirm redundancy cluster structure across toolkits. |

---

## XAI Properties Measured

| Code | Property | Metrics |
| :--- | :--- | :--- |
| FF | Functional Fidelity | AOPC, Infidelity, Completeness |
| CL | Completeness | Completeness |
| RB | Robustness | Sensitivity-N, Local Lipschitz, Stability Rank |
| PM | Parsimony | Gini index, Sufficiency |
| CA | Causality / Counterfactuals | Counterfactual Attribution Agreement (CAA) |
| FA | Fairness | Group equality (EQL), Group equity (EQT) |

Open gaps (no implemented metric): Coherence (CC), Comprehensibility (CR), Transparency (TR), Contrastivity (CT).

---

## Key Findings

### 1. Metric redundancy is structural

Only 1 of 11 metrics (LIPS) has an independence score above 0.5. Most redundant pairs:

| Pair | \|ρ\| Spearman | Notes |
| :--- | :--- | :--- |
| CAA – GINI | 0.949 | Parsimony and causal alignment co-occur empirically |
| AOPC – EQT | 0.913 | Faithfulness and fairness rank methods identically |
| COMP – INFD | 0.906 | Two faithfulness metrics, different formulas |
| EQL – EQT | 0.890 | Two fairness metrics |

This redundancy is confirmed externally: Quantus's `Complexity` metric correlates at ρ = -1.0 with GINI, and `FaithfulnessCorrelation` at ρ = 0.9 with SENS — both from a separate library on the same data.

### 2. More metrics ≠ more coverage

The naive suite `{AOPC, INFD, COMP}` — three fidelity metrics — covers only **FF** and **CL** (0.33 coverage score). It leaves CA, FA, PM, and RB entirely unmeasured. This failure is structural: no threshold or weighting change can make a fidelity-only suite cover non-fidelity properties.

### 3. Minimal valid metric suite: `{CAA, COMP, EQL, GINI, LIPS}`

Five metrics achieving full coverage of all six measurable properties:

| Metric | Property |
| :--- | :--- |
| COMP | FF + CL |
| LIPS | RB |
| GINI | PM |
| EQL | FA |
| CAA | CA |

**Stability:** The core trio `{CAA, COMP, GINI}` appears in 100% of 500 bootstrap replicas. The full suite appears in 45% of replicas; all 500 achieve full coverage (Cov = 1.0). The suite is invariant to λ_D across the entire tested range and to λ_I ≥ 0.25.

### 4. Standard toolkits fail on tabular regression

Four of seven Quantus metrics are degenerate on tabular regression data:

| Metric | Failure |
| :--- | :--- |
| PixelFlipping | Constant = 1.0; MLP is sensitive to all features |
| MonotonicityCorrelation | 100% NaN; softmax collapses scalar output to 1.0 |
| EffectiveComplexity | Saturates at d=8; all features exceed threshold |
| Infidelity | IMAGE-only API; hardcoded 2D spatial logic |

### 5. Method suite: context-dependent selection is necessary

Full axiom coverage is achieved in **4 of 6 contexts**. No single fixed method suite works universally:

| Context | Minimal suite | Families covered | Full coverage |
| :--- | :--- | :--- | :--- |
| D1 · f1 (MLP) | DL + LIME | Fidelity, Robustness, Sparsity | Yes |
| D1 · f2 (MLP) | KS | Fidelity, Sparsity | No |
| D1 · f3 (XGBoost) | TS | Fidelity, Robustness | Yes |
| D2 · f1 (MLP) | LIME | Robustness, Sparsity | Yes |
| D2 · f2 (MLP) | KS + LIME | Robustness, Sparsity | Yes |
| D2 · f3 (XGBoost) | TS | Fidelity, Robustness | No |

**Method ranking** (averaged over all applicable contexts):

| Method | Ind\_rate | Dis\_rate | Suite\_rate |
| :--- | :--- | :--- | :--- |
| KS (KernelSHAP) | 1.000 | 0.833 | 0.333 |
| LIME | 0.333 | 1.000 | 0.500 |
| DL (DeepLIFT) | 0.750 | 0.500 | 0.167 |
| TS (TreeSHAP) | 0.000 | 1.000 | 0.333 |
| RND (random) | 0.333 | 1.000 | 0.000 |
| IG | 0.250 | 0.250 | 0.000 |
| SG (SmoothGrad) | 0.000 | 0.500 | 0.000 |

LIME is the most versatile method (highest Suite\_rate, Dis\_rate = 1.0). KS is the most independent. TS is the recommended method for tree-based models. IG and SG are fully redundant with DL and add no value once DL is selected.

---

## CAA: Counterfactual Attribution Agreement

A novel metric introduced in this framework. For each instance xᵢ, it finds the nearest real test-set instance with a **different predicted class** (data-anchored counterfactual x\_cf), then computes Spearman(|φᵢ|, |x\_cf - xᵢ|). High CAA means the attribution correctly identifies the features that distinguish the instance from its nearest opposite-class neighbor. This avoids generating synthetic counterfactuals and is guaranteed to be in-distribution.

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
from idc.models import load_mlp
from idc.xplainers import attribute_ig
from idc.metrics.fidelity import aopc
from idc.metrics.causality import counterfactual_attribution_agreement
from idc.axioms import metric_is_informative, compute_coverage
from idc.suite import greedy_minimal_suite

# Load data and model
X_train, X_test, y_train, y_test, *_ = load_d2()
model = load_mlp(...)

# Compute attributions
phi = attribute_ig(model, X_test[:150])

# Evaluate a metric
aopc_scores = aopc(phi, X_test[:150], predict_fn, baseline=X_train.mean(0))

# Check informativeness and build the minimal metric suite
suite, covered, gaps = greedy_minimal_suite(
    df_independence, df_pairs, properties_target, healthy_pool
)
```

---

## Code Attribution

Some code fragments were drafted with the assistance of programming tools (Claude Code) and subsequently reviewed and validated manually.

*Algunos fragmentos de código fueron esbozados con ayuda de herramientas de autocompletado y asistentes de programación (Claude Code), y posteriormente corregidos y validados manualmente.*
