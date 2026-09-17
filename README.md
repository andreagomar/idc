# `idc`: Minimal Metric Suite Selection for XAI Evaluation

> Research framework for evaluating and selecting minimal, non-redundant metric suites for XAI attribution methods.
> Part of the PhD in Artificial Intelligence at UPM.

---

## Project Goal

**IDC** (Independence, Dissociability, Coverage) is an axiom-based framework that answers: *which combination of XAI evaluation metrics is necessary, non-redundant and sufficient?*

Given a set of attribution methods evaluated over a repertoire of metrics, IDC constructs a **minimal metric suite** that satisfies three formal requirements:

- **Independence**: each metric carries distinctive signal not replicated by any other metric in the suite.
- **Dissociability**: selected metric pairs disagree enough on method rankings to be considered non-redundant.
- **Coverage**: the suite collectively covers all target XAI property families, adding a metric that covers no new property is disallowed.

The framework is validated on two datasets (D1: California Housing regression, D2: Adult Census Income binary classification) across three model architectures (MLP x2 with different seeds, XGBoost x1), using seven attribution methods and nine mapped evaluation metrics. An external validation layer uses the [Quantus](https://github.com/understandable-machine-intelligence-lab/Quantus) library to cross-check findings.

---

## Repository Structure

```
idc/
├── src/idc/              # Core library
│   ├── config.py         # Seeds, thresholds, metric families, property mappings
│   ├── data.py           # Dataset loaders (D1, D2)
│   ├── models.py         # MLP architectures + loading utilities
│   ├── xplainers.py      # Attribution method wrappers
│   ├── axioms/           # IDC requirements (package)
│   │   ├── informativeness.py # Health check / degeneracy flags
│   │   ├── independence.py    # Distance-correlation independence (biased + bias-corrected)
│   │   ├── dissociability.py  # Set-wise redundancy: dCor, predictive R², bilateral check
│   │   ├── coverage.py        # Axiom coverage scoring
│   │   └── greedy.py          # Greedy minimal metric suite selection
│   └── metrics/
│       ├── fidelity.py   # AOPC, Infidelity, Completeness
│       ├── robustness.py # Sensitivity-N, Local Lipschitz, Stability Rank
│       ├── sparsity.py   # Gini index
│       ├── causality.py  # Causal Alignment (CA), CAA/DFS kept as reference
│       ├── coherence.py  # Coherence via Sanity Check (CC)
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
│   ├── 07_revision.ipynb
│   └── 99_quantus_validation_layer.ipynb
├── xample/               # Standalone worked example (mock data + runnable script)
├── artifacts/            # Serialized models, splits, metric scores, figures
├── pyproject.toml
└── uv.lock
```

---

## Experiment Pipeline

| Notebook | Phase | Description |
| :--- | :--- | :--- |
| `01_setup.ipynb` | Setup | Train 3 models per dataset (MLP x2, XGBoost x1); verify functional equivalence (soft target \|Δ\| < 0.02, hard cap 0.04 — two D1 pairs land between the two); serialize weights and splits. |
| `02_explanations.ipynb` | Attribution | Generate attributions for IG, SmoothGrad, DeepLIFT, KernelSHAP, LIME, TreeSHAP, and random baseline (RND) over N=150 sampled instances. |
| `03_metrics.ipynb` | Metrics | Compute AOPC, Infidelity, Completeness, Sensitivity-N, Lipschitz, Stability, Gini, Causal Alignment (CA), Coherence (CC); pairwise Rank-Disagreement and Mutual Information. Fairness (EQL, EQT) is computed on D2 as a model-level audit but is **not** a mapped property (declared coverage gap). |
| `04_axioms.ipynb` | Axioms | Evaluate informativeness per metric, independence per method, dissociability per pair, coverage per method; greedily select minimal method suite per context. |
| `05_meta_evaluation.ipynb` | Meta-evaluation | Apply IDC framework to metrics-as-subjects: identify redundant metrics, prove naive fidelity-only suite fails coverage, derive the minimal metric suite. |
| `06_sensitivity.ipynb` | Sensitivity | Parameter sweeps (λ_D, λ_I, τ_health), 2D grid search, bootstrap stability (B=500). |
| `07_revision.ipynb` | Estimator audit | Probe the estimator choices behind Ind/Dis: noise floor of the biased dCor at the study's sample sizes, biased vs bias-corrected independence, set-wise dCor vs predictive reconstructibility, and the suite under a balanced score matrix. Writes to `artifacts/revision/`; does not overwrite NB01–NB06. |
| `99_quantus_validation_layer.ipynb` | Validation | Cross-validate findings against the Quantus library; document degeneracy failures on tabular regression; confirm redundancy cluster structure across toolkits. |

---

## XAI Properties Measured

The framework maps every metric to a **referent** — the truth-maker it is measured against. Three referents are genuinely measurable from attributions in this tabular post-hoc setting:

| Referent | Meaning | Metrics |
| :--- | :--- | :--- |
| FAITH | Faithfulness (referent: the model `f`) | AOPC, Infidelity, Completeness, Causal Alignment (CA), Coherence (CC) |
| PARS | Parsimony (referent: the explanation form) | Gini index |
| ROB | Robustness (referent: input perturbation) | Sensitivity-N, Local Lipschitz, Stability Rank |

FAITH absorbs functional fidelity, completeness, model-causality (CA) and coherence-to-`f` (CC): these all share the `f`-referent and are therefore not mutually dissociable here — they form the empirical faithfulness cluster.

**How CA, CC and STAB leave the selection.** All three are mapped metrics, but none of them is in the Level-2 score matrix that NB05 builds (`EXCLUDE_L2` in NB05/NB06), so they carry no Independence or Dissociability score and enter the greedy at 0.0 on both soft terms. They are therefore demoted by **Coverage**, not by measured redundancy: CA and CC map to FAITH, which the suite already covers. Of the three, only CC is genuinely sparse (NaN for TreeSHAP/XGBoost and RND); CA and STAB are computed in every context.

Declared open gaps (no measurable explanation-dependent metric in this pipeline): Fairness (FA), Comprehensibility (CR), Transparency (TR), Contrastivity (CT), world-Causality (CAUSAL).

Partial coverage caveats: **CC** is computed for gradient methods (IG/SG/DL) plus model-agnostic randomization wrappers for LIME/KS on the MLPs — NaN for TreeSHAP/XGBoost (no weights to randomize) and for the RND baseline; **Fairness** (EQL/EQT) is a model-level audit computable only on D2 (the dataset with protected attributes) and is treated as an open gap rather than a mapped property.

---

## Key Findings

### 1. Metric redundancy is structural

Only 1 of 9 metrics (LIPS) has a Spearman independence score above 0.5 — and under the stricter distance-correlation requisite the greedy actually uses, **none** pass. Most redundant pairs (pooled over the D×f contexts):

| Pair | \|ρ\| Spearman | Notes |
| :--- | :--- | :--- |
| COMP – INFD | 0.906 | Two faithfulness metrics, different formulas |
| CC – GINI | 0.900 | Coherence and parsimony co-occur empirically |
| COMP – STAB | 0.817 | Faithfulness and stability rank methods alike |
| CA – SENS | 0.651 | Model-causality tracks sensitivity |

This redundancy is echoed externally: Quantus's `Complexity` correlates at ρ = −1.0 with GINI and `FaithfulnessCorrelation` at ρ = +1.0 with SENS — a separate library on the same data. Note that the Quantus cross-check ranks only **five** explanation methods, so |ρ| = 1.0 is the attainable ceiling there; treat it as consistent with the internal result rather than as independent confirmation.

### 2. More metrics ≠ more coverage

The naive suite `{AOPC, INFD, COMP}` — three fidelity metrics — covers only **FAITH** (0.333 coverage score, 1/3). It leaves PARS and ROB entirely unmeasured. This failure is structural: because all three metrics map to the same referent, no threshold or weighting change can make a fidelity-only suite cover the other referents.

### 3. Minimal valid metric suite: `{COMP, GINI, LIPS}`

Three metrics achieving full coverage of the three measurable referents (Ind_mean = 0.210, Dis_rate = 0.0, Cov = 1.0). The greedy trace is `GINI → COMP → LIPS`:

| Metric | Referent |
| :--- | :--- |
| GINI | PARS |
| COMP | FAITH |
| LIPS | ROB |

Under distance correlation the tabular metric landscape is strongly collapsed (only 2 of 15 metric pairs are dissociable), so the suite's advantage over the alternatives shows up in Independence and Coverage rather than in pairwise dissociability — itself evidence of the pervasive redundancy the framework is designed to expose. CA and CC are healthy but never selected: they map to FAITH (already covered by the cheaper COMP) and are excluded from the distance-correlation Level-2 matrix, so the framework demotes them structurally.

**Stability:** GINI appears in 100% of 500 bootstrap replicas, LIPS in 77%, COMP in 70%; the exact base suite `{COMP, GINI, LIPS}` recurs in ~70% of replicas, with the remainder being within-referent substitutions (e.g. COMP↔AOPC↔INFD on FAITH, LIPS↔SENS on ROB). It is invariant across the full λ_D × λ_I grid for λ_I ≥ 0.5 and shifts only to `{COMP, GINI, SENS}` under the strictest health thresholds (τ_health ≥ 0.67), where LIPS drops out as degenerate — still at Cov = 1.0.

### 4. Standard toolkits fail on tabular regression

Four Quantus metrics are degenerate on tabular regression data and are documented but excluded from the cross-check:

| Metric | Failure | Evidence |
| :--- | :--- | :--- |
| PixelFlipping | Near-constant across methods; the MLP responds to every feature | mean 0.615, CV 0.042 |
| MonotonicityCorrelation | All NaN; softmax collapses a scalar output to 1.0 | no finite values |
| EffectiveComplexity | Saturates at d = 8; every feature exceeds the threshold | mean 7.996, std 0.005 |
| Infidelity | IMAGE-only API; hardcoded 2D spatial logic | never returns a score |

The five that survive (`AOPC_proxy`, `FaithfulnessCorrelation`, `MaxSensitivity`, `LocalLipschitzEstimate`, `Complexity`) are the ones used in the correlation matrix above. `AOPC_proxy` is NB03's own AOPC, loaded as the faithfulness axis because PixelFlipping is degenerate.

### 5. Method suite: context-dependent selection is necessary

Full coverage — meaning the suite covers every family that *any* method can cover in that context — is achieved in **5 of 6 contexts** (only D1 · f2 falls short). This is a weaker claim than it looks on D2: fidelity is not coverable there by any method, so "full" means two families out of three. No single fixed method works across all contexts:

| Context | Minimal suite | Families covered | Full coverage |
| :--- | :--- | :--- | :--- |
| D1 · f1 (MLP) | DL | Fidelity, Robustness, Sparsity | Yes |
| D1 · f2 (MLP) | DL | Fidelity, Sparsity | No |
| D1 · f3 (XGBoost) | TS | Fidelity, Robustness, Sparsity | Yes |
| D2 · f1 (MLP) | LIME | Robustness, Sparsity | Yes |
| D2 · f2 (MLP) | LIME | Robustness, Sparsity | Yes |
| D2 · f3 (XGBoost) | TS | Fidelity, Robustness, Sparsity | Yes |

**Method ranking** (averaged over all applicable contexts):

| Method | Ind\_rate | Dis\_rate | Suite\_rate | Dis\_ratio\_mean |
| :--- | :--- | :--- | :--- | :--- |
| LIME | 0.667 | 0.833 | 0.333 | 0.511 |
| KS (KernelSHAP) | 0.667 | 0.833 | 0.000 | 0.344 |
| DL (DeepLIFT) | 0.500 | 0.500 | 0.333 | 0.300 |
| TS (TreeSHAP) | 0.000 | 1.000 | 0.333 | 0.333 |
| SG (SmoothGrad) | 0.000 | 0.500 | 0.000 | 0.300 |
| IG | 0.000 | 0.250 | 0.000 | 0.250 |
| RND (random) | 0.000 | 0.000 | 0.000 | 1.000 |

DL, LIME, and TS each enter the minimal suite in 2 of 6 contexts (Suite\_rate = 0.333); KS, despite tying LIME for the highest independence (Ind\_rate = 0.667), never does. TS is the most dissociable (Dis\_rate = 1.0) and the reliable choice for tree-based models; LIME carries the D2 contexts. IG and SG are fully redundant with DL and add no value once DL is selected.

**Reading the RND row.** Its raw `Dis_ratio_mean` is 1.0 — the random baseline disagrees with every method, because it carries no signal. `Dis_rate` gates that ratio on covering at least one family (`dis_require_cov`), and `Ind` counts triggers only on metrics that are informative in that context, so RND scores 0.000 on both: dissociability-from-everything and percentile wins on degenerate metrics are noise, not evidence. Both guards were specified in `config.py` and in NB04's threshold table but were not applied before; enforcing them changes only the Ind/Dis columns (`10` of 32 cells, mostly RND). The per-context suites, `minimal_suite.csv` and every NB05/NB06 input are unchanged.

---

## CA and CC: Two Metrics Introduced in This Work

Two preliminary metrics are introduced to operationalize the epistemic-logical axioms. They are offered as examples of how to define and wire in new metrics — practitioners may replace them with more sophisticated causal or coherence measures and update the mapping accordingly.

- **CA — Causal Alignment** (`causal_alignment`, active). Intervention-based and regression-compatible: for each feature it computes the model-output change when that feature is replaced by its baseline, then takes Spearman(|φ|, |intervention effects|). High CA means the attribution ranks features by how much the model actually depends on them.
- **CC — Coherence** (`sanity_check`). Compares attributions from the original model against a fully randomized counterpart via Spearman(|φ_real|, |φ_rand|). Low correlation indicates the explanation genuinely depends on the trained model rather than being coincidental structure.

> Reference-only (not wired into the matched experiment): `counterfactual_attribution_agreement` (CAA) and `decision_flip` (DFS) are classification-only and retained in `causality.py` to document the design space. The deprecated CAA was replaced by CA, which scores both regression (D1) and classification (D2).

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
from idc.metrics.causality import causal_alignment
from idc.axioms import build_metric_score_matrix, compute_metric_independence_l2, greedy_minimal_suite
from idc.axioms.dissociability import score_cols_from_matrix
from idc.config import METRIC_TO_PROPS, PROPERTIES_MEASURED

# Load data and model
X_train, X_test, y_train, y_test, *_ = load_d2()
model = load_mlp(...)

# Compute attributions
phi = attribute_ig(model, X_test[:150])

# Evaluate a metric
aopc_scores = aopc(phi, X_test[:150], predict_fn, baseline=X_train.mean(0))

# From a metrics_results table, build the standardized score matrix, then the
# per-metric independence and set-wise dissociability inputs the greedy needs.
# Rows with missing values are dropped (with a warning), so metric_names holds
# the metrics actually present and column i of the matrix is metric_names[i].
score_matrix, metric_names = build_metric_score_matrix(metrics_df, metric_cols)
score_cols = score_cols_from_matrix(score_matrix, metric_names)

# compute_metric_independence_l2 emits `ind_score`; the greedy reads `Ind_score`.
df_ind = (
    compute_metric_independence_l2(score_matrix, metric_names)[["metric", "ind_score"]]
    .rename(columns={"ind_score": "Ind_score"})
)

# Build the minimal metric suite (2nd arg is score_cols, not a pairs frame)
suite, covered, gaps, trace = greedy_minimal_suite(
    df_ind, score_cols, PROPERTIES_MEASURED, healthy_pool,
    lambda_D=1.0, lambda_I=0.5, metric_to_props=METRIC_TO_PROPS,
)

# Dissociability is bilateral: suite members must be irreducible (rho low),
# discarded metrics must be reconstructible from the suite (rho high).
from idc.axioms import bilateral_dissociability
print(bilateral_dissociability(score_matrix, metric_names, suite))
```

---

## License

All rights reserved. This code is part of a PhD in Artificial Intelligence at UPM and is provided for **educational purposes only**; any other use requires the author's permission. A formal open-source license will be finalized upon publication.

*Todos los derechos reservados. Este código forma parte de un doctorado en Inteligencia Artificial en la UPM y se ofrece únicamente con fines educativos; cualquier otro uso requiere permiso del autor. La licencia de código abierto se definirá tras la publicación.*

## Code Attribution

Some code fragments were drafted with the assistance of programming tools (Claude Code) and subsequently reviewed and validated manually.

*Algunos fragmentos de código fueron esbozados con ayuda de herramientas de autocompletado y asistentes de programación (Claude Code), y posteriormente corregidos y validados manualmente.*
