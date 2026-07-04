# Using the Greedy Algorithm: Complete Example

This document explains how to use the IDC framework's greedy algorithm for metric suite selection on your own model and data.

## Quick Summary

**Problem:** You have a model, a dataset, and multiple XAI methods (IG, LIME, etc.). You want to know: *Which metrics should I use to comprehensively evaluate these methods without redundancy?*

**Solution:** The greedy algorithm selects a minimal suite of metrics that covers all 3 measurable referents (FAITH, PARS, ROB) while preferring independent and dissociable metrics.

## The Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. YOUR INPUTS                                                  │
├─────────────────────────────────────────────────────────────────┤
│ • Model (e.g., neural network, XGBoost)                        │
│ • Dataset (e.g., train/test split)                             │
│ • XAI Methods (e.g., IG, LIME, SG, DL, KS)                     │
│ • Candidate Metrics (e.g., AOPC, GINI, INFD, CA, CC, etc.)     │
│                                                                  │
│ → Run your model on test set                                   │
│ → Generate attributions using each method                      │
│ → Compute each metric on the attributions                      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 2. METRICS RESULTS (pandas DataFrame)                           │
├─────────────────────────────────────────────────────────────────┤
│ Shape: (N_instances, N_metrics)                                │
│ Example:                                                        │
│   AOPC_adj  INFD_mean  COMP_mean  SENS_mean  ... CA_mean       │
│   0.82      0.79       0.81       0.75      ... 0.65           │
│   0.85      0.82       0.83       0.78      ... 0.68           │
│   ...                                                           │
│                                                                  │
│ → Can be loaded from CSV: pd.read_csv('metrics_results.csv')   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 3. COMPUTE AXIOM SCORES                                         │
├─────────────────────────────────────────────────────────────────┤
│ Level-2 Independence:   1 - max(dCor with all other metrics)   │
│ Level-2 Dissociability: pairwise (Spearman ρ, dCor, MI)        │
│ Health Check: which metrics are "informative" (non-degenerate) │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 4. GREEDY ALGORITHM                                             │
├─────────────────────────────────────────────────────────────────┤
│ Input:  Healthy metrics + axiom scores                         │
│ Output: Minimal metric suite covering all properties           │
│ Logic:  max(coverage + λ_D·dissociability + λ_I·independence)  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 5. RECOMMENDATION                                               │
├─────────────────────────────────────────────────────────────────┤
│ "Use these N metrics to evaluate your methods:                 │
│  {COMP, GINI, LIPS}"  (one per referent: FAITH, PARS, ROB)     │
└─────────────────────────────────────────────────────────────────┘
```

## Adapting the Example for Your Data

### Option 1: Start with Mock Data (Understanding)

```bash
python example_of_use.py
```

This runs the entire pipeline with synthetic data, showing:
- How axiom scores are computed
- How greedy selection works
- Visualization of independence and dissociability
- Quality metrics for the selected suite

**Output:**
- Console log with step-by-step trace
- `example_greedy_selection.png` — visualizations

### Option 2: Use Your Own Data (Production)

Minimal adaptation:

```python
import pandas as pd
from idc.axioms import build_metric_score_matrix, compute_metric_independence_l2
from idc.axioms.dissociability import score_cols_from_matrix
from idc.axioms.greedy import greedy_minimal_suite
from idc.config import METRIC_TO_PROPS, PROPERTIES_MEASURED

# 1. Load your metric results (N_instances × N_metrics)
metrics_df = pd.read_csv("my_metrics_results.csv")
print(f"Loaded metrics: shape {metrics_df.shape}")

# 2. Build the standardized score matrix, then the greedy's two inputs:
#    - df_ind:     per-metric Level-2 independence (1 - max dCor)
#    - score_cols: standardized column per metric, for set-wise dissociability
metric_cols = metrics_df.columns.tolist()
score_matrix, metric_names = build_metric_score_matrix(metrics_df, metric_cols)

df_ind = compute_metric_independence_l2(score_matrix, metric_names, tau_ind=0.5)
score_cols = score_cols_from_matrix(score_matrix, metric_names)

# 3. Use all metrics as candidate pool (greedy will select the best subset)
healthy_pool = metric_names

# 4. Run greedy algorithm (2nd positional arg is score_cols, NOT a pairs frame)
suite, covered, gaps, trace = greedy_minimal_suite(
    df_ind,
    score_cols,
    PROPERTIES_MEASURED,
    healthy_pool,
    lambda_D=1.0,  # Dissociability weight
    lambda_I=0.5,  # Independence weight
    metric_to_props=METRIC_TO_PROPS,
    verbose=True,
)

# 5. Display results
print(f"\nRecommended metric suite ({len(suite)} metrics):")
for m in sorted(suite):
    print(f"  • {m}")
print(f"\nCovered referents: {covered}")
if gaps:
    print(f"⚠ Gaps: {gaps}")
```

## Key Inputs Explained

### 1. `metrics_df` (pandas DataFrame)

**Shape:** (N_instances, N_metrics)

**Columns:** metric names (e.g., `AOPC_adj`, `GINI_mean`, `CA_mean`)

**Values:** numerical scores for each metric on each instance

**Source:** Output from Notebooks 03, or your own metric computation pipeline

**Example:**
```
   AOPC_adj  INFD_mean  COMP_mean  GINI_mean  CA_mean  CC_mean
0     0.82       0.79       0.81       0.62      0.65     0.15
1     0.85       0.82       0.83       0.58      0.68     0.12
...
```

### 2. `df_ind` (pandas DataFrame)

**Source:** `compute_metric_independence_l2(score_matrix, metric_names)`

**Columns:**
- `metric` — metric name
- `ind_score` — independence score in [0, 1] (higher = more independent)
- `is_independent` — boolean flag (True if `ind_score > tau_ind`)
- `max_dcor` — maximum distance correlation with all other metrics
- `max_mi` — maximum mutual information with all other metrics

**Interpretation:**
- `ind_score = 1 - max_dcor`: measures how independent this metric is from its most-correlated peer
- τ_ind = 0.5 (default): a metric is independent if `ind_score > 0.5`

### 3. `score_cols` (dict)

**Source:** `score_cols_from_matrix(score_matrix, metric_names)`

**Structure:** `dict[str, np.ndarray]` — maps each short metric name (e.g. `GINI`) to its standardized score column. This is the input the greedy uses to compute **set-wise** dissociability, i.e. how reconstructible a metric is from the *joint* of the others (`dis = 1 - dCor(µ, rest)`), not just from a single partner.

**Interpretation:**
- The greedy adds a candidate that increases coverage and, among ties, prefers the one most dissociable from the metrics already in the suite and most independent overall.
- A separate diagnostic, `compute_metric_pairwise_dependence(score_matrix, metric_names)`, returns per-pair `spearman_rho`, `dcor_val`, `mi_val`, and a `dissociable` flag (`dcor_val < tau_dis`) if you want to inspect pairwise redundancy — but it is **not** what feeds the greedy.

## Greedy Algorithm Parameters

### `lambda_D` — Dissociability Weight

Controls how much the algorithm prefers metrics that don't overlap with the current suite.

```python
λ_D = 0.0   # Ignore dissociability → pick by coverage only (minimal suite)
λ_D = 1.0   # Balanced (default) → prefer diverse metrics
λ_D = 5.0   # Strongly prefer dissociable → may select larger suite
```

### `lambda_I` — Independence Weight

Controls how much the algorithm prefers metrics that are independent from all others.

```python
λ_I = 0.0   # Ignore independence → any metric with coverage is fine
λ_I = 0.5   # Mild preference (default) → tie-breaker when coverage is tied
λ_I = 2.0   # Strong preference → strongly favor distinctive metrics
```

### Filtering Metrics (Optional)

If you have a very large pool of metrics and want to filter out degenerate ones before running greedy, you can use the informativeness functions from the framework. For most cases, passing all metrics to `healthy_pool` works fine—the greedy algorithm will select the most informative subset.

## Output Interpretation

### Minimal Suite

```python
suite = {'COMP_mean', 'GINI_mean', 'LIPS_mean'}
```

This set contains 3 metrics, one per measurable referent, covering all of them. Each metric name has the suffix `_mean` (from Notebook 03 aggregation). Note that faithfulness facets such as `CA_mean` and `CC_mean` are healthy but not selected: they map to FAITH, which is already covered by the cheaper `COMP_mean`.

### Coverage

```python
covered = {'FAITH', 'PARS', 'ROB'}  # All 3 measurable referents
gaps = set()  # No gaps among measurable referents
```

Referents covered by the suite:
- **FAITH** (Faithfulness, referent = model `f`): COMP (also AOPC, INFD, CA, CC)
- **PARS** (Parsimony, referent = explanation form): GINI
- **ROB** (Robustness, referent = input perturbation): LIPS (also SENS, STAB)

Declared open gaps (never counted against coverage): FA, CR, TR, CT, CAUSAL.

### Trace

```python
trace = [
    {'step': 1, 'metric': 'GINI_mean', 'gain': 1, 'mean_dis_with_S': 0.0, ...},
    {'step': 2, 'metric': 'COMP_mean', 'gain': 1, 'mean_dis_with_S': 0.61, ...},
    {'step': 3, 'metric': 'LIPS_mean', 'gain': 1, 'mean_dis_with_S': 0.30, ...},
]
```

Each step shows:
- Which metric was selected
- How many new properties it adds (`gain`)
- Mean dissociability with current suite (`mean_dis_with_S`)
- Independence score (`ind`)
- Total score used for selection

## Common Questions

### Q: Do I need to include ALL metrics?

**A:** No. Start with a large candidate pool and the greedy algorithm will select only the most informative subset. If a metric consistently scores low on all instances, exclude it.

### Q: What if I only have 5-6 metrics?

**A:** The greedy algorithm still works. It will try to cover as many properties as possible with what you have. If a property can't be covered, it will appear in `gaps`.

### Q: Can I use this for method selection instead?

**A:** Not directly. The greedy algorithm is for metrics. For method selection, you'd need to:
1. Compute axiom scores on methods (Level-1, not Level-2)
2. Rank methods by axiom satisfaction
3. Use a different selection strategy

### Q: What if I want a larger/smaller suite?

**A:** Use hyperparameters:
- **Larger suite:** `lambda_D=5.0` (force metrics to be very dissociable)
- **Smaller suite:** `lambda_D=0.0` (only coverage matters)

### Q: How do I know if my selected suite is good?

**A:** Check:
- **Coverage:** Does `covered == target_props`? (should be 100% of the 3 measurable referents)
- **Independence:** Is `Ind_mean` as high as possible? (higher is better; on this collapsed tabular pool the minimal suite reaches ~0.21, versus ~0.07–0.09 for naive/redundant suites)
- **Dissociability:** `Dis_rate` is near 0 on this data because the metric landscape is strongly collapsed under distance correlation — the minimal suite's edge is in Independence and Coverage, not pairwise dissociability. On a less redundant pool a higher `Dis_rate` is achievable.

---

## Running the Example

```bash
# Install dependencies (if not already done)
pip install numpy pandas scikit-learn dcor matplotlib seaborn

# Run the example with mock data
python example_of_use.py

# Expected output:
# - Console log with all steps
# - example_greedy_selection.png (heatmaps + bar plots)
```

## For Questions or Issues

- Check the full framework analysis: `docs/IDC_FRAMEWORK_ANALYSIS.md`
- Examine notebook implementations: `xperiment/04_axioms.ipynb`, `xperiment/05_meta_evaluation.ipynb`
- Source code: `src/idc/axioms/` (independence, dissociability, coverage, greedy)
