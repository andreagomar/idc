# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Axiom-based evaluation functions for XAI attribution methods.
Implements the four evaluation criteria used in the IDC framework:

- Informativeness : a metric has meaningful signal when it shows
                    sufficient spread and is not dominated by the RND baseline.
- Independence    : a method is independent when it outperforms the
                    75th-percentile threshold on at least N metrics.
- Dissociability  : for methods, a pair is dissociable when their rank
                    disagreement is high and/or their mutual information
                    is below the group median; for metrics, it is set-wise
                    and bilateral -- suite members must be irreducible given
                    the rest of the suite, discarded metrics must be
                    reconstructible from it. Two estimators are available:
                    distance correlation (joint dependence) and predictive
                    reconstructibility (out-of-sample R^2), which is the one
                    that does not dilute when the comparison set grows.
- Coverage        : a method covers a property family when it satisfies
                    a minimum number of that family's metrics; global
                    coverage requires satisfying enough families.
- Level-2 metric analysis : build_metric_score_matrix,
                             compute_metric_pairwise_dependence,
                             compute_metric_pca,
                             compute_metric_independence_l2,
                             compute_metric_dissociability_l2
"""

# Helpers
from idc.axioms._helpers import compute_aopc_adjusted

# Coverage
from idc.axioms.coverage import (
    compute_coverage,
    coverage,
    coverage_score,
    metric_satisfied,
)

# Dissociability
from idc.axioms.dissociability import (
    bilateral_dissociability,
    compute_metric_dissociability_l2,
    compute_metric_pairwise_dependence,
    compute_setwise_dissociability,
    dis_matrix,
    is_dissociable,
    predictive_redundancy,
    score_cols_from_matrix,
    setwise_dcor,
)

# Greedy algorithm
from idc.axioms.greedy import evaluate_suite, greedy_minimal_suite

# Independence
from idc.axioms.independence import (
    compute_metric_independence_l2,
    is_independent,
    pairwise_dcor,
)

# Informativeness
from idc.axioms.informativeness import (
    build_informativeness_table,
    metric_is_informative,
)

# Loaders
from idc.axioms.loaders import (
    load_metric_independence,
    load_metric_informativeness,
    load_metric_pairs,
)

# Shared utilities
from idc.axioms.shared import build_metric_score_matrix, compute_metric_pca

__all__ = [
    # Informativeness
    "build_informativeness_table",
    "metric_is_informative",
    # Independence
    "is_independent",
    "compute_metric_independence_l2",
    "pairwise_dcor",
    # Dissociability
    "is_dissociable",
    "dis_matrix",
    "compute_metric_pairwise_dependence",
    "compute_metric_dissociability_l2",
    "compute_setwise_dissociability",
    "setwise_dcor",
    "predictive_redundancy",
    "bilateral_dissociability",
    "score_cols_from_matrix",
    # Coverage
    "metric_satisfied",
    "compute_coverage",
    "coverage",
    "coverage_score",
    # Shared
    "build_metric_score_matrix",
    "compute_metric_pca",
    # Greedy
    "evaluate_suite",
    "greedy_minimal_suite",
    # Helpers
    "compute_aopc_adjusted",
    # Loaders
    "load_metric_independence",
    "load_metric_informativeness",
    "load_metric_pairs",
]
