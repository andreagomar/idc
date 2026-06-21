# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Global configuration constants for the IDC experiment.
Centralises all seeds, decision thresholds, metric family groupings, and
property mappings used across the experiment pipeline. Import this module
directly instead of hard-coding any of these values elsewhere.

Constants
---------
SEED_F1, SEED_F2
    Seeds for the two model variants (f1, f2) of each dataset.
SEED_SPLIT
    Seed for the train/test split.
SEED_SAMPLE
    Seed for instance sub-sampling during evaluation.
TH
    Dict of decision thresholds used by the axiom evaluation functions
    (see :mod:`idc.axioms`).
FAMILIES
    Grouping of metrics into the three property families used for
    coverage scoring: fidelity (A), robustness (B), and sparsity/coverage (D).
HIGHER_BETTER / LOWER_BETTER
    Lists of metric names partitioned by their optimisation direction.
METRIC_TO_PROPS
    Maps each metric column name to the set of XAI properties it measures.
    Property codes: FF=Functional Fidelity, CA=Causality/Counterfactuals,
    PM=Parsimony, CL=Completeness, RB=Robustness, FA=Fairness.
PROPERTIES_MEASURED
    Set of property codes addressed by at least one metric in the suite, and
    used as the coverage target set by the minimal-suite greedy (NB05).
    Includes FA: the Fairness axis is covered by EQL_mean / EQT_mean
    (González-Sendino et al., 2025), which are computable only on D2 (the
    only dataset with protected attributes). When EQL_mean is healthy it is a
    legitimate coverage target and is selected into the minimal suite like any
    other metric; FA is therefore part of the core repertoire, not excluded.
    On datasets without sensitive attributes EQL/EQT are simply unavailable
    and FA becomes an empirical gap for that dataset.
PROPERTIES_OPEN
    Set of property codes with no implemented metric in the current pipeline.
    Current open gaps: CR (Comprehensibility — requires user study),
    TR (Transparency — not directly computable from attribution vectors),
    CT (Contrastivity — requires explicit alternative prediction targets).
"""

SEED_F1 = 42
SEED_F2 = 123
SEED_SPLIT = 7
SEED_SAMPLE = 11

TH = dict(
    aopc_adj_min=0.10,  # AOPC - AOPC(RND) > value
    gini_min=0.50,  # cobers Sparsity
    stability_min=0.40,  # cobers Robustness rank (not used: STAB excluded per artefact)
    rankdis_dissoc=0.70,  # disociable pair if RankDis > value
    indep_top_pct=0.75,  # independent method if it outranges P75 in a single metric
    indep_min_triggers=2,  # Ind requires to outrange P75/P25 in >= 2 metrics
    cov_family_min_pass=2,  # cover family if it passes >= 2 metrics
    cov_global_min_fams=2,  # global coverage: >= 2 of 3 families
    dis_ratio_min=0.33,  # dissociated from >= 1/3 of the other methods
    dis_require_cov=True,  # Dis only counts if Cov_n_families >= 1 (avoids rewarding noise)
    informative_eps=0.01,  # minimum spread (without RND) to consider the informative metric
)

FAMILIES = {
    "A_fidelity": ["AOPC_mean", "INFD_mean", "COMP_mean"],
    "B_robustness": ["SENS_mean", "LIPS_mean"],
    "D_sparsity_cov": ["GINI_mean"],
}
HIGHER_BETTER = [
    "AOPC_adj",
    "AOPC_mean",
    "SENS_mean",
    "STAB_mean",
    "GINI_mean",
    "CA_mean",
]
LOWER_BETTER = [
    "INFD_mean",
    "LIPS_mean",
    "COMP_mean",
    "CC_mean",
    "EQL_mean",
    "EQT_mean",
]

METRIC_TO_PROPS = {
    "AOPC_mean": {"FF"},
    "INFD_mean": {"FF"},
    "COMP_mean": {"FF", "CL"},
    "SENS_mean": {"RB"},
    "LIPS_mean": {"RB"},
    "STAB_mean": {"RB"},
    "GINI_mean": {"PM", "CL"},
    "CA_mean": {"CA"},
    "CC_mean": {"CC"},
    "EQL_mean": {"FA"},
    "EQT_mean": {"FA"},
}
# REMOVED: "CAA_mean" (Counterfactual Attribution Agreement)
#   Reason: Deprecated and classification-only (D2 only).
#   Replacement: CA_mean (CausalAlign) provides regression-compatible causality.
#
# NOTE on "CC_mean" (Coherence via Sanity Check):
#   Computed in NB02 for gradient methods (IG/SG/DL) and, via model-agnostic
#   randomization wrappers, for LIME and KernelSHAP on the MLP models (f1/f2) —
#   5 of 6 methods per MLP context. TreeSHAP/XGBoost (f3) remain NaN: trees have
#   no weights to Gaussian-randomize.

# All metrics that can be evaluated (used by informativeness axiom validation)
VALID_METRICS = set(HIGHER_BETTER) | set(LOWER_BETTER) | set(METRIC_TO_PROPS.keys())
PROPERTIES_MEASURED = {"FF", "CA", "PM", "CL", "RB", "FA", "CC"}
PROPERTIES_OPEN = {"CR", "TR", "CT"}
