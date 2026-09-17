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
    Maps each metric column name to the set of XAI properties (referents) it
    measures. Property codes are organised by *referent* — the truth-maker a
    metric is measured against:
      FAITH = Faithfulness (referent: the model f). Absorbs functional fidelity,
              completeness, model-causality and sanity/coherence-to-f; these all
              share the f-referent and are therefore not mutually dissociable in
              this setting (they form the empirical faithfulness cluster).
      PARS  = Parsimony (referent: the explanation's form). Computable from phi
              alone, without querying the model.
      ROB   = Robustness (referent: input perturbation).
PROPERTIES_MEASURED
    The three referents with a measurable truth-maker in this setting
    (FAITH, PARS, ROB), used as the coverage target set by the minimal-suite
    greedy (NB05). A suite covering all three covers every dimension that is
    genuinely measurable from attributions on tabular post-hoc XAI.
PROPERTIES_OPEN
    Declared quality axioms with no measurable referent in the current pipeline.
    They are kept in the vocabulary so Coverage can surface them as gaps:
      FA     (Fairness — explanation equity needs sensitive attributes and is
              partly a model-level audit; no genuine explanation-dependent
              metric exists in the pool. A model audit such as FLAI answers a
              different, complementary question and sits outside the suite.),
      CR     (Comprehensibility — requires a user study),
      TR     (Transparency — property of the generating process, not of phi),
      CT     (Contrastivity — requires explicit alternative prediction targets),
      CAUSAL (genuine world-causality — needs an external SCM / known causal
              graph, absent from real tabular datasets; the model-causality
              probe CA_mean is a faithfulness facet, not this referent).
"""

SEED_F1 = 42
SEED_F2 = 123
SEED_SPLIT = 7
SEED_SAMPLE = 11

TH = dict(
    aopc_adj_min=0.10,  # AOPC - AOPC(RND) > value
    gini_min=0.50,  # cobers Sparsity
    stability_min=0.40,  # cobers Robustness rank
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
]

# Referent-indexed mapping: every metric maps to the truth-maker it is measured
# against. FF/CL/model-causality/coherence all share the f-referent and collapse
# into FAITH (they are not mutually dissociable here); GINI is the only PARS
# metric; SENS/LIPS/STAB are ROB.
#
# CA_mean, CC_mean and STAB_mean are mapped and stay in the candidate pool, but
# NB05/NB06 keep them out of the Level-2 score matrix (`EXCLUDE_L2`), so they
# reach the greedy with Ind = Dis = 0.0 and can never win a tie-break. They are
# therefore demoted by *Coverage* — CA and CC map to FAITH, which one cheaper
# metric already covers — and not by measured redundancy. Only CC is genuinely
# sparse; CA and STAB are computed in every context.
METRIC_TO_PROPS = {
    "AOPC_mean": {"FAITH"},
    "INFD_mean": {"FAITH"},
    "COMP_mean": {"FAITH"},
    "SENS_mean": {"ROB"},
    "LIPS_mean": {"ROB"},
    "STAB_mean": {"ROB"},
    "GINI_mean": {"PARS"},
    "CA_mean": {"FAITH"},
    "CC_mean": {"FAITH"},
}
# REMOVED: "EQL_mean" / "EQT_mean" (Fairness via Gini-by-group, W1 distance)
#   Reason: not a genuine explanation-dependent fairness metric. The authentic
#   González-Sendino et al. (2025) Equality/Equity metric is a *model* audit
#   (computed from predictions by group, constant across explainers), so it
#   cannot rank XAI methods. FA is retained as a declared open axiom (a coverage
#   gap), not as a measured property.
#
# REMOVED: "CAA_mean" (Counterfactual Attribution Agreement)
#   Reason: Deprecated and classification-only (D2 only).
#   Replacement: CA_mean (CausalAlign) provides regression-compatible causality.
#
# NOTE on "CC_mean" (Coherence via Sanity Check):
#   Computed in NB02 for gradient methods (IG/SG/DL) and, via model-agnostic
#   randomization wrappers, for LIME and KernelSHAP on the MLP models (f1/f2) —
#   5 of 6 methods per MLP context. TreeSHAP/XGBoost (f3) remain NaN: trees have
#   no weights to Gaussian-randomize. Its referent is f's parameters, so it is a
#   faithfulness facet (FAITH), not a separate axis.

# All metrics that can be evaluated (used by informativeness axiom validation)
VALID_METRICS = set(HIGHER_BETTER) | set(LOWER_BETTER) | set(METRIC_TO_PROPS.keys())
PROPERTIES_MEASURED = {"FAITH", "PARS", "ROB"}
PROPERTIES_OPEN = {"FA", "CR", "TR", "CT", "CAUSAL"}
