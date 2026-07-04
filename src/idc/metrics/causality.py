# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Causality and counterfactual alignment metrics for XAI attribution methods.

Active vs. reference
--------------------
The metric wired into the empirical pipeline (NB03 → NB05) for the CA
(Causality / Counterfactuals) property is **CausalAlign** (``causal_alignment``).
``counterfactual_attribution_agreement`` (CAA) and ``decision_flip`` (DFS) are
**not used in the matched experiment** — they are retained as reference
implementations because they did not fit the experimental setup (CAA and DFS
are classification-only, so they cannot score the regression dataset D1, whereas
CausalAlign covers both tasks). They are kept intentionally for future reuse and
to document the design space; do not assume they feed any reported result.

CAA — Counterfactual Attribution Agreement  (reference only)
    Data-anchored: finds the nearest real opposite-class instance in a
    reference pool and measures whether |phi| correctly ranks the features
    that actually differ between x_i and that neighbour.

DFS — Decision Flip Score  (reference only)
    Model-anchored: removes features in decreasing attribution-importance
    order, replacing each with its training-mean baseline, and measures
    how quickly the model's predicted class changes.  Higher DFS means
    the attribution identifies the causally decisive features efficiently.
    It was drafted as a classification-only candidate before the now-removed
    SUFF metric was dropped; it is retained only to document the design space.

CAA and DFS are classification-only — there is no natural decision boundary
in regression tasks.

CausalAlign — Causal Alignment (intervention-based, regression-compatible) — ACTIVE
    Measures how well attributions rank features by their true causal
    (interventional) effect on the model output. For each feature j,
    computes the output change when that feature is replaced by its
    baseline value, then measures Spearman rank correlation between
    |phi| and |intervention effects|.  High CA means attributions
    correctly identify which features causally drive the output.
    Works for both regression and classification.
"""

from typing import Any, Callable

import numpy as np
from scipy.spatial import cKDTree  # type: ignore[import-untyped]
from scipy.stats import spearmanr  # type: ignore[import-untyped]


def counterfactual_attribution_agreement(
    phi: np.ndarray,
    X_sample: np.ndarray,
    X_reference: np.ndarray,
    pred_sample: np.ndarray,
    pred_reference: np.ndarray,
) -> np.ndarray:
    """
    **DEPRECATED:** Disconnected from active pipeline. Superseded by causal_alignment()
    for regression-compatible causality measurement. Function retained in codebase for
    reference only.

    Counterfactual Attribution Agreement (CAA).
    For each instance x_i in X_sample, finds the nearest real instance in
    X_reference that carries a different predicted class (the data-anchored
    counterfactual x_cf), then computes:

        CAA_i = Spearman(|phi_i|, |x_cf - x_i|)   over features

    Higher values mean the attribution correctly ranks the features that
    actually differ between x_i and its nearest opposite-class neighbour.

    Data-anchored counterfactuals (real test-set instances) are used instead
    of synthetic ones to guarantee in-distribution queries, work uniformly
    across all model types (MLP and XGBoost), and avoid optimisation
    hyperparameters.

    Args:
        phi: Attribution matrix of shape (N, d).
        X_sample: The N explain instances, shape (N, d).
        X_reference: Reference pool for nearest-neighbour search, shape
            (M, d). Typically the full test set of the same dataset.
        pred_sample: Integer predicted class for each row of X_sample, (N,).
        pred_reference: Integer predicted class for each row of X_reference,
            (M,).

    Returns:
        ndarray of shape (N,) with per-instance CAA scores in [-1, 1].
        NaN is returned for instances where no opposite-class reference
        exists or where one of the rank vectors is constant.
    """
    N = len(X_sample)
    scores = np.full(N, np.nan, dtype=np.float32)

    # Build one KDTree per unique predicted class in the reference pool.
    # Each tree is constructed once and queried up to N times, amortising
    # the O(M·d) cost that the previous per-instance L2 sweep paid N times.
    unique_classes: list[int] = sorted({int(c) for c in pred_reference})
    trees: dict[int, Any] = {}  # cKDTree; Any because scipy has no stubs
    tree_rows: dict[int, np.ndarray] = {}
    for c in unique_classes:
        idx = np.where(pred_reference == c)[0]
        trees[int(c)] = cKDTree(X_reference[idx])
        tree_rows[int(c)] = idx

    for i in range(N):
        c_i = int(pred_sample[i])
        # Find the nearest opposite-class instance across all opposite trees.
        best_dist: float = np.inf
        best_cf: np.ndarray | None = None
        for c_opp, tree in trees.items():
            if c_opp == c_i:
                continue
            dist, loc_idx = tree.query(X_sample[i], k=1)
            if dist < best_dist:
                best_dist = dist
                best_cf = X_reference[tree_rows[c_opp][loc_idx]]

        if best_cf is None:
            continue
        delta = np.abs(best_cf - X_sample[i])
        # Skip when counterfactual is identical or attribution is constant
        if delta.std() < 1e-10 or np.abs(phi[i]).std() < 1e-10:
            continue
        rho, _ = spearmanr(np.abs(phi[i]), delta)
        if np.isfinite(rho):
            scores[i] = float(rho)

    return scores


def decision_flip(
    phi: np.ndarray,
    X: np.ndarray,
    predict_class_fn: Callable[..., Any],
    baseline: np.ndarray,
    max_features: int | None = None,
) -> np.ndarray:
    """
    Decision Flip Score (DFS) — proposed candidate metric for the CA
    (Causality / Counterfactuals) property.

    **Reference only:** not wired into the matched experiment (classification-only,
    so it cannot score the regression dataset D1). Retained for future reuse;
    the active CA metric is :func:`causal_alignment`.

    Motivation and role in the IDC framework
    -----------------------------------------
    Historical note: DFS was drafted when an early configuration exposed a
    Causality gap covered only by the SUFF (Sufficiency) metric, which was
    globally degenerate because:

    * In regression (D1) every feature contributes continuously to the
      output, so the RND baseline (random attribution order) achieves high
      sufficiency by accident — RND leads in 5 of 6 contexts.
    * SUFF measures *magnitude preservation* (is the prediction with top-k
      features close to the original?), which is scale-dependent and
      collapses when all features are moderately important.

    In the current framework SUFF has been removed and the active model-causality
    probe (``causal_alignment``, CA) maps to FAITH, so the minimal suite
    {COMP, GINI, LIPS} has no empirical gap; genuine world-causality (CAUSAL)
    is a *declared* open gap (unmeasurable without an external SCM). DFS remains
    reference-only.

    DFS replaces the continuous magnitude test with a binary question:
    *does the model's predicted class change?*  This makes it immune to
    scale sensitivity and, for typical classifiers with a clear decision
    boundary, naturally separates good attributions from random ones without
    requiring a RND-adjusted correction.

    Algorithm
    ---------
    For each explain instance x_i (shape (d,)):

    1. **Rank** all d features by decreasing absolute attribution |phi_i|.
       Feature rank_order[i, 0] is the most important; rank_order[i, d-1]
       the least important.

    2. **Incremental masking**: build max_k masked variants of x_i::

           masked[k] = x_i  with the top-(k+1) features
                             replaced by  baseline[those features]

       Each variant adds exactly one more feature replacement on top of the
       previous one, so the masking is cumulative and strictly ordered by
       attribution importance.

    3. **Single forward pass**: concatenate x_i (original) with all max_k
       masked variants into a batch of shape (max_k + 1, d) and call
       predict_class_fn once.  This amortises the per-call overhead across
       all removal steps for instance i.

    4. **Find the flip point** k_flip_i: the 1-indexed removal step at which
       the predicted class first differs from the original::

           k_flip_i = min { k : class(masked[k]) ≠ class(x_i) }

       If no flip occurs within max_k steps, k_flip_i = max_k + 1.

    5. **Score**::

           DFS_i = (d - k_flip_i + 1) / d   if flip occurred
           DFS_i = 0                          otherwise

       Equivalently, DFS_i is the *area under the flip curve*: the fraction
       of removal steps k ∈ {1, …, d} for which the class has already
       changed.  This gives:

           k_flip = 1  ->  DFS = 1.00  (top feature alone flips decision)
           k_flip = 2  ->  DFS = (d-1)/d
           k_flip = d  ->  DFS = 1/d   (almost all features needed)
           no flip     ->  DFS = 0.00

    Relation to CAA (the other CA metric in this module)
    -----------------------------------------------------
    CAA is **data-anchored**: it finds the nearest real opposite-class
    instance x_cf in a reference pool and measures whether |phi_i| correctly
    ranks the features that differ between x_i and x_cf.  CAA answers the
    question *"does the attribution agree with observed counterfactuals?"*

    DFS is **model-anchored**: it constructs a synthetic counterfactual by
    progressively masking features and asks *"can we reach the decision
    boundary efficiently by following the attribution?"*  DFS requires only
    predict_class_fn and a baseline; it does not need a reference pool or
    opposite-class instances.

    The two metrics are complementary:
    * High CAA + high DFS  -> strong CA evidence (attribution aligns with both
      observed data counterfactuals and model decision boundaries).
    * High CAA + low DFS   -> attribution matches data structure but the model
      decision boundary is not aligned with the observed feature differences.
    * Low CAA + high DFS   -> model is sensitive to the attributed features but
      those features are not the ones that distinguish real opposite-class
      instances (possible model shortcut / confound).

    Relation to AOPC (Fidelity family, FF property)
    ------------------------------------------------
    Both AOPC and DFS use greedy feature deletion ordered by attribution
    importance.  Their key differences:

    * **Target**: AOPC measures the drop in *prediction magnitude* (FF);
      DFS measures *class change* (CA).
    * **Scale**: AOPC output depends on the magnitude of f(x); DFS is always
      in [0, 1] regardless of model output scale.
    * **Task**: AOPC applies to both regression and classification; DFS is
      classification-only.
    * **Degeneracy**: AOPC on datasets where all features matter (e.g., D1)
      gives RND a high baseline because random deletion still removes some
      important features; DFS is less prone to this because flipping the
      decision is a harder threshold to meet by chance.

    Expected behaviour under RND baseline
    --------------------------------------
    For a random attribution the features are removed in arbitrary order.  If
    the model truly relies on p ≪ d features for the decision boundary, the
    expected position of the first decisive feature under random ordering is
    approximately d/(p+1).  A good attribution should place all p decisive
    features at the top of the ranking, achieving k_flip ≤ p.  Therefore:

        E[DFS | good attribution] ≈ (d - p + 1) / d   (high)
        E[DFS | RND attribution]  ≈ (p) / d            (low for p ≪ d)

    This natural separation makes DFS informative even without a RND-adjusted
    correction, unlike AOPC on D1 where all features are moderately important.

    Computational cost
    ------------------
    O(N x max_k) model evaluations, executed as N batched forward passes of
    size (max_k + 1, d) each.  For N = 150, d = 95 (D2 in this experiment)
    this is 150 forward passes of 96 rows — negligible for MLP and XGBoost.

    Limitations
    -----------
    * **Classification only**: there is no decision-class flip in regression.
      The function raises ValueError if called with a regression task (callers
      should gate on task type, as done for CAA in NB03).
    * **Baseline choice**: features are replaced with the training-mean
      baseline, consistent with AOPC, SUFF, and CAA in this codebase.
      Different baselines (zero, random draw from training distribution) would
      shift absolute DFS values but should preserve cross-method rankings.
    * **No-flip instances** (score = 0): occur when the baseline vector itself
      is classified identically to x_i, or when the model relies on feature
      interactions that are not disrupted by single-feature masking.  A high
      no-flip rate indicates that the classifier is interaction-heavy and that
      single-feature attribution methods (linear proxies) may be inadequate
      for CA measurement.
    * **Feature scale**: features with larger absolute values will also have
      larger absolute attributions in gradient-based methods (IG, SG, DL),
      which could bias the removal order.  Feature normalisation (applied
      during model training in this experiment) mitigates this.

    Args:
        phi: Attribution matrix, shape (N, d).  Any sign convention is
            accepted; absolute values |phi| are used to rank features.
        X: Explain instances, shape (N, d).  Must correspond row-for-row
            with phi.
        predict_class_fn: Callable with signature
            ``(X_batch: np.ndarray of shape (M, d)) -> np.ndarray of shape
            (M,) with integer class labels``.
            Must handle arbitrary batch sizes M ≥ 1.  Example usage::

                from idc.models import predict_classification_proba
                predict_class_fn = lambda X: (
                    predict_classification_proba(model, X, device=device)
                    .argmax(1)
                )

            This is intentionally distinct from the PREDICT_FN entries in
            NB03 (which return logits / margins) — DFS requires class labels.
        baseline: Per-feature baseline value, shape (d,).  Typically the
            training-set column mean.  Features removed at step k are set to
            this vector.
        max_features: Maximum number of features to remove before recording
            'no flip'.  Defaults to d (complete removal sequence).  Reducing
            this value speeds up computation at the cost of assigning DFS = 0
            to instances that would flip at k > max_features.

    Returns:
        ndarray of shape (N,) with DFS scores in [0, 1].  Score 0 means
        the decision never flipped within max_features removals.  Unlike CAA,
        NaN is never returned — every instance receives a defined score.

    Raises:
        ValueError: if phi or X have incompatible shapes.
    """
    phi = np.asarray(phi, dtype=np.float32)
    X = np.asarray(X, dtype=np.float32)
    if phi.shape != X.shape:
        raise ValueError(
            f"phi and X must have the same shape; got {phi.shape} vs {X.shape}"
        )

    N, d = phi.shape
    baseline = np.asarray(baseline, dtype=np.float32).ravel()
    if baseline.shape[0] != d:
        raise ValueError(f"baseline must have d={d} elements; got {baseline.shape[0]}")
    max_k = d if max_features is None else min(int(max_features), d)

    # Descending rank order of |phi| per instance.
    # rank_order[i, 0] = index of the most important feature for instance i.
    rank_order = np.argsort(np.abs(phi), axis=1)[:, ::-1]  # (N, d)

    scores = np.zeros(N, dtype=np.float32)

    for i in range(N):
        # Build max_k masked variants: row k+1 = x_i with top-(k+1) features
        # replaced by baseline.  Row 0 is the unmasked original.
        full_batch = np.tile(X[i], (max_k + 1, 1))  # (max_k+1, d)
        top_k = rank_order[i, :max_k]  # feature indices, priority order
        for k in range(max_k):
            # Apply the cumulative mask for this row directly from the tile copy
            # of x_i — no need to carry forward from the previous row.
            full_batch[k + 1, top_k[: k + 1]] = baseline[top_k[: k + 1]]

        # Single forward pass: row 0 = original, rows 1..max_k = masked
        preds = predict_class_fn(full_batch)  # (max_k+1,)
        if i == 0 and not isinstance(preds[0], (int, np.integer)):
            raise TypeError(
                f"predict_class_fn must return integer class labels "
                f"(got {type(preds[0]).__name__}). "
                "If it returns probabilities or logits, wrap it: "
                "lambda X: predict_fn(X).argmax(axis=1)"
            )
        orig_class = int(preds[0])

        # First removal step at which the class changes (1-indexed)
        flipped = preds[1:] != orig_class  # (max_k,) boolean
        if flipped.any():
            k_flip = int(np.argmax(flipped)) + 1
            scores[i] = float(d - k_flip + 1) / d

        # else: scores[i] remains 0.0 (no flip within max_k steps)

    return scores


def causal_alignment(
    phi: np.ndarray,
    X_input: np.ndarray,
    predict_fn: Callable[..., Any],
    x_baseline: np.ndarray,
) -> np.ndarray:
    """
    Causal Alignment (CA) metric: regression and classification compatible.

    Measures how well attributions rank features by their true causal
    (interventional) effect on the model output. For each feature j,
    computes the change in model output when that feature is replaced
    by its baseline value:

        Delta_j(x_i) = f(x_i) - f(x_i with x_i[j] := baseline[j])

    Then measures the rank correlation between the attribution vector
    and the magnitude of interventional effects:

        CA_i = Spearman( |phi_i|, |Delta_i| ) over all features j

    Averaging over instances gives the per-method CA score.

    Motivation
    ----------
    In regression with many moderately-important features, SUFF_mean
    (magnitude preservation) becomes degenerate because removing top-k
    features still leaves other important features that predict well,
    so RND baseline achieves comparable scores.  CausalAlign avoids this
    by measuring whether attributions correctly identify which features
    causally drive output changes — a more fundamental property of
    causality.  Unlike SUFF, CA works naturally for both regression
    and classification.

    Relation to other metrics
    --------------------------
    * **SUFF (Sufficiency)**: Asks "can the top-k features alone recreate
      the output?" (magnitude-based).  Degenerate in regression when all
      features matter.
    * **CAA (Counterfactual Attribution Agreement)**: Asks "do attributions
      match real opposite-class instances?" (data-anchored, classification-
      only).
    * **CausalAlign**: Asks "do attributions rank features by causal effect?"
      (intervention-based, regression-compatible).

    Computational cost
    ------------------
    O(N x d) model evaluations: for each instance, one forward pass with
    each of d features replaced by baseline.  For N=150, d=95 this is
    150 * 95 ≈ 14,250 forward passes.  Negligible for MLP and XGBoost
    on small-to-medium datasets.

    Args:
        phi: Attribution matrix of shape (N, d).
        X_input: Input data of shape (N, d).
        predict_fn: Callable returning predictions of shape (N,) for input
            of shape (N, d).  Works with any model type and task
            (regression, classification).
        x_baseline: Baseline feature vector of shape (d,).  Typically the
            training-set column mean.  When a feature is intervened, it
            is replaced with this value.

    Returns:
        ndarray of shape (N,) with per-instance CA scores in [-1, 1].
        NaN is returned for instances where the intervention effects are
        constant (no feature has a causal effect) or where the attribution
        vector is constant (no feature is attributed).  Otherwise,
        CA in [-1, 1] where:
        - 1.0  = perfect agreement (high |phi| ↔ high |Delta|)
        - 0.0  = no correlation
        - -1.0 = perfect disagreement
    """
    phi_arr = np.asarray(phi, dtype=np.float32)
    X_arr = np.asarray(X_input, dtype=np.float32)
    if phi_arr.shape != X_arr.shape:
        raise ValueError(
            f"phi and X_input must have the same shape; got {phi_arr.shape} vs {X_arr.shape}"
        )

    N, d = phi_arr.shape
    baseline = np.asarray(x_baseline, dtype=np.float32).ravel()
    if baseline.shape[0] != d:
        raise ValueError(
            f"x_baseline must have d={d} elements; got {baseline.shape[0]}"
        )

    # Predict on original instances (batch once)
    f_original = predict_fn(X_arr)  # (N,)

    scores = np.full(N, np.nan, dtype=np.float32)

    for i in range(N):
        # Compute intervention effect for each feature:
        # Delta_j = f(x_i) - f(x_i with feature j replaced by baseline[j])
        X_intervened = np.tile(X_arr[i : i + 1], (d, 1))  # (d, d) — d copies of x_i
        for j in range(d):
            X_intervened[j, j] = baseline[j]  # Replace feature j with baseline

        # Batch prediction: all d interventions
        f_intervened = predict_fn(X_intervened)  # (d,)
        delta = np.abs(f_original[i] - f_intervened)  # (d,)

        # Spearman rank correlation: |phi_i| vs |delta_i|
        attr_abs = np.abs(phi_arr[i])
        attr_std = float(np.std(attr_abs))
        delta_std = float(np.std(delta))
        if attr_std < 1e-10 or delta_std < 1e-10:
            # Degenerate: no variation in attributions or effects
            continue
        rho, _ = spearmanr(attr_abs.tolist(), delta.tolist())
        if np.isfinite(rho):
            scores[i] = float(rho)

    return scores
