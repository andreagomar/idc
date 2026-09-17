# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Greedy metric suite selection algorithm.
Constructs minimal metric suites that maximize property coverage while
preferring independent and mutually dissociable metrics.

Inputs
------
The selector consumes two precomputed summaries plus the standardized score
columns:

- ``df_ind``     : per-metric Independence score (``Ind_score`` = 1 - max pairwise
  dCor), precomputed because Independence is a *pairwise* property.
- ``score_cols`` : a dict mapping each short metric name (``"_mean"`` stripped) to
  its standardized score column. Used to compute *set-wise* Dissociability on the
  fly -- ``1 - redundancy(mu, joint of a set)`` -- so Dissociability is
  reconstructibility from a *group*, genuinely distinct from pairwise
  Independence. Build it with
  :func:`idc.axioms.dissociability.score_cols_from_matrix`. The redundancy
  estimator defaults to ``setwise_dcor``; pass ``redundancy_fn`` to swap in
  :func:`idc.axioms.dissociability.predictive_redundancy` instead.

Selection is **lexicographic**: coverage gain dominates, and the soft terms
(set-wise Dissociability against the current suite, Independence) only break ties
among equally-covering candidates. This guarantees coverage dominance -- no metric
is added unless it advances coverage -- for *any* weights ``lambda_D``, ``lambda_I``.
"""

import warnings
from typing import Callable, Optional

import numpy as np
import pandas as pd

from idc.axioms.dissociability import setwise_dcor


def _build_independence_lookup(df_ind: pd.DataFrame) -> dict[str, float]:
    """
    Build lookup dict for metric independence scores.

    Args:
        df_ind: DataFrame with columns metric, Ind_score.

    Returns:
        Dict mapping metric name to Ind_score.
    """
    return dict(zip(df_ind["metric"], df_ind["Ind_score"].astype(float)))


def _setwise_dissociability(
    metric: str,
    metric_set: set[str],
    score_cols: dict[str, np.ndarray],
    redundancy_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
) -> float:
    """
    Set-wise dissociability of ``metric`` against a set of other metrics:
    ``1 - redundancy(metric, joint of metric_set)``.

    Args:
        metric: Full metric name (e.g. ``"AOPC_mean"``).
        metric_set: Full metric names to measure redundancy against. ``metric``
            itself is ignored if present. Empty -> returns 0.0.
        score_cols: Short-name -> standardized column lookup.
        redundancy_fn: Redundancy estimator taking (col, rest) and returning a
            value in [0, 1]. Defaults to :func:`setwise_dcor`. Pass
            :func:`idc.axioms.dissociability.predictive_redundancy` to score
            reconstructibility instead of joint dependence.

    Returns:
        Dissociability in [0, 1]; 0.0 when the set is empty or columns are
        missing. High = carries information the set lacks (dissociable).
    """
    if redundancy_fn is None:
        redundancy_fn = setwise_dcor
    col = score_cols.get(metric.replace("_mean", ""))
    if col is None:
        return 0.0
    others = [
        score_cols[s.replace("_mean", "")]
        for s in metric_set
        if s != metric and s.replace("_mean", "") in score_cols
    ]
    if not others:
        return 0.0
    rest = np.column_stack(others)
    return float(np.clip(1.0 - redundancy_fn(col, rest), 0.0, 1.0))


def evaluate_suite(
    suite: set[str],
    df_ind: pd.DataFrame,
    score_cols: dict[str, np.ndarray],
    tau_dis: float = 0.5,
    redundancy_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
) -> dict[str, object]:
    """
    Evaluate a metric suite on Independence (Ind_mean) and Dissociability (Dis_rate).
    Coverage score (Cov_score) is not computed here; pass suite to
    :func:`coverage_score` separately.

    Args:
        suite: Set of metric names (e.g. ``{'COMP_mean', 'GINI_mean', 'SENS_mean'}``).
        df_ind: DataFrame with columns ``metric`` and ``Ind_score``. Each row
            gives the (pairwise) independence score for one metric.
        score_cols: Dict mapping short metric name to its standardized score
            column. Used to compute set-wise dissociability within the suite.
        tau_dis: A suite metric counts as dissociable when its set-wise
            dissociability against the rest of the suite exceeds ``tau_dis``.
            Defaults to 0.5.
        redundancy_fn: Redundancy estimator forwarded to the set-wise
            dissociability term. Defaults to ``setwise_dcor``. Pass the same
            estimator used by :func:`greedy_minimal_suite`, otherwise the
            reported ``Dis_rate`` and the selection come from different
            measures.

    Returns:
        Dict with keys:

        - ``metrics``  : comma-separated sorted short metric names.
        - ``size``     : number of metrics in the suite.
        - ``Ind_mean`` : mean Ind_score across suite metrics (float, rounded to 3 dp).
        - ``Dis_rate`` : fraction of suite metrics that are set-wise dissociable
                         against the rest of the suite (float, rounded to 3 dp).
                         None when the suite has fewer than two metrics.
        - ``Dis_mean`` : mean set-wise dissociability across suite metrics, before
                         thresholding. Reported alongside ``Dis_rate`` because the
                         rate saturates whenever the whole distribution sits on one
                         side of ``tau_dis``, and then only ``Dis_mean`` still
                         carries the variation. None under the same condition.

        Metrics whose dissociability cannot be estimated (non-finite score) are
        excluded from both statistics rather than counted as non-dissociable.
    """
    if not suite:
        return {"metrics": "", "size": 0, "Ind_mean": 0.0, "Dis_rate": None}

    ind_lookup = _build_independence_lookup(df_ind)
    ind_mean = float(np.mean([ind_lookup.get(m, 0.0) for m in suite]))

    dis_rate: Optional[float] = None
    dis_mean: Optional[float] = None
    if len(suite) >= 2:
        scores: list[float] = []
        for m in suite:
            if score_cols.get(m.replace("_mean", "")) is None:
                continue
            others = suite - {m}
            if not any(s.replace("_mean", "") in score_cols for s in others):
                continue
            dis = _setwise_dissociability(m, others, score_cols, redundancy_fn)
            # A non-finite score means the estimator could not be computed -- a
            # column that went constant after standardization, for instance.
            # Drop it: `nan > tau` is False, so keeping it would silently count
            # as "not dissociable" and bias Dis_rate downwards.
            if np.isfinite(dis):
                scores.append(dis)
        if scores:
            dis_rate = float(np.mean([s > tau_dis for s in scores]))
            dis_mean = float(np.mean(scores))

    return {
        "metrics": ",".join(sorted(m.replace("_mean", "") for m in suite)),
        "size": len(suite),
        "Ind_mean": round(ind_mean, 3),
        "Dis_rate": round(dis_rate, 3) if dis_rate is not None else None,
        "Dis_mean": round(dis_mean, 3) if dis_mean is not None else None,
    }


def greedy_minimal_suite(
    df_ind: pd.DataFrame,
    score_cols: dict[str, np.ndarray],
    target_props: set[str],
    healthy_pool: list[str],
    lambda_D: float = 1.0,
    lambda_I: float = 0.5,
    metric_to_props: Optional[dict[str, set[str]]] = None,
    verbose: bool = True,
    redundancy_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
) -> tuple[set[str], set[str], set[str], list[dict[str, object]]]:
    """
    Select a minimal metric suite by greedy lexicographic set-cover.
    At each step, among candidates that add at least one new target property,
    selects the one that maximises the pair

        (gain(mu),  lambda_D * Dis(mu, S) + lambda_I * Ind(mu))

    lexicographically: coverage ``gain`` dominates; the soft term only breaks
    ties among equally-covering candidates. Here

    - ``gain``    = number of new target properties added by mu.
    - ``Dis``     = set-wise dissociability ``1 - dCor(mu, joint of S)`` against the
                    current suite S (0 when S is empty).
    - ``Ind``     = pairwise independence score from df_ind.

    Because coverage strictly dominates, no metric is ever added unless it
    advances coverage, for any ``lambda_D`` / ``lambda_I``. This is a greedy
    set-cover heuristic, so it approximates -- not guarantees -- the minimum
    cardinality suite, but it never adds a wholly-redundant metric. Candidates
    are iterated in sorted order; ties resolve to the alphabetically-smallest
    metric name. Stops when all target_props are covered or no remaining
    candidate adds new properties.

    Args:
        df_ind: DataFrame with columns ``metric`` and ``Ind_score``.
        score_cols: Dict mapping short metric name to its standardized score
            column (for set-wise dissociability).
        target_props: Set of property codes that the suite must cover.
        healthy_pool: List of candidate metric column names (full names,
            e.g. ``'COMP_mean'``). Only metrics that add new properties are
            considered at each step.
        lambda_D: Weight on the dissociability tie-break term. Defaults to 1.0.
        lambda_I: Weight on the independence tie-break term. Defaults to 0.5.
        metric_to_props: Dict mapping metric names to property code sets.
            Defaults to ``METRIC_TO_PROPS`` from :mod:`idc.config` when None.
        verbose: If True, prints one line per selection step to stdout.
            Defaults to True.
        redundancy_fn: Redundancy estimator forwarded to the set-wise
            dissociability term. Defaults to ``setwise_dcor``.

    Returns:
        Tuple of (suite, covered, gaps, trace) where:

        - suite   : set of selected metric column names.
        - covered : set of property codes covered by the suite.
        - gaps    : ``target_props - covered`` (unresolved properties).
        - trace   : list of per-step selection dicts with keys
                    ``step``, ``metric``, ``gain``, ``mean_dis_with_S``,
                    ``ind``, ``score``, and ``new_props``.

    Warns:
        UserWarning: When a pooled candidate has no column in ``score_cols``,
            since it is then scored 0.0 on both soft terms by default.
    """
    if metric_to_props is None:
        from idc.config import METRIC_TO_PROPS

        metric_to_props = METRIC_TO_PROPS

    ind_lookup = _build_independence_lookup(df_ind)

    # A candidate with no score column scores Ind = Dis = 0 by default, so it can
    # never win a tie-break. That is demotion by absence, not by measured
    # redundancy -- surface it rather than letting it look like a finding.
    unscored = [m for m in healthy_pool if m.replace("_mean", "") not in score_cols]
    if unscored:
        warnings.warn(
            f"{sorted(unscored)} are in the candidate pool but have no score "
            "column; they are scored 0.0 on Independence and Dissociability and "
            "can only be selected if no scored metric covers the same property.",
            stacklevel=2,
        )

    available: set[str] = set(healthy_pool)
    suite: set[str] = set()
    covered: set[str] = set()
    trace: list[dict[str, object]] = []

    step = 0
    while covered < target_props and available:
        step += 1
        # (metric, gain, ind, dism, soft, new_props)
        candidates: list[tuple[str, int, float, float, float, list[str]]] = []

        for m in sorted(available):
            cand_props = (metric_to_props.get(m, set()) - covered) & target_props
            if not cand_props:
                continue
            gain = len(cand_props)
            ind = ind_lookup.get(m, 0.0)
            dism = _setwise_dissociability(m, suite, score_cols, redundancy_fn)
            soft = lambda_D * dism + lambda_I * ind
            candidates.append((m, gain, ind, dism, soft, sorted(cand_props)))

        if not candidates:
            break

        # Lexicographic selection: coverage gain dominates, soft term breaks ties.
        # max() returns the first maximal element; candidates are in
        # sorted(available) order, so ties resolve to the smallest metric name.
        best, gain, ind, dism, soft, new_props = max(
            candidates, key=lambda c: (c[1], c[4])
        )
        score = gain + soft  # additive display value (selection is lexicographic)

        if verbose:
            print(
                f'  step {step}: -> {best.replace("_mean", "")}  '
                f"(gain={gain}, Dis̄={dism:.2f}, Ind={ind:.2f}, score={score:.2f}, "
                f"+props={new_props})"
            )

        trace.append(
            {
                "step": step,
                "metric": best,
                "gain": gain,
                "mean_dis_with_S": round(dism, 3),
                "ind": round(ind, 3),
                "score": round(score, 3),
                "new_props": ",".join(new_props),
            }
        )

        suite.add(best)
        covered |= metric_to_props.get(best, set()) & target_props
        available.remove(best)

    gaps = target_props - covered
    return suite, covered, gaps, trace
