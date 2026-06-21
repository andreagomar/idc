# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Greedy metric suite selection algorithm.
Constructs minimal metric suites that maximize property coverage while
preferring independent and mutually dissociable metrics.

Dependence-measure agnostic
---------------------------
The selector only consumes two summaries: a per-metric independence score
(``df_ind['Ind_score']``) and a per-pair dependence value (``df_pairs['abs_rho']``,
expected in [0, 1] where higher = more dependent). It does not care *how* those
were computed. The headline experiment (NB05) derives both from absolute
Spearman correlation between concatenated method rankings, and reports the
distance-correlation / mutual-information analysis (``compute_metric_independence_l2``,
``compute_metric_dissociability_l2``) as a robustness cross-check. ``example_of_use.py``
instead feeds the distance-correlation values straight in. Both are valid: pick
one measure as canonical for a given run and keep it consistent within that run.
"""

import itertools
from typing import Optional

import numpy as np
import pandas as pd


def _build_pair_lookup(df_pairs: pd.DataFrame) -> dict[tuple[str, str], float]:
    """
    Build lookup dict for metric pair correlations.

    Args:
        df_pairs: DataFrame with columns mA, mB, abs_rho.

    Returns:
        Dict mapping (mA, mB) and (mB, mA) to abs_rho values.
    """
    lookup: dict[tuple[str, str], float] = {}
    for _, r in df_pairs.iterrows():
        lookup[(str(r["mA"]), str(r["mB"]))] = float(r["abs_rho"])
        lookup[(str(r["mB"]), str(r["mA"]))] = float(r["abs_rho"])
    return lookup


def _build_independence_lookup(df_ind: pd.DataFrame) -> dict[str, float]:
    """
    Build lookup dict for metric independence scores.

    Args:
        df_ind: DataFrame with columns metric, Ind_score.

    Returns:
        Dict mapping metric name to Ind_score.
    """
    return dict(zip(df_ind["metric"], df_ind["Ind_score"].astype(float)))


def _compute_dissociability_with_suite(
    metric: str,
    suite: set[str],
    pair_lookup: dict[tuple[str, str], float],
) -> float:
    """
    Compute mean dissociability of a metric against the current suite.

    Args:
        metric: Metric to evaluate.
        suite: Current suite (empty if first step).
        pair_lookup: Lookup dict for correlations.

    Returns:
        Mean dissociability (1 - mean abs_rho) with suite, or 0 if suite empty.
    """
    if not suite:
        return 0.0
    metric_short = metric.replace("_mean", "")
    vals = [
        1.0 - pair_lookup.get((metric_short, s.replace("_mean", "")), 1.0)
        for s in suite
    ]
    return float(np.mean(vals))


def _score_candidate(
    metric: str,
    new_props: list[str],
    suite: set[str],
    ind_lookup: dict[str, float],
    pair_lookup: dict[tuple[str, str], float],
    lambda_D: float,
    lambda_I: float,
) -> float:
    """
    Compute selection score for one candidate metric.

    Args:
        metric: Metric to score.
        new_props: New properties this metric would add.
        suite: Current suite.
        ind_lookup: Independence score lookup.
        pair_lookup: Pair correlation lookup.
        lambda_D: Weight on dissociability term.
        lambda_I: Weight on independence term.

    Returns:
        Combined score.
    """
    gain = len(new_props)
    ind = ind_lookup.get(metric, 0.0)
    dism = _compute_dissociability_with_suite(metric, suite, pair_lookup)
    score = gain + lambda_D * dism + lambda_I * ind
    return score


def evaluate_suite(
    suite: set[str],
    df_ind: pd.DataFrame,
    df_pairs: pd.DataFrame,
    tau_dis: float = 0.5,
) -> dict[str, object]:
    """
    Evaluate a metric suite on Independence (Ind_mean) and Dissociability (Dis_rate).
    Coverage score (Cov_score) is not computed here; pass suite to
    :func:`coverage_score` separately.

    Args:
        suite: Set of metric names (e.g. ``{'COMP_mean', 'GINI_mean', 'SENS_mean'}``).
        df_ind: DataFrame with columns ``metric`` and ``Ind_score``. Each row
            gives the global independence score for one metric.
        df_pairs: DataFrame with columns ``mA``, ``mB``, and ``abs_rho``. Each
            row gives the absolute Spearman correlation between two metrics.
            Metric names here use the short form (without the ``_mean`` suffix).
        tau_dis: A pair of metrics is considered dissociable when their
            ``abs_rho < tau_dis``. Defaults to 0.5.

    Returns:
        Dict with keys:

        - ``metrics``  : comma-separated sorted short metric names.
        - ``size``     : number of metrics in the suite.
        - ``Ind_mean`` : mean Ind_score across suite metrics (float, rounded to 3 dp).
        - ``Dis_rate`` : fraction of metric pairs that are dissociable (float, rounded
                         to 3 dp). None when suite has fewer than two metrics.
    """
    if not suite:
        return {"metrics": "", "size": 0, "Ind_mean": 0.0, "Dis_rate": None}

    short = {m.replace("_mean", "") for m in suite}

    ind_lookup = _build_independence_lookup(df_ind)
    ind_mean = float(np.mean([ind_lookup.get(m, 0.0) for m in suite]))

    if len(short) < 2:
        dis_rate: Optional[float] = None
    else:
        pair_lookup = _build_pair_lookup(df_pairs)
        rels = [
            int(pair_lookup.get((a, b), 1.0) < tau_dis)
            for a, b in itertools.combinations(sorted(short), 2)
        ]
        dis_rate = float(np.mean(rels))

    return {
        "metrics": ",".join(sorted(m.replace("_mean", "") for m in suite)),
        "size": len(suite),
        "Ind_mean": round(ind_mean, 3),
        "Dis_rate": round(dis_rate, 3) if dis_rate is not None else None,
    }


def greedy_minimal_suite(
    df_ind: pd.DataFrame,
    df_pairs: pd.DataFrame,
    target_props: set[str],
    healthy_pool: list[str],
    lambda_D: float = 1.0,
    lambda_I: float = 0.5,
    metric_to_props: Optional[dict[str, set[str]]] = None,
    verbose: bool = True,
) -> tuple[set[str], set[str], set[str], list[dict[str, object]]]:
    """
    Select a minimal metric suite with greedy soft-dissociability weighting (v3).
    At each step, selects the candidate metric from healthy_pool that maximises:

        score(mu) = gain(mu) + lambda_D * mean_Dis(mu, S) + lambda_I * Ind(mu)

    where:

    - ``gain``     = number of new target properties added by mu.
    - ``mean_Dis`` = average ``(1 - |rho(mu, s)|)`` over metrics already in suite S.
    - ``Ind``      = global Ind_score from df_ind.

    Dissociability is a soft weight, not a hard filter, so coverage is always
    maximised first; among equally-covering candidates, the most dissociable wins.
    Candidates are iterated in sorted order to ensure deterministic tie-breaking.
    Stops when all target_props are covered or no remaining candidate adds new
    properties.

    Args:
        df_ind: DataFrame with columns ``metric`` and ``Ind_score``.
        df_pairs: DataFrame with columns ``mA``, ``mB``, and ``abs_rho``.
            Uses short metric names (without the ``_mean`` suffix).
        target_props: Set of property codes that the suite must cover.
        healthy_pool: List of candidate metric column names (full names,
            e.g. ``'COMP_mean'``). Only metrics that add new properties are
            considered at each step.
        lambda_D: Weight on the dissociability term. Defaults to 1.0.
        lambda_I: Weight on the independence term. Defaults to 0.5.
        metric_to_props: Dict mapping metric names to property code sets.
            Defaults to ``METRIC_TO_PROPS`` from :mod:`idc.config` when None.
        verbose: If True, prints one line per selection step to stdout.
            Defaults to True.

    Returns:
        Tuple of (suite, covered, gaps, trace) where:

        - suite   : set of selected metric column names.
        - covered : set of property codes covered by the suite.
        - gaps    : ``target_props - covered`` (unresolved properties).
        - trace   : list of per-step selection dicts with keys
                    ``step``, ``metric``, ``gain``, ``mean_dis_with_S``,
                    ``ind``, ``score``, and ``new_props``.
    """
    if metric_to_props is None:
        from idc.config import METRIC_TO_PROPS

        metric_to_props = METRIC_TO_PROPS

    available: set[str] = set(healthy_pool)
    suite: set[str] = set()
    covered: set[str] = set()
    trace: list[dict[str, object]] = []

    pair_lookup = _build_pair_lookup(df_pairs)
    ind_lookup = _build_independence_lookup(df_ind)

    step = 0
    while covered < target_props and available:
        step += 1
        candidates: list[tuple[float, int, float, float, str, list[str]]] = []

        for m in sorted(available):
            new_props = (metric_to_props.get(m, set()) - covered) & target_props
            if not new_props:
                continue

            gain = len(new_props)
            ind = ind_lookup.get(m, 0.0)
            dism = _compute_dissociability_with_suite(m, suite, pair_lookup)
            score = _score_candidate(
                m, list(new_props), suite, ind_lookup, pair_lookup, lambda_D, lambda_I
            )

            candidates.append((score, gain, dism, ind, m, sorted(new_props)))

        if not candidates:
            break

        candidates.sort(reverse=True)
        score, gain, dism, ind, best, new_props = candidates[0]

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
