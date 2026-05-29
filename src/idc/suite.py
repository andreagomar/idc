# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Metric suite evaluation and selection utilities.
Provides functions to evaluate a fixed set of metrics against the
Independence (Ind) and Dissociability (Dis) criteria, and a greedy
algorithm that constructs the minimal metric suite maximising property
coverage while preferring independent and mutually dissociable metrics.
"""

import itertools
from typing import Optional

import numpy as np
import pandas as pd


def coverage(suite: set[str], metric_to_props: dict[str, set[str]]) -> set[str]:
    """
    Compute the union of XAI properties covered by all metrics in the suite.

    Args:
        suite: Set of metric column names (e.g. ``{'COMP_mean', 'GINI_mean'}``).
        metric_to_props: Dict mapping each metric name to the set of property
            codes it measures (see ``METRIC_TO_PROPS`` in :mod:`idc.config`).

    Returns:
        Set of property codes covered by at least one metric in suite.
        Returns an empty set when suite is empty or no metric maps to any
        property.
    """
    covered: set[str] = set()
    for m in suite:
        covered |= metric_to_props.get(m, set())
    return covered


def coverage_score(
    suite: set[str],
    metric_to_props: dict[str, set[str]],
    properties_measured: set[str],
) -> float:
    """
    Compute the fraction of target properties covered by the suite.
    Only counts properties that are in properties_measured (i.e. properties
    that are reachable by any metric). Properties outside that set are ignored.

    Args:
        suite: Set of metric column names.
        metric_to_props: Dict mapping each metric name to its property codes.
        properties_measured: Reference set of measurable property codes.
            Typically ``PROPERTIES_MEASURED`` from :mod:`idc.config`.

    Returns:
        Float in [0, 1]: ``|covered ∩ properties_measured| / |properties_measured|``.
        Returns 0.0 when properties_measured is empty.
    """
    cov = coverage(suite, metric_to_props) & properties_measured
    return len(cov) / len(properties_measured) if properties_measured else 0.0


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

    ind_idx: dict[str, float] = dict(
        zip(df_ind["metric"], df_ind["Ind_score"].astype(float))
    )
    ind_mean = float(np.mean([ind_idx.get(m, 0.0) for m in suite]))

    if len(short) < 2:
        dis_rate: Optional[float] = None
    else:
        pair_lookup: dict[tuple[str, str], float] = {}
        for _, r in df_pairs.iterrows():
            pair_lookup[(str(r["mA"]), str(r["mB"]))] = float(r["abs_rho"])
            pair_lookup[(str(r["mB"]), str(r["mA"]))] = float(r["abs_rho"])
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

    rho_lookup: dict[tuple[str, str], float] = {}
    for _, r in df_pairs.iterrows():
        rho_lookup[(str(r["mA"]), str(r["mB"]))] = float(r["abs_rho"])
        rho_lookup[(str(r["mB"]), str(r["mA"]))] = float(r["abs_rho"])

    ind_lookup: dict[str, float] = dict(
        zip(df_ind["metric"], df_ind["Ind_score"].astype(float))
    )

    def _mean_dis(m: str) -> float:
        if not suite:
            return 0.0
        m_s = m.replace("_mean", "")
        vals = [1.0 - rho_lookup.get((m_s, s.replace("_mean", "")), 1.0) for s in suite]
        return float(np.mean(vals))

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
            dism = _mean_dis(m)
            score = gain + lambda_D * dism + lambda_I * ind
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
