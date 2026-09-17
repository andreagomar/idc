# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Informativeness axiom (admission gate): a *strictly unary* check that a single
metric carries usable signal, evaluated from that metric's own scores and the
random (RND) baseline alone -- never from other metrics.

Two conditions (the operationalisation of H(mu) > 0):
  C1 variability    : the metric has non-degenerate spread over the real
                      methods (fails as 'collapsed' or 'no_spread').
  C2 discrimination : the metric separates real explanations from RND
                      (fails as 'rnd_leads').

Informativeness deliberately says nothing about how a metric relates to the
*other* metrics in the pool. "Does this metric add information the others
lack?" is complementarity -- that is Dissociability's job (set-wise), not this
gate's. Keeping Informativeness unary is what lets Independence (pairwise) and
Dissociability (set-wise) carve the relational space without overlap.

Note: C2 is currently a binary check that flags only the strongest failure --
RND ranking at or above the best real method. A graded effect-size variant
(e.g. Cohen's d of real vs. RND) is left as a future enhancement.
"""

from typing import Hashable

import pandas as pd

from idc.config import HIGHER_BETTER, LOWER_BETTER, VALID_METRICS


def _check_metric_spread(
    metric: str, df_group: pd.DataFrame, eps: float
) -> tuple[bool, str]:
    """
    Check if a metric has sufficient spread in non-RND values.

    Args:
        metric: Metric column name.
        df_group: DataFrame for a single (D, f) group.
        eps: Minimum spread threshold.

    Returns:
        Tuple of (passed, reason). Reason is 'ok', 'missing', 'collapsed', or
        'no_spread'.
    """
    real = df_group[df_group["method"] != "RND"][metric].dropna()
    # A metric that was never computed in this context carries no signal. Guard
    # explicitly: NaN comparisons are False, so an all-NaN column would pass
    # both spread checks and be reported as informative.
    if len(real) < 2:
        return False, "missing"
    if real.std() < eps:
        return False, "collapsed"
    if (real.max() - real.min()) < eps:
        return False, "no_spread"
    return True, "ok"


def _check_rnd_baseline(metric: str, df_group: pd.DataFrame) -> tuple[bool, str]:
    """
    Check if RND baseline is not dominating.

    Args:
        metric: Metric column name. Must be in VALID_METRICS.
        df_group: DataFrame for a single (D, f) group.

    Returns:
        Tuple of (passed, reason). Reason is 'ok' or 'rnd_leads'.

    Raises:
        ValueError: If metric is not recognized in config.
    """
    if metric not in VALID_METRICS:
        raise ValueError(
            f"Unknown metric '{metric}'. Valid metrics: {sorted(VALID_METRICS)}"
        )

    rnd_rows = df_group[df_group["method"] == "RND"]
    if len(rnd_rows) == 0:
        return True, "ok"

    rnd_val = rnd_rows[metric].iloc[0]
    real_max = df_group[df_group["method"] != "RND"][metric].max()
    real_min = df_group[df_group["method"] != "RND"][metric].min()

    if metric in HIGHER_BETTER and rnd_val >= real_max:
        return False, "rnd_leads"
    if metric in LOWER_BETTER and rnd_val <= real_min:
        return False, "rnd_leads"
    return True, "ok"


def metric_is_informative(
    metric: str,
    df_group: pd.DataFrame,
    th: dict[str, float],
) -> tuple[bool, str]:
    """
    Check whether a metric has meaningful signal within a single (D, f) group.
    This is the *unary* admission gate: it reads only this metric's own column
    and the RND baseline, never any other metric. A metric is degenerate - and
    therefore non-informative - under any of four conditions (C0 availability:
    'missing'; C1 variability: 'collapsed'/'no_spread'; C2 discrimination:
    'rnd_leads'):

    - ``'missing'``    : fewer than two non-NaN values among the real methods,
                         i.e. the metric was not computed in this context.
    - ``'collapsed'``  : std of non-RND values < ``informative_eps``.
    - ``'no_spread'``  : max - min of non-RND values < ``informative_eps``.
    - ``'rnd_leads'``  : the RND value is as good or better than all real
                         methods (direction depends on whether the metric is
                         higher-better or lower-better).

    Args:
        metric: Name of the metric column to evaluate.
        df_group: Subset of the metrics DataFrame for a single (D, f) context.
            Must contain a ``method`` column and the column named by metric.
        th: Thresholds dictionary. Must contain the key ``informative_eps``
            (minimum spread considered non-degenerate).

    Returns:
        Tuple of (is_informative, reason). ``is_informative`` is True when the
        metric passes all checks. ``reason`` is ``'ok'`` when informative,
        otherwise one of ``'missing'``, ``'collapsed'``, ``'no_spread'``, or
        ``'rnd_leads'``.
    """
    eps = th.get("informative_eps", 0.01)

    ok, reason = _check_metric_spread(metric, df_group, eps)
    if not ok:
        return False, reason

    return _check_rnd_baseline(metric, df_group)


def build_informativeness_table(
    df: pd.DataFrame,
    metrics: list[str],
    th: dict[str, float],
) -> pd.DataFrame:
    """
    Build a per-(D, f, metric) informativeness summary table.
    Iterates over every (D, f) group in df and calls
    :func:`metric_is_informative` for each metric in metrics, collecting the
    results into a flat DataFrame.

    Args:
        df: Full metrics DataFrame with columns ``D``, ``f``, ``method``,
            and one column per metric listed in metrics.
        metrics: List of metric column names to evaluate.
        th: Thresholds dictionary forwarded to :func:`metric_is_informative`.
            Must contain the key ``informative_eps``.

    Returns:
        DataFrame with columns ``[D, f, metric, informative, reason]``,
        one row per (D, f) group and metric. Metrics absent from a group's
        columns are silently skipped.
    """
    rows: list[dict[str, Hashable | bool]] = []
    for (D, f), grp in df.groupby(["D", "f"]):
        for metric in metrics:
            if metric not in grp.columns:
                continue
            ok, reason = metric_is_informative(metric, grp, th)
            rows.append(
                {"D": D, "f": f, "metric": metric, "informative": ok, "reason": reason}
            )
    return pd.DataFrame(rows)
