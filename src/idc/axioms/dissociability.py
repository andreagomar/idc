# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Dissociability axiom: evaluating metric and method dissociability.
- Level 1 (methods): a pair is dissociable when rank disagreement and MI are high.
- Level 2 (metrics): set-wise, not pairwise -- a metric is dissociable when it is
  not reconstructible from the joint of the others. Two estimators:
  ``setwise_dcor`` (joint dependence; note it decreases when the comparison set
  gains columns unrelated to the target) and ``predictive_redundancy``
  (out-of-sample R^2), which measures reconstructibility directly.
- ``bilateral_dissociability`` applies the condition to both sides of the
  partition a suite induces: irreducibility inside, sufficiency outside.
"""

import dcor
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict


def is_dissociable(
    row: pd.Series,
    mi_median_group: float,
    th: dict[str, float],
) -> dict[str, bool]:
    """
    Check whether a method pair satisfies the dissociability criterion.
    Dissociability is evaluated on two independent signals:

    - Rank disagreement (``RankDis``) above a hard threshold.
    - Mutual information (``MI``) below the group median.

    Full dissociability requires both; partial dissociability requires either.

    Args:
        row: pd.Series from the pairs DataFrame. Must contain the columns
            ``RankDis`` and ``MI``.
        mi_median_group: Median MI value for the current (D, f) group, used
            as the threshold for the MI check.
        th: Thresholds dictionary. Must contain the key ``rankdis_dissoc``
            (minimum RankDis for the rank-disagreement check to pass).

    Returns:
        Dict with keys:

        - ``rd_pass``    : True if ``RankDis > th['rankdis_dissoc']``.
        - ``mi_pass``    : True if ``MI < mi_median_group``.
        - ``Dis_full``   : True if both rd_pass and mi_pass.
        - ``Dis_partial``: True if rd_pass or mi_pass.
    """
    rd_pass = row["RankDis"] > th["rankdis_dissoc"]
    mi_pass = row["MI"] < mi_median_group
    return {
        "rd_pass": rd_pass,
        "mi_pass": mi_pass,
        "Dis_full": rd_pass and mi_pass,
        "Dis_partial": rd_pass or mi_pass,
    }


def dis_matrix(
    D: str,
    f: str,
    df_dis: pd.DataFrame,
    kind: str = "Dis_full",
) -> tuple[np.ndarray, list[str]]:
    """
    Build a binary dissociability matrix for a single (D, f) context.
    Constructs a square integer matrix M where M[i, j] = 1 if the pair
    (methods[i], methods[j]) satisfies the dissociability criterion
    specified by kind, and 0 otherwise. The matrix is symmetric.

    Args:
        D: Dataset identifier matching the ``D`` column in df_dis.
        f: Model identifier matching the ``f`` column in df_dis.
        df_dis: Pairs DataFrame containing at minimum the columns ``D``,
            ``f``, ``mA``, ``mB``, and the column named by kind.
        kind: Column in df_dis to use as the dissociability flag.
            Defaults to ``'Dis_full'``.

    Returns:
        Tuple of (M, methods) where:

        - M       : integer ndarray of shape (n, n) with 0/1 entries.
        - methods : sorted list of method names defining the matrix axes.
    """
    sub = df_dis[(df_dis["D"] == D) & (df_dis["f"] == f)]
    methods = sorted(set(sub["mA"]).union(sub["mB"]))
    M = np.zeros((len(methods), len(methods)), dtype=int)
    for _, r in sub.iterrows():
        i = methods.index(r["mA"])
        j = methods.index(r["mB"])
        v = int(r[kind])
        M[i, j] = v
        M[j, i] = v
    return M, methods


def _compute_pairwise_measures(
    score_matrix: np.ndarray,
    metric_names: list[str],
) -> pd.DataFrame:
    """
    Compute Spearman, dCor, and MI for all metric pairs.

    Args:
        score_matrix: Standardized score matrix.
        metric_names: List of metric names.

    Returns:
        DataFrame with columns [metric_A, metric_B, spearman_rho, spearman_pval,
                                dcor_val, mi_val].
    """
    n_obs, n_metrics = score_matrix.shape
    rows = []
    n_neighbors = max(1, min(3, n_obs - 2))

    for i in range(n_metrics):
        for j in range(i + 1, n_metrics):
            col_i = score_matrix[:, i]
            col_j = score_matrix[:, j]

            spearman_rho, spearman_pval = spearmanr(col_i, col_j)
            dcor_val = dcor.distance_correlation(col_i, col_j)
            mi_val = mutual_info_regression(
                col_i.reshape(-1, 1), col_j, random_state=42, n_neighbors=n_neighbors
            )[0]

            rows.append(
                {
                    "metric_A": metric_names[i],
                    "metric_B": metric_names[j],
                    "spearman_rho": spearman_rho,
                    "spearman_pval": spearman_pval,
                    "dcor_val": dcor_val,
                    "mi_val": mi_val,
                }
            )

    return pd.DataFrame(rows)


def _compute_evidence_strength(
    row: pd.Series,
    mi_median: float,
    tau_dis: float,
) -> tuple[bool, str, bool, bool]:
    """
    Compute evidence strength and dissociability flags for a metric pair.

    Args:
        row: Series with [spearman_rho, dcor_val, mi_val].
        mi_median: Median MI value for flagging below-median pairs.
        tau_dis: Dissociability threshold for dCor.

    Returns:
        Tuple of (redundant, evidence_strength, dissociable, mi_below_median).
    """
    conditions = [
        abs(row["spearman_rho"]) > 0.5,
        row["dcor_val"] > 0.5,
        row["mi_val"] > mi_median,
    ]
    n_conditions = sum(conditions)
    redundant: bool = all(conditions)

    if redundant:
        strength = "strong"
    elif n_conditions == 2:
        strength = "moderate"
    elif n_conditions == 1:
        strength = "weak"
    else:
        strength = "none"

    dissociable: bool = row["dcor_val"] < tau_dis
    mi_below: bool = row["mi_val"] < mi_median

    return redundant, strength, dissociable, mi_below


def compute_metric_pairwise_dependence(
    score_matrix: np.ndarray,
    metric_names: list[str],
    tau_dis: float = 0.5,
) -> pd.DataFrame:
    """
    Compute pairwise dependence measures for all metric pairs.
    For each unique pair (i, j) where i < j, computes Spearman correlation,
    distance correlation, and mutual information. Flags redundant pairs
    where all three measures indicate high dependence, and dissociable pairs
    where distance correlation is below the dissociability threshold.

    Args:
        score_matrix: ndarray of shape (n_obs, n_metrics), standardized.
        metric_names: List of metric names, length n_metrics.
        tau_dis: Dissociability threshold for distance correlation.
                 Pairs with dcor_val < tau_dis are flagged as dissociable.
                 Defaults to 0.5.

    Returns:
        DataFrame with columns:
        [metric_A, metric_B, spearman_rho, spearman_pval, dcor_val, mi_val,
         redundant, evidence_strength, dissociable, mi_below_median]
        Sorted by dcor_val descending.
        Returns empty DataFrame with correct columns if n_obs < 3 or n_metrics < 2.
    """
    n_obs, n_metrics = score_matrix.shape
    if n_obs < 3 or n_metrics < 2:
        return pd.DataFrame(
            columns=[
                "metric_A",
                "metric_B",
                "spearman_rho",
                "spearman_pval",
                "dcor_val",
                "mi_val",
                "redundant",
                "evidence_strength",
                "dissociable",
                "mi_below_median",
            ]
        )

    df_pairs = _compute_pairwise_measures(score_matrix, metric_names)

    if len(df_pairs) == 0:
        df_pairs["redundant"] = pd.Series(dtype=bool)
        df_pairs["evidence_strength"] = pd.Series(dtype=str)
        df_pairs["dissociable"] = pd.Series(dtype=bool)
        df_pairs["mi_below_median"] = pd.Series(dtype=bool)
        return df_pairs

    mi_median = df_pairs["mi_val"].median()

    df_pairs[["redundant", "evidence_strength", "dissociable", "mi_below_median"]] = (
        df_pairs.apply(
            lambda r: pd.Series(_compute_evidence_strength(r, mi_median, tau_dis)),
            axis=1,
        )
    )

    return df_pairs.sort_values("dcor_val", ascending=False).reset_index(drop=True)


def compute_metric_dissociability_l2(
    score_matrix: np.ndarray,
    metric_names: list[str],
    tau_dis: float = 0.5,
) -> dict:
    """
    Compute Level-2 Dissociability summary for metric suites.

    Dissociability is assessed at the pairwise level via distance
    correlation (dcor_val) with an optional threshold tau_dis, and at
    the set level via a global dissociability rate and per-metric
    dissimilarity scores (computed as mean of 1 - dcor_val across
    all pairs containing that metric).

    Args:
        score_matrix: ndarray of shape (n_obs, n_metrics), standardized.
        metric_names: List of metric names, length n_metrics.
        tau_dis: Dissociability threshold. Pairs with dcor_val < tau_dis
                 are flagged as dissociable. Defaults to 0.5.

    Returns:
        Dict with keys:

        - "pair_table": pd.DataFrame
            Full output of compute_metric_pairwise_dependence,
            including "dissociable" and "mi_below_median" columns.

        - "dissociability_rate": float
            Fraction of metric pairs that are dissociable.
            Set to np.nan if there are no pairs.

        - "dissimilarity": pd.DataFrame
            Columns: ["metric", "dissimilarity_score"]
            For each metric, dissimilarity_score = mean(1 - dcor_val)
            across all pairs where the metric appears. Set to np.nan
            if a metric appears in no pairs. Sorted by
            dissimilarity_score descending.
    """
    n_obs, n_metrics = score_matrix.shape
    if n_obs < 3 or n_metrics < 2:
        return {
            "pair_table": pd.DataFrame(
                columns=[
                    "metric_A",
                    "metric_B",
                    "spearman_rho",
                    "spearman_pval",
                    "dcor_val",
                    "mi_val",
                    "redundant",
                    "evidence_strength",
                    "dissociable",
                    "mi_below_median",
                ]
            ),
            "dissociability_rate": np.nan,
            "dissimilarity": pd.DataFrame(columns=["metric", "dissimilarity_score"]),
        }

    df_pairs = compute_metric_pairwise_dependence(score_matrix, metric_names, tau_dis)

    if len(df_pairs) == 0:
        return {
            "pair_table": df_pairs,
            "dissociability_rate": np.nan,
            "dissimilarity": pd.DataFrame(columns=["metric", "dissimilarity_score"]),
        }

    n_pairs = len(df_pairs)
    n_diss = (df_pairs["dissociable"]).sum()
    dissociability_rate = n_diss / n_pairs if n_pairs > 0 else np.nan

    dissimilarity_rows = []
    for metric in metric_names:
        sub = df_pairs[
            (df_pairs["metric_A"] == metric) | (df_pairs["metric_B"] == metric)
        ]
        if len(sub) == 0:
            score = np.nan
        else:
            score = np.clip((1.0 - sub["dcor_val"]).mean(), 0.0, 1.0)
        dissimilarity_rows.append({"metric": metric, "dissimilarity_score": score})

    df_dissimilarity = pd.DataFrame(dissimilarity_rows)
    df_dissimilarity = df_dissimilarity.sort_values(
        "dissimilarity_score", ascending=False, na_position="last"
    ).reset_index(drop=True)

    return {
        "pair_table": df_pairs,
        "dissociability_rate": dissociability_rate,
        "dissimilarity": df_dissimilarity,
    }


# ── Set-wise Dissociability (the requisite) ───────────────────────────────────
#
# Independence is *pairwise*: ind_score(mu) = 1 - max_j dCor(mu, mu_j) — "does any
# single other metric duplicate me?". Dissociability is *set-wise*:
# dis_score(mu) = 1 - dCor(mu, P \ {mu}) — "am I reconstructible from the *joint*
# of all the others?". A metric can be pairwise-independent of every other metric
# individually yet be a near-combination of several of them together (the
# multicollinearity case): independent but NOT dissociable. Measuring
# dissociability set-wise is what breaks the Independence => Dissociability
# hierarchy that holds in the pairwise regime, making the two requisites
# logically distinct among informative metrics.


def setwise_dcor(col: np.ndarray, rest: np.ndarray) -> float:
    """
    Distance correlation between one metric column and the *joint* of the rest.

    Args:
        col: 1-D array of shape (n_obs,) for the target metric.
        rest: 2-D array of shape (n_obs, k) stacking all other metric columns.
            ``k`` may be 0, in which case there is nothing to be redundant with.

    Returns:
        Distance correlation in [0, 1]. Returns 0.0 when ``rest`` has no columns.
        High values mean the metric is reconstructible from the others
        (redundant); low values mean it carries information the set lacks.
    """
    col = np.asarray(col, dtype=float)
    rest = np.asarray(rest, dtype=float)
    if rest.ndim == 1:
        rest = rest.reshape(-1, 1)
    if rest.shape[1] == 0:
        return 0.0
    return float(dcor.distance_correlation(col.reshape(-1, 1), rest))


def compute_setwise_dissociability(
    score_matrix: np.ndarray,
    metric_names: list[str],
    tau_dis: float = 0.5,
) -> pd.DataFrame:
    """
    Set-wise Dissociability per metric: ``dis_score(mu) = 1 - dCor(mu, rest)``.

    For each metric, measures the multivariate distance correlation between its
    score column and the joint of all other metric columns. A metric is flagged
    dissociable when ``dis_score > tau_dis`` (low redundancy with the set).

    Unlike :func:`compute_metric_pairwise_dependence` (which inspects pairs),
    this captures redundancy that is only visible against the whole set, so it
    is the operationalisation of the Dissociability *requisite* — distinct from
    the pairwise Independence requisite.

    Args:
        score_matrix: ndarray of shape (n_obs, n_metrics), standardized.
        metric_names: List of metric names, length n_metrics.
        tau_dis: Dissociability threshold on ``dis_score``. Defaults to 0.5.

    Returns:
        DataFrame with columns [metric, dis_score, is_dissociable,
        dcor_with_rest], sorted by dis_score descending. Returns an empty
        DataFrame with those columns if n_obs < 3 or n_metrics < 2.
    """
    cols = ["metric", "dis_score", "is_dissociable", "dcor_with_rest"]
    n_obs, n_metrics = score_matrix.shape
    if n_obs < 3 or n_metrics < 2:
        return pd.DataFrame(columns=cols)

    rows = []
    for i in range(n_metrics):
        col_i = score_matrix[:, i]
        rest = np.delete(score_matrix, i, axis=1)
        dcor_rest = setwise_dcor(col_i, rest)
        dis_score = float(np.clip(1.0 - dcor_rest, 0.0, 1.0))
        rows.append(
            {
                "metric": metric_names[i],
                "dis_score": dis_score,
                "is_dissociable": bool(dis_score > tau_dis),
                "dcor_with_rest": dcor_rest,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("dis_score", ascending=False)
        .reset_index(drop=True)
    )


# ── Predictive redundancy (bilateral Dissociability) ─────────────────────────
#
# Multivariate dCor answers "how dependent is mu on the joint distribution of
# T?", which is NOT the same question as "is mu reconstructible from T?". It is
# also diluted by irrelevant dimensions: appending columns unrelated to mu makes
# the pairwise distances in T noise-dominated, so dCor(mu, T) *decreases*. In the
# published run COMP has dCor 0.906 with SENS, yet dCor 0.721 against a set that
# contains SENS -- it scores as more dissociable from the group than from a member
# of that group. That is a false negative on redundancy. (0.906 is also COMP's
# Spearman correlation with INFD, but that is a different pair under a different
# estimator: COMP-INFD scores dCor 0.44. See NB07 section 3.)
#
# Reconstructibility is a regression question, so estimate it by regression:
#
#     rho(mu | T) = out-of-sample R^2 of a non-parametric model predicting mu
#                   from T.
#
# A tree ensemble ignores irrelevant columns, so rho does not dilute. The same
# quantity expresses both halves of Dissociability, on complementary sets:
#
#     mu in S      : rho(mu | S \ {mu}) low   -> irreducible, keep it
#     mu not in S  : rho(mu | S)        high  -> reconstructible, safe to drop


def predictive_redundancy(
    col: np.ndarray,
    rest: np.ndarray,
    seed: int = 0,
    n_estimators: int = 200,
    loo_max_n: int = 30,
) -> float:
    """
    Reconstructibility of one metric from a set of others: ``rho(mu | T)``.

    Fits a random forest predicting ``col`` from ``rest`` under cross-validation
    and returns the out-of-sample coefficient of determination over the pooled
    held-out predictions.

    Leave-one-out is used while ``n_obs <= loo_max_n`` -- the regime this
    framework operates in, where every observation counts -- and 5-fold beyond
    it, since LOO costs one model fit per observation.

    Args:
        col: 1-D array of shape (n_obs,) for the target metric.
        rest: 2-D array of shape (n_obs, k) stacking the predictor metrics.
            ``k`` may be 0, in which case there is nothing to reconstruct from.
        seed: Random state for the forest. Defaults to 0.
        n_estimators: Trees in the forest. Defaults to 200.
        loo_max_n: Largest sample size still scored with leave-one-out; above
            it, 5-fold is used. Defaults to 30.

    Returns:
        Reconstructibility in [0, 1]; 0.0 when ``rest`` has no columns or fewer
        than three observations are available. High = the set already carries
        this metric's signal (redundant); low = it carries signal the set lacks.
        Negative out-of-sample R^2 (worse than predicting the mean) clips to 0.
    """
    col = np.asarray(col, dtype=float)
    rest = np.asarray(rest, dtype=float)
    if rest.ndim == 1:
        rest = rest.reshape(-1, 1)
    if rest.shape[1] == 0 or len(col) < 3:
        return 0.0
    # Single-threaded on purpose: n is tiny in this framework's regime, so
    # joblib worker startup costs more than the fits it parallelises.
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=seed)
    cv = (
        LeaveOneOut()
        if len(col) <= loo_max_n
        else KFold(n_splits=5, shuffle=True, random_state=seed)
    )
    preds = cross_val_predict(model, rest, col, cv=cv)
    return float(np.clip(r2_score(col, preds), 0.0, 1.0))


def bilateral_dissociability(
    score_matrix: np.ndarray,
    metric_names: list[str],
    suite: set[str],
    tau: float = 0.5,
    seed: int = 0,
    n_estimators: int = 200,
) -> pd.DataFrame:
    """
    Evaluate both halves of Dissociability for a candidate suite.

    For every metric in the pool, computes ``rho`` against the relevant
    comparison set and flags whether it satisfies its side of the condition:

    - suite members are compared against the rest of the suite and pass when
      ``rho < tau`` (irreducible: they add something the suite lacks);
    - discarded metrics are compared against the whole suite and pass when
      ``rho > tau`` (sufficient: the suite reconstructs them, so dropping them
      loses nothing).

    Args:
        score_matrix: ndarray of shape (n_obs, n_metrics), standardized.
        metric_names: Full metric names (e.g. ``"AOPC_mean"``), length n_metrics.
        suite: Selected metric names. Entries absent from ``metric_names`` are
            ignored.
        tau: Shared threshold for both sides. Defaults to 0.5.
        seed: Forwarded to :func:`predictive_redundancy`. Defaults to 0.
        n_estimators: Forwarded to :func:`predictive_redundancy`. Defaults to 200.

    Returns:
        DataFrame with columns [metric, side, compared_against, rho, passes],
        where ``side`` is ``'in_suite'`` or ``'discarded'``. Suite members are
        listed first, each block sorted by ``rho``.
    """
    idx = {name: i for i, name in enumerate(metric_names)}
    in_suite = [m for m in metric_names if m in suite]
    discarded = [m for m in metric_names if m not in suite]

    rows = []
    for metric in metric_names:
        member = metric in suite
        against = [m for m in in_suite if m != metric]
        if not against:
            continue
        rest = score_matrix[:, [idx[m] for m in against]]
        rho = predictive_redundancy(
            score_matrix[:, idx[metric]], rest, seed=seed, n_estimators=n_estimators
        )
        rows.append(
            {
                "metric": metric,
                "side": "in_suite" if member else "discarded",
                "compared_against": ",".join(
                    m.replace("_mean", "") for m in sorted(against)
                ),
                "rho": round(rho, 3),
                "passes": bool(rho < tau) if member else bool(rho > tau),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["_order"] = (df["side"] != "in_suite").astype(int)
    return (
        df.sort_values(["_order", "rho"]).drop(columns="_order").reset_index(drop=True)
    )


def score_cols_from_matrix(
    score_matrix: np.ndarray,
    metric_names: list[str],
) -> dict[str, np.ndarray]:
    """
    Build the short-name -> column lookup the greedy selector consumes for
    set-wise dissociability.

    Args:
        score_matrix: ndarray of shape (n_obs, n_metrics), standardized.
        metric_names: Full metric names (e.g. ``"AOPC_mean"``), length n_metrics.

    Returns:
        Dict mapping each short metric name (``"_mean"`` stripped) to its 1-D
        standardized column.
    """
    return {
        name.replace("_mean", ""): score_matrix[:, i]
        for i, name in enumerate(metric_names)
    }
