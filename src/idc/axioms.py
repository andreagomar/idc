# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def compute_aopc_adjusted(df: pd.DataFrame, rnd_key: str = 'RND') -> pd.DataFrame:
    """Add AOPC_adj = AOPC_mean - AOPC_mean(RND) per (D, f) group.

    Subtracting the RND baseline removes dataset-level prediction-drop bias
    unrelated to attribution quality (Samek 2017).
    Returns df with a new 'AOPC_adj' column.
    """
    rnd_aopc = (
        df[df['method'] == rnd_key]
        .set_index(['D', 'f'])['AOPC_mean']
        .to_dict()
    )
    df = df.copy()
    df['AOPC_adj'] = df.apply(
        lambda r: r['AOPC_mean'] - rnd_aopc.get((r['D'], r['f']), 0.0), axis=1
    )
    return df


def metric_is_informative(
    metric: str,
    df_group: pd.DataFrame,
    th: Dict,
) -> Tuple[bool, str]:
    """Check whether a metric has meaningful signal in a (D, f) group.

    A metric is degenerate if:
    - std of non-RND values < informative_eps  ('collapsed')
    - max - min of non-RND values < informative_eps  ('no_spread')
    - RND value is as good or better than all real methods  ('rnd_leads')

    Returns (is_informative, reason). reason='ok' when informative.
    """
    eps = th.get('informative_eps', 0.01)
    higher_better = {'AOPC_adj', 'AOPC_mean', 'SENS_mean', 'STAB_mean', 'GINI_mean'}
    lower_better = {'INFD_mean', 'LIPS_mean', 'COMP_mean', 'SUFF_mean'}

    real = df_group[df_group['method'] != 'RND'][metric]
    if real.std() < eps:
        return False, 'collapsed'
    if (real.max() - real.min()) < eps:
        return False, 'no_spread'
    rnd_rows = df_group[df_group['method'] == 'RND']
    if len(rnd_rows) > 0:
        rnd_val = rnd_rows[metric].iloc[0]
        if metric in higher_better and rnd_val >= real.max():
            return False, 'rnd_leads'
        if metric in lower_better and rnd_val <= real.min():
            return False, 'rnd_leads'
    return True, 'ok'


def build_informativeness_table(
    df: pd.DataFrame,
    metrics: List[str],
    th: Dict,
) -> pd.DataFrame:
    """Return a DataFrame with columns [D, f, metric, informative, reason]
    for each (D, f) group and each metric in metrics.
    """
    rows = []
    for (D, f), grp in df.groupby(['D', 'f']):
        for metric in metrics:
            if metric not in grp.columns:
                continue
            ok, reason = metric_is_informative(metric, grp, th)
            rows.append({'D': D, 'f': f, 'metric': metric, 'informative': ok, 'reason': reason})
    return pd.DataFrame(rows)


def is_independent(
    row: pd.Series,
    df_group: pd.DataFrame,
    eval_metrics: List[str],
    lower_better: List[str],
    eps: float = 0.01,
) -> List[str]:
    """Return the list of metrics where this method beats the P75 (or P25 for lower-better)
    percentile computed over non-RND methods, excluding degenerate metrics.

    A method is considered independent (Ind) when it triggers >= threshold metrics
    (threshold is checked externally against the returned list length).
    """
    D_, f_ = row['D'], row['f']
    triggers = []
    for metric in eval_metrics:
        if metric not in df_group.columns:
            continue
        vals = df_group[df_group['method'] != 'RND'][metric].values
        if len(vals) < 2:
            continue
        spread = vals.max() - vals.min()
        if spread < eps:
            continue
        is_lower = metric in lower_better
        threshold = np.percentile(vals, 25) if is_lower else np.percentile(vals, 75)
        passes = (row[metric] < threshold) if is_lower else (row[metric] > threshold)
        if passes:
            triggers.append(metric)
    return triggers


def is_dissociable(
    row: pd.Series,
    mi_median_group: float,
    th: Dict,
) -> Dict[str, bool]:
    """Check whether this pair (row from df_pairs) satisfies dissociability.

    Returns dict with keys: rd_pass, mi_pass, Dis_full, Dis_partial.
    """
    rd_pass = row['RankDis'] > th['rankdis_dissoc']
    mi_pass = row['MI'] < mi_median_group
    return {
        'rd_pass': rd_pass,
        'mi_pass': mi_pass,
        'Dis_full': rd_pass and mi_pass,
        'Dis_partial': rd_pass or mi_pass,
    }


def metric_satisfied(
    row: pd.Series,
    metric: str,
    df_group: pd.DataFrame,
    th: Dict,
) -> bool:
    """Return True if this method satisfies the coverage threshold for metric.

    Absolute thresholds for AOPC_adj, GINI_mean, STAB_mean.
    Relative (P50 within group) for INFD_mean, SUFF_mean, COMP_mean, SENS_mean, LIPS_mean.
    Returns False if the INFORMATIVE flag is False for this (D, f, metric).
    """
    higher_better = {'AOPC_adj', 'AOPC_mean', 'SENS_mean', 'STAB_mean', 'GINI_mean'}
    lower_better = {'INFD_mean', 'LIPS_mean', 'COMP_mean', 'SUFF_mean'}

    if metric == 'AOPC_mean':
        return float(row.get('AOPC_adj', 0.0)) > th['aopc_adj_min']
    if metric == 'GINI_mean':
        return float(row['GINI_mean']) > th['gini_min']
    if metric == 'STAB_mean':
        return float(row['STAB_mean']) > th['stability_min']
    if metric in ('INFD_mean', 'SUFF_mean', 'COMP_mean'):
        p50 = df_group[metric].median()
        return float(row[metric]) < p50
    if metric == 'SENS_mean':
        return float(row['SENS_mean']) > df_group['SENS_mean'].median()
    if metric == 'LIPS_mean':
        return float(row['LIPS_mean']) < df_group['LIPS_mean'].median()
    return False


def compute_coverage(
    df: pd.DataFrame,
    df_dis: pd.DataFrame,
    families: Dict[str, List[str]],
    th: Dict,
) -> pd.DataFrame:
    """Compute per-(D, f, method) family coverage and global coverage.

    For each method and each metric family, counts how many family metrics are
    satisfied and whether that count meets cov_family_min_pass.
    Global coverage: satisfied by >= cov_global_min_fams families.

    Returns a DataFrame with one row per (D, f, method) and columns:
    <family>_count, <family>_covers, Cov_n_families, Cov_global.
    """
    rows = []
    for (D, f), grp in df.groupby(['D', 'f']):
        for _, row in grp.iterrows():
            rec = {'D': D, 'f': f, 'method': row['method']}
            for fam_name, metrics in families.items():
                sat = sum(metric_satisfied(row, m, grp, th) for m in metrics)
                rec[f'{fam_name}_count'] = sat
                rec[f'{fam_name}_covers'] = sat >= min(th['cov_family_min_pass'], len(metrics))
            fam_passes = sum(rec[f'{fam}_covers'] for fam in families)
            rec['Cov_n_families'] = fam_passes
            rec['Cov_global'] = fam_passes >= th['cov_global_min_fams']
            rows.append(rec)
    return pd.DataFrame(rows)


def dis_matrix(
    D: str,
    f: str,
    df_dis: pd.DataFrame,
    kind: str = 'Dis_full',
) -> Tuple[np.ndarray, List[str]]:
    """Build a binary dissociability matrix for a single (D, f) context.

    Returns (M, methods) where M[i,j]=1 if pair (methods[i], methods[j]) satisfies kind.
    """
    sub = df_dis[(df_dis['D'] == D) & (df_dis['f'] == f)]
    methods = sorted(set(sub['mA']).union(sub['mB']))
    M = np.zeros((len(methods), len(methods)), dtype=int)
    for _, r in sub.iterrows():
        i = methods.index(r['mA'])
        j = methods.index(r['mB'])
        v = int(r[kind])
        M[i, j] = v
        M[j, i] = v
    return M, methods
