# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

import itertools
from typing import Optional

import numpy as np
import pandas as pd


def coverage(suite: set[str], metric_to_props: dict[str, set[str]]) -> set[str]:
    """Union of properties covered by all metrics in suite."""
    covered: set[str] = set()
    for m in suite:
        covered |= metric_to_props.get(m, set())
    return covered


def coverage_score(
    suite: set[str],
    metric_to_props: dict[str, set[str]],
    properties_measured: set[str],
) -> float:
    """|covered ∩ properties_measured| / |properties_measured|."""
    cov = coverage(suite, metric_to_props) & properties_measured
    return len(cov) / len(properties_measured) if properties_measured else 0.0


def evaluate_suite(
    suite: set[str],
    df_ind: pd.DataFrame,
    df_pairs: pd.DataFrame,
    tau_dis: float = 0.5,
) -> dict[str, object]:
    """Evaluate a metric suite on Ind_mean and Dis_rate.

    suite: set of metric names (e.g. {'COMP_mean', 'GINI_mean', 'SENS_mean'}).
    df_ind: DataFrame with columns [metric, Ind_score].
    df_pairs: DataFrame with columns [mA, mB, abs_rho].
    tau_dis: threshold for |rho| < tau_dis to be considered dissociable.

    Cov_score is not computed here — pass suite to coverage_score() separately.
    """
    if not suite:
        return {'metrics': '', 'size': 0, 'Ind_mean': 0.0, 'Dis_rate': None}

    short = {m.replace('_mean', '') for m in suite}

    ind_idx: dict[str, float] = dict(zip(df_ind['metric'], df_ind['Ind_score'].astype(float)))
    ind_mean = float(np.mean([ind_idx.get(m, 0.0) for m in suite]))

    if len(short) < 2:
        dis_rate: Optional[float] = None
    else:
        pair_lookup: dict[tuple[str, str], float] = {}
        for _, r in df_pairs.iterrows():
            pair_lookup[(str(r['mA']), str(r['mB']))] = float(r['abs_rho'])
            pair_lookup[(str(r['mB']), str(r['mA']))] = float(r['abs_rho'])
        rels = [
            int(pair_lookup.get((a, b), 1.0) < tau_dis)
            for a, b in itertools.combinations(sorted(short), 2)
        ]
        dis_rate = float(np.mean(rels))

    return {
        'metrics': ','.join(sorted(m.replace('_mean', '') for m in suite)),
        'size': len(suite),
        'Ind_mean': round(ind_mean, 3),
        'Dis_rate': round(dis_rate, 3) if dis_rate is not None else None,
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
    """Greedy minimal metric suite (v3 — soft dissociability weighting).

    Selects metrics from healthy_pool that together maximise coverage of target_props
    while preferring dissociable and independent metrics.

    Score at each step:
        score(μ) = gain(μ) + λ_D · mean_Dis(μ, S) + λ_I · Ind(μ)

    where:
        gain     = |new properties added by μ|
        mean_Dis = average (1 - |rho(μ, s)|) over all s already in suite
        Ind      = global Ind_score from df_ind

    Dissociability is a soft weight, not a hard filter, so coverage is always
    maximised first; among equally-covering candidates, the most dissociable wins.
    Candidates are iterated in sorted order to make the result deterministic.

    Returns (suite, covered, gaps, trace):
        suite   — selected metrics (set of full column names like 'COMP_mean')
        covered — properties covered by the suite
        gaps    — target_props - covered (unresolved properties)
        trace   — list of selection dicts per step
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
        rho_lookup[(str(r['mA']), str(r['mB']))] = float(r['abs_rho'])
        rho_lookup[(str(r['mB']), str(r['mA']))] = float(r['abs_rho'])

    ind_lookup: dict[str, float] = dict(zip(df_ind['metric'], df_ind['Ind_score'].astype(float)))

    def _mean_dis(m: str) -> float:
        if not suite:
            return 0.0
        m_s = m.replace('_mean', '')
        vals = [1.0 - rho_lookup.get((m_s, s.replace('_mean', '')), 1.0) for s in suite]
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
                f'  step {step}: → {best.replace("_mean", "")}  '
                f'(gain={gain}, Dis̄={dism:.2f}, Ind={ind:.2f}, score={score:.2f}, '
                f'+props={new_props})'
            )
        trace.append({
            'step': step,
            'metric': best,
            'gain': gain,
            'mean_dis_with_S': round(dism, 3),
            'ind': round(ind, 3),
            'score': round(score, 3),
            'new_props': ','.join(new_props),
        })
        suite.add(best)
        covered |= metric_to_props.get(best, set()) & target_props
        available.remove(best)

    gaps = target_props - covered
    return suite, covered, gaps, trace
