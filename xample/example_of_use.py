# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Example: Using the Greedy Algorithm for Metric Suite Selection

Demonstrates the IDC framework end-to-end on mock metric scores:

  1. User provides metric scores (here: a mock score matrix).
  2. Compute Level-2 axiom scores:
       - Independence  : pairwise ``1 - max_j dCor(mu, mu_j)``.
       - Dissociability: set-wise ``1 - dCor(mu, rest)``.
  3. Greedy: select the minimal metric suite covering all measurable referents.
  4. Check both sides of Dissociability on the partition the suite induces:
     retained metrics must be irreducible, discarded ones must be recoverable.
  5. Output: recommended suite + a two-panel Independence / Dissociability view.

KEY INSIGHT
  The greedy selects METRICS (for evaluation), not METHODS (for explanation).
  Every metric maps to a *referent* (FAITH, PARS, ROB). Coverage needs one metric
  per referent, so healthy-but-redundant metrics (several faithfulness metrics)
  are demoted -- the suite keeps one per referent.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from idc.axioms import (
    bilateral_dissociability,
    compute_metric_independence_l2,
    compute_setwise_dissociability,
    coverage,
    coverage_score,
    evaluate_suite,
    greedy_minimal_suite,
)
from idc.axioms.dissociability import score_cols_from_matrix
from idc.config import METRIC_TO_PROPS, PROPERTIES_MEASURED

# Metrics available in the demonstration pool, grouped by referent.
#   FAITH: AOPC, INFD, COMP, CA, CC   PARS: GINI   ROB: SENS, LIPS, STAB
METRIC_NAMES = [
    "AOPC_mean",
    "INFD_mean",
    "COMP_mean",
    "SENS_mean",
    "LIPS_mean",
    "STAB_mean",
    "GINI_mean",
    "CA_mean",
    "CC_mean",
]


def create_mock_metrics_results(n_instances: int = 150, seed: int = 42) -> pd.DataFrame:
    """
    Create standardized mock metric scores with a realistic redundancy structure:
    a correlated faithfulness cluster, a correlated robustness cluster, and a few
    near-independent metrics. In real use these columns are the per-instance
    metric scores computed on your XAI attributions.
    """
    rng = np.random.RandomState(seed)
    n = len(METRIC_NAMES)
    m = np.zeros((n_instances, n))

    # Faithfulness cluster (FAITH): AOPC, INFD, COMP -- highly correlated
    ff = rng.normal(0.75, 0.15, n_instances)
    m[:, 0] = ff
    m[:, 1] = ff + rng.normal(0, 0.08, n_instances)
    m[:, 2] = ff + rng.normal(0, 0.08, n_instances)

    # Robustness cluster (ROB): SENS, LIPS, STAB -- highly correlated
    rb = rng.normal(0.70, 0.20, n_instances)
    m[:, 3] = rb
    m[:, 4] = rb + rng.normal(0, 0.10, n_instances)
    m[:, 5] = rb + rng.normal(0, 0.10, n_instances)

    # Near-independent metrics: GINI (PARS), CA and CC (FAITH facets)
    m[:, 6] = rng.uniform(0, 1, n_instances)  # GINI
    m[:, 7] = rng.uniform(0.3, 0.9, n_instances)  # CA
    m[:, 8] = rng.uniform(0.0, 0.5, n_instances)  # CC

    # Standardize (Level-2 analysis expects zero-mean/unit-variance columns).
    m = (m - m.mean(axis=0)) / (m.std(axis=0) + 1e-8)
    return pd.DataFrame(m, columns=METRIC_NAMES)


def compute_axiom_scores(
    metrics_df: pd.DataFrame,
    tau_ind: float = 0.5,
    tau_dis: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """
    Bridge from raw metric scores to greedy inputs (choice A: fully dCor).

    Returns:
        df_ind    : DataFrame[metric, Ind_score] with pairwise dCor independence.
        score_cols: dict short-name -> standardized column, for set-wise
                    dissociability inside the greedy.
    """
    print("\n" + "=" * 70)
    print("STEP 1: COMPUTE LEVEL-2 AXIOM SCORES (dCor)")
    print("=" * 70)

    score_matrix = metrics_df.values
    metric_names = metrics_df.columns.tolist()

    df_ind = compute_metric_independence_l2(
        score_matrix, metric_names, tau_ind=tau_ind
    )[["metric", "ind_score"]].rename(columns={"ind_score": "Ind_score"})
    print("\n1a. Independence (pairwise 1 - max dCor):")
    for _, r in df_ind.sort_values("Ind_score", ascending=False).head(3).iterrows():
        print(f"      {r['metric']:12s}  Ind_score={r['Ind_score']:.3f}")

    df_dis = compute_setwise_dissociability(score_matrix, metric_names, tau_dis=tau_dis)
    print("\n1b. Dissociability (set-wise 1 - dCor(mu, rest)):")
    for _, r in df_dis.head(3).iterrows():
        print(f"      {r['metric']:12s}  dis_score={r['dis_score']:.3f}")

    score_cols = score_cols_from_matrix(score_matrix, metric_names)
    return df_ind, score_cols


def run_greedy_selection(
    df_ind: pd.DataFrame,
    score_cols: dict[str, np.ndarray],
    healthy_pool: list[str],
    lambda_D: float = 1.0,
    lambda_I: float = 0.5,
) -> tuple[set[str], set[str], set[str], list[dict]]:
    """Run the greedy to select the minimal metric suite."""
    print("\n" + "=" * 70)
    print("STEP 2: GREEDY METRIC SUITE SELECTION")
    print("=" * 70)
    print(
        f"\n  lambda_D (dissociability) = {lambda_D}  |  lambda_I (independence) = {lambda_I}"
    )
    print(f"  Target referents: {sorted(PROPERTIES_MEASURED)}\n")

    suite, covered, gaps, trace = greedy_minimal_suite(
        df_ind=df_ind,
        score_cols=score_cols,
        target_props=PROPERTIES_MEASURED,
        healthy_pool=healthy_pool,
        lambda_D=lambda_D,
        lambda_I=lambda_I,
        metric_to_props=METRIC_TO_PROPS,
        verbose=True,
    )

    print("\n" + "-" * 70)
    print(f"RESULT: minimal suite of {len(suite)} metrics")
    print(f"  Suite:    {{{', '.join(m.replace('_mean', '') for m in sorted(suite))}}}")
    print(f"  Coverage: {len(covered)}/{len(PROPERTIES_MEASURED)} referents")
    if gaps:
        print(f"  Gaps:     {gaps}")
    print("-" * 70)
    return suite, covered, gaps, trace


def evaluate_selected_suite(
    suite: set[str],
    df_ind: pd.DataFrame,
    score_cols: dict[str, np.ndarray],
) -> dict:
    """Report Ind_mean / Dis_rate for the selected suite."""
    print("\n" + "=" * 70)
    print("STEP 3: SUITE QUALITY EVALUATION")
    print("=" * 70)

    ev = evaluate_suite(suite, df_ind, score_cols, tau_dis=0.5)
    print(f"\n  Metrics:  {ev['metrics']}")
    print(f"  Size:     {ev['size']}")
    print(f"  Ind_mean: {ev['Ind_mean']:.3f}")
    if ev["Dis_rate"] is not None:
        print(f"  Dis_rate: {ev['Dis_rate']:.3f}")
    cov = coverage(suite, METRIC_TO_PROPS) & PROPERTIES_MEASURED
    print(
        f"  Cov_score: {coverage_score(suite, METRIC_TO_PROPS, PROPERTIES_MEASURED):.2f} "
        f"({sorted(cov)})"
    )
    return ev


def check_bilateral_dissociability(
    metrics_df: pd.DataFrame,
    suite: set[str],
) -> pd.DataFrame:
    """
    Both halves of Dissociability on the partition the suite induces.

    Coverage only checks that the suite spans the referents, which is a claim
    about the user-supplied mapping. This checks the *informational* side: that
    nothing kept is redundant, and that nothing dropped carried signal the suite
    cannot reproduce.
    """
    print("\n" + "=" * 70)
    print("STEP 4: BILATERAL DISSOCIABILITY (irreducibility + sufficiency)")
    print("=" * 70)
    print("\n  in_suite  : rho low  -> adds signal the rest of the suite lacks")
    print("  discarded : rho high -> the suite reconstructs it, safe to drop\n")

    table = bilateral_dissociability(
        metrics_df.values, metrics_df.columns.tolist(), suite
    )
    table["metric"] = table["metric"].str.replace("_mean", "", regex=False)
    print(table.to_string(index=False))

    failed = table[~table["passes"]]
    if len(failed):
        print(
            f"\n  {len(failed)} metric(s) fail their side of the condition: "
            f"{', '.join(failed['metric'])}"
        )
    else:
        print("\n  Suite is irreducible and sufficient for the discarded pool.")
    return table


def visualize_results(
    metrics_df: pd.DataFrame,
    df_ind: pd.DataFrame,
    suite: set[str],
) -> None:
    """Two panels: per-metric Independence and set-wise Dissociability."""
    print("\n" + "=" * 70)
    print("STEP 5: VISUALIZATION")
    print("=" * 70)

    score_matrix = metrics_df.values
    metric_names = metrics_df.columns.tolist()
    df_dis = compute_setwise_dissociability(score_matrix, metric_names)
    suite_short = {m.replace("_mean", "") for m in suite}

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, df_src, col, title, thr in [
        (
            axes[0],
            df_ind.sort_values("Ind_score"),
            "Ind_score",
            "Independence (pairwise 1 - max dCor)",
            0.5,
        ),
        (
            axes[1],
            df_dis.sort_values("dis_score"),
            "dis_score",
            "Dissociability (set-wise 1 - dCor(mu, rest))",
            0.5,
        ),
    ]:
        labels = [m.replace("_mean", "") for m in df_src["metric"]]
        colors = ["#f39c12" if lb in suite_short else "#3498db" for lb in labels]
        ax.barh(range(len(df_src)), df_src[col], color=colors)
        ax.set_yticks(range(len(df_src)))
        ax.set_yticklabels(labels)
        ax.axvline(thr, color="gray", linestyle="--", alpha=0.6, label="tau=0.5")
        ax.set_xlim(0, 1)
        ax.set_title(title + "\n(orange = in selected suite)")
        ax.legend()
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig("example_greedy_selection.png", dpi=150, bbox_inches="tight")
    print("\n  saved 'example_greedy_selection.png'")
    plt.show()


def main() -> None:
    print("\n" + "=" * 70)
    print("IDC EXAMPLE: MINIMAL METRIC SUITE SELECTION")
    print("=" * 70)

    metrics_df = create_mock_metrics_results(n_instances=150)
    print(f"\nMock metric scores: shape {metrics_df.shape}")
    print(f"  Metrics: {', '.join(m.replace('_mean', '') for m in metrics_df.columns)}")

    df_ind, score_cols = compute_axiom_scores(metrics_df, tau_ind=0.5, tau_dis=0.5)
    healthy_pool = metrics_df.columns.tolist()

    suite, covered, gaps, trace = run_greedy_selection(
        df_ind, score_cols, healthy_pool, lambda_D=1.0, lambda_I=0.5
    )
    ev = evaluate_selected_suite(suite, df_ind, score_cols)
    check_bilateral_dissociability(metrics_df, suite)
    visualize_results(metrics_df, df_ind, suite)

    print("\n" + "=" * 70)
    print("RECOMMENDED MINIMAL SUITE")
    print("=" * 70)
    for i, m in enumerate(sorted(suite), 1):
        print(
            f"  {i}. {m.replace('_mean', ''):12s} -> covers {METRIC_TO_PROPS.get(m, set())}"
        )
    print(
        f"\n  Covers all {len(PROPERTIES_MEASURED)} measurable referents "
        f"({sorted(PROPERTIES_MEASURED)}) with {len(suite)} metrics."
    )
    print(f"  Ind_mean={ev['Ind_mean']:.3f}  Dis_rate={ev['Dis_rate']}")

    print("\n" + "=" * 70)
    print("HYPERPARAMETER NOTE")
    print("=" * 70)
    print(
        "  Selection is lexicographic: coverage gain dominates, and lambda_D / lambda_I"
    )
    print(
        "  only break ties among metrics covering the same referent. Raising lambda_D"
    )
    print("  prefers the more set-wise-dissociable metric for each referent slot.")


if __name__ == "__main__":
    main()
