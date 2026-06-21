# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Example: Using the Greedy Algorithm for Metric Suite Selection

This script demonstrates the complete workflow for using the IDC framework's
greedy algorithm to select an optimal minimal suite of metrics for evaluating
XAI methods.

WORKFLOW:
  1. User defines: model, dataset, XAI methods, candidate metrics
  2. Compute: metric scores by running metrics on method explanations
  3. Axioms: compute Level-2 independence & dissociability from metric scores
  4. Greedy: select minimal metric suite that covers all properties
  5. Output: recommended suite + visualizations

KEY INSIGHT:
  The greedy algorithm selects METRICS (for evaluation), NOT METHODS (for explanation).
  - User chooses which XAI methods to use (e.g., IG, LIME, etc.)
  - Greedy algorithm picks which METRICS to use to evaluate those methods
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.idc.axioms.dissociability import compute_metric_pairwise_dependence
from src.idc.axioms.greedy import evaluate_suite, greedy_minimal_suite

# Import IDC framework components
from src.idc.axioms.independence import compute_metric_independence_l2
from src.idc.config import METRIC_TO_PROPS, PROPERTIES_MEASURED


def create_mock_metrics_results(
    n_instances: int = 150,
    n_metrics: int = 11,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Create mock metric scores for demonstration.

    In real use:
      - Run your model on dataset with XAI methods
      - Compute metrics on the attributions
      - Aggregate into this format

    Args:
        n_instances: Number of test instances
        n_metrics: Number of candidate metrics
        seed: Random seed for reproducibility

    Returns:
        DataFrame with shape (n_instances, n_metrics) of metric scores
    """
    rng = np.random.RandomState(seed)

    metric_names = [
        "AOPC_adj",
        "INFD_mean",
        "COMP_mean",
        "SENS_mean",
        "LIPS_mean",
        "STAB_mean",
        "GINI_mean",
        "CA_mean",
        "CC_mean",
        "EQL_mean",
        "EQT_mean",
    ]

    # Create correlated mock data (realistic metric structure)
    score_matrix = np.zeros((n_instances, len(metric_names)))

    # Fidelity cluster (FF): AOPC, INFD, COMP — highly correlated
    ff_base = rng.normal(0.75, 0.15, n_instances)
    score_matrix[:, 0] = np.clip(ff_base, 0, 1)  # AOPC
    score_matrix[:, 1] = np.clip(
        ff_base + rng.normal(0, 0.08, n_instances), 0, 1
    )  # INFD
    score_matrix[:, 2] = np.clip(
        ff_base + rng.normal(0, 0.08, n_instances), 0, 1
    )  # COMP

    # Robustness cluster (RB): SENS, LIPS, STAB — highly correlated
    rb_base = rng.normal(0.70, 0.20, n_instances)
    score_matrix[:, 3] = np.clip(rb_base, 0, 1)  # SENS
    score_matrix[:, 4] = np.clip(
        rb_base + rng.normal(0, 0.10, n_instances), 0, 1
    )  # LIPS
    score_matrix[:, 5] = np.clip(
        rb_base + rng.normal(0, 0.10, n_instances), 0, 1
    )  # STAB

    # Independent metrics: GINI, CA, CC, EQL, EQT
    score_matrix[:, 6] = rng.uniform(0, 1, n_instances)  # GINI (parsimony)
    score_matrix[:, 7] = rng.uniform(0.3, 0.9, n_instances)  # CA (causality)
    score_matrix[:, 8] = rng.uniform(0.0, 0.5, n_instances)  # CC (coherence)
    score_matrix[:, 9] = rng.uniform(0.5, 1, n_instances)  # EQL (fairness)
    score_matrix[:, 10] = rng.uniform(0.5, 1, n_instances)  # EQT (fairness)

    # Standardize for independence computation
    score_matrix = (score_matrix - score_matrix.mean(axis=0)) / (
        score_matrix.std(axis=0) + 1e-8
    )

    return pd.DataFrame(score_matrix, columns=metric_names)


def compute_axiom_scores(
    metrics_df: pd.DataFrame,
    tau_ind: float = 0.5,
    tau_dis: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute Level-2 axiom scores from metric scores.

    This is the bridge between "raw metrics on methods" and "greedy algorithm inputs".

    Args:
        metrics_df: (n_instances, n_metrics) DataFrame of metric scores
        tau_ind: Independence threshold (default 0.5)
        tau_dis: Dissociability threshold (default 0.5)

    Returns:
        (df_ind, df_pairs): Independence and dissociability DataFrames with standardized column names
    """
    print("\n" + "=" * 70)
    print("STEP 1: COMPUTE LEVEL-2 AXIOM SCORES")
    print("=" * 70)

    score_matrix = metrics_df.values
    metric_names = metrics_df.columns.tolist()

    # Compute metric independence (Level-2)
    print(f"\n1a. Computing metric independence (dCor-based)...")
    df_ind = compute_metric_independence_l2(
        score_matrix=score_matrix,
        metric_names=metric_names,
        tau_ind=tau_ind,
    )
    print(f"    ✓ Computed independence for {len(df_ind)} metrics")
    print(f"\n    Top 3 independent metrics:")
    for _, row in df_ind.head(3).iterrows():
        print(
            f"      - {row['metric']:12s}: Ind_score={row['ind_score']:.3f}, "
            f"max_dCor={row['max_dcor']:.3f}"
        )

    # Compute metric dissociability (Level-2)
    print(f"\n1b. Computing metric dissociability (pairwise)...")
    df_pairs = compute_metric_pairwise_dependence(
        score_matrix=score_matrix,
        metric_names=metric_names,
        tau_dis=tau_dis,
    )
    print(f"    ✓ Computed {len(df_pairs)} metric pairs")
    print(f"\n    Top 3 most dissociable pairs:")
    for _, row in df_pairs.head(3).iterrows():
        print(
            f"      - {row['metric_A']:8s} <-> {row['metric_B']:8s}: "
            f"dCor={row['dcor_val']:.3f}, dissociable={row['dissociable']}"
        )

    # Rename columns to standardized names for compatibility with greedy algorithm
    df_ind = df_ind.rename(columns={"ind_score": "Ind_score"})
    df_pairs = df_pairs.rename(
        columns={"metric_A": "mA", "metric_B": "mB", "dcor_val": "abs_rho"}
    )

    return df_ind, df_pairs


def run_greedy_selection(
    df_ind: pd.DataFrame,
    df_pairs: pd.DataFrame,
    healthy_pool: list[str],
    lambda_D: float = 1.0,
    lambda_I: float = 0.5,
) -> tuple[set[str], set[str], set[str], list[dict]]:
    """
    Run the greedy algorithm to select minimal metric suite.

    Args:
        df_ind: Metric independence scores (columns: metric, Ind_score)
        df_pairs: Metric pair correlations (columns: mA, mB, abs_rho)
        healthy_pool: Candidate metrics
        lambda_D: Dissociability weight
        lambda_I: Independence weight

    Returns:
        (suite, covered, gaps, trace): Selection results
    """
    print("\n" + "=" * 70)
    print("STEP 3: GREEDY METRIC SUITE SELECTION")
    print("=" * 70)
    print(f"\nHyperparameters:")
    print(f"  λ_D (dissociability weight) = {lambda_D}")
    print(f"  λ_I (independence weight) = {lambda_I}")
    print(f"\nTarget properties to cover: {PROPERTIES_MEASURED}")
    print(f"\nSelection trace:\n")

    suite, covered, gaps, trace = greedy_minimal_suite(
        df_ind=df_ind,
        df_pairs=df_pairs,
        target_props=PROPERTIES_MEASURED,
        healthy_pool=healthy_pool,
        lambda_D=lambda_D,
        lambda_I=lambda_I,
        metric_to_props=METRIC_TO_PROPS,
        verbose=True,
    )

    print(f"\n" + "-" * 70)
    print(f"RESULT: Minimal suite of {len(suite)} metrics selected")
    print(f"  Suite: {{{', '.join(m.replace('_mean', '') for m in sorted(suite))}}}")
    print(f"  Coverage: {len(covered)}/{len(PROPERTIES_MEASURED)} properties")
    if gaps:
        print(f"  ⚠ Gaps: {gaps}")
    print("-" * 70)

    return suite, covered, gaps, trace


def evaluate_selected_suite(
    suite: set[str],
    df_ind: pd.DataFrame,
    df_pairs: pd.DataFrame,
) -> dict:
    """
    Evaluate the selected suite on quality metrics.

    Args:
        suite: Selected metric suite
        df_ind: Metric independence scores
        df_pairs: Metric pair correlations

    Returns:
        Evaluation dict with Ind_mean, Dis_rate, etc.
    """
    print("\n" + "=" * 70)
    print("STEP 4: SUITE QUALITY EVALUATION")
    print("=" * 70)

    eval_result = evaluate_suite(
        suite=suite,
        df_ind=df_ind,
        df_pairs=df_pairs,
        tau_dis=0.5,
    )

    print(f"\nSuite evaluation:")
    print(f"  Metrics: {eval_result['metrics']}")
    print(f"  Size: {eval_result['size']}")
    print(f"  Ind_mean (avg independence): {eval_result['Ind_mean']:.3f}")
    if eval_result["Dis_rate"] is not None:
        print(f"  Dis_rate (dissociable pairs): {eval_result['Dis_rate']:.3f}")

    return eval_result


def visualize_results(
    metrics_df: pd.DataFrame,
    df_ind: pd.DataFrame,
    df_pairs: pd.DataFrame,
    suite: set[str],
) -> None:
    """
    Create visualizations: independence heatmap and dissociability matrix.

    Args:
        metrics_df: Metric scores
        df_ind: Independence scores
        df_pairs: Pair correlations
        suite: Selected suite
    """
    print("\n" + "=" * 70)
    print("STEP 5: VISUALIZATIONS")
    print("=" * 70)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Plot 1: Independence scores
    ax = axes[0]
    df_ind_sorted = df_ind.sort_values("Ind_score", ascending=True)
    colors = ["#2ecc71" if x else "#e74c3c" for x in df_ind_sorted["is_independent"]]
    suite_short = {m.replace("_mean", "") for m in suite}
    colors = [
        "#f39c12" if m in suite_short else c
        for m, c in zip(df_ind_sorted["metric"], colors)
    ]

    ax.barh(range(len(df_ind_sorted)), df_ind_sorted["Ind_score"], color=colors)
    ax.set_yticks(range(len(df_ind_sorted)))
    ax.set_yticklabels(df_ind_sorted["metric"])
    ax.set_xlabel("Independence Score (1 - max dCor)")
    ax.set_title(
        "Metric Independence (Level-2)\n✓Green: Independent | ✗Red: Dependent | ★Orange: In Suite"
    )
    ax.set_xlim([0, 1])
    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.5, label="τ_ind=0.5")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)

    # Plot 2: Dissociability matrix (correlation heatmap)
    ax = axes[1]
    metric_names = metrics_df.columns.tolist()
    n_metrics = len(metric_names)

    # Build correlation matrix from df_pairs
    corr_matrix = np.eye(n_metrics)
    pair_lookup = {
        (m1.replace("_mean", ""), m2.replace("_mean", "")): v
        for _, (m1, m2, v) in df_pairs[["mA", "mB", "abs_rho"]].iterrows()
    }
    pair_lookup.update({(m2, m1): v for (m1, m2), v in pair_lookup.items()})

    for i, m1 in enumerate(metric_names):
        for j, m2 in enumerate(metric_names):
            key = (m1.replace("_mean", ""), m2.replace("_mean", ""))
            corr_matrix[i, j] = pair_lookup.get(key, 1.0 if i == j else 0.0)

    sns.heatmap(
        corr_matrix,
        xticklabels=[m.replace("_mean", "") for m in metric_names],
        yticklabels=[m.replace("_mean", "") for m in metric_names],
        annot=True,
        fmt=".2f",
        cmap="RdYlGn_r",
        vmin=0,
        vmax=1,
        ax=ax,
        cbar_kws={"label": "Distance Correlation (dCor)"},
    )
    ax.set_title("Metric Dissociability (Pairwise dCor)\nLower = More Dissociable")

    plt.tight_layout()
    plt.savefig("example_greedy_selection.png", dpi=150, bbox_inches="tight")
    print(f"\n✓ Saved visualization to 'example_greedy_selection.png'")
    plt.show()


def main():
    """
    Complete example: from data to greedy selection to visualizations.
    """
    print("\n" + "=" * 70)
    print("GREEDY ALGORITHM EXAMPLE: METRIC SUITE SELECTION")
    print("=" * 70)
    print("\nQUICK PRIMER:")
    print("  • User provides: model, dataset, XAI methods (e.g., IG, LIME)")
    print("  • Greedy algorithm selects: best subset of METRICS to evaluate them")
    print("  • Why? Comprehensive evaluation with minimal overhead")
    print("  • How? Maximize property coverage + independence + dissociability")

    # ========================================================================
    # STEP 1: Create/load metric scores
    # ========================================================================
    print("\n" + "=" * 70)
    print("SETUP: CREATING MOCK METRIC SCORES")
    print("=" * 70)
    print("\nIn real use:")
    print("  1. Train your model on dataset")
    print("  2. Generate explanations using XAI methods (IG, LIME, etc.)")
    print("  3. Compute metrics (AOPC, GINI, etc.) on those explanations")
    print("  4. Aggregate into metrics_df as shown below")

    metrics_df = create_mock_metrics_results(n_instances=150, n_metrics=11)
    print(f"\n✓ Created mock metric scores: shape {metrics_df.shape}")
    print(f"  Metrics: {', '.join(metrics_df.columns)}")

    # ========================================================================
    # STEP 2: Compute axiom scores
    # ========================================================================
    df_ind, df_pairs = compute_axiom_scores(metrics_df, tau_ind=0.5, tau_dis=0.5)

    # ========================================================================
    # STEP 3: Use all metrics as candidate pool
    # ========================================================================
    healthy_pool = metrics_df.columns.tolist()
    print("\n" + "=" * 70)
    print("STEP 2: CANDIDATE METRIC POOL")
    print("=" * 70)
    print(f"\n✓ Using all {len(healthy_pool)} candidate metrics:")
    print(f"  {', '.join(m.replace('_mean', '') for m in healthy_pool)}")

    # ========================================================================
    # STEP 4: Run greedy algorithm
    # ========================================================================
    suite, covered, gaps, trace = run_greedy_selection(
        df_ind=df_ind,
        df_pairs=df_pairs,
        healthy_pool=healthy_pool,
        lambda_D=1.0,  # Dissociability weight (default)
        lambda_I=0.5,  # Independence weight (default)
    )

    # ========================================================================
    # STEP 5: Evaluate suite quality
    # ========================================================================
    eval_result = evaluate_selected_suite(suite, df_ind, df_pairs)

    # ========================================================================
    # STEP 6: Visualize results
    # ========================================================================
    visualize_results(metrics_df, df_ind, df_pairs, suite)

    # ========================================================================
    # STEP 7: Output recommendations
    # ========================================================================
    print("\n" + "=" * 70)
    print("RECOMMENDATION FOR YOUR XAI EVALUATION")
    print("=" * 70)
    print(f"\n✓ Use this minimal metric suite to evaluate your XAI methods:")
    for i, m in enumerate(sorted(suite), 1):
        short = m.replace("_mean", "")
        props = METRIC_TO_PROPS.get(m, set())
        print(f"  {i}. {short:12s} → covers {props}")
    print(f"\nThis {len(suite)}-metric suite:")
    print(f"  • Covers all {len(PROPERTIES_MEASURED)} required XAI properties")
    print(f"  • Independence: {eval_result['Ind_mean']:.3f}/1.0 (higher is better)")
    print(f"  • Dissociability: {eval_result['Dis_rate']:.1%} pairs are independent")
    print(f"  • Why? Reduces computational cost + avoids redundancy")

    # ========================================================================
    # HYPERPARAMETER SENSITIVITY
    # ========================================================================
    print("\n" + "=" * 70)
    print("HYPERPARAMETER SENSITIVITY")
    print("=" * 70)
    print("\nYou can tune two hyperparameters:")
    print("  λ_D: Weight on dissociability (prefer diverse metrics)")
    print("    → λ_D=0.0: coverage only (fastest)")
    print("    → λ_D=1.0: balanced (default)")
    print("    → λ_D=5.0: heavily prefer dissociable metrics")
    print("\n  λ_I: Weight on independence (prefer distinctive metrics)")
    print("    → λ_I=0.0: ignore metric independence")
    print("    → λ_I=0.5: mild preference (default)")
    print("    → λ_I=2.0: strong preference for distinctive metrics")

    print("\nExample: prioritize dissociability")
    suite_diss, _, _, _ = run_greedy_selection(
        df_ind=df_ind,
        df_pairs=df_pairs,
        healthy_pool=healthy_pool,
        lambda_D=5.0,  # Higher dissociability weight
        lambda_I=0.5,
    )
    print(f"  Result: {', '.join(m.replace('_mean', '') for m in sorted(suite_diss))}")


if __name__ == "__main__":
    main()
