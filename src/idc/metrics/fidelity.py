# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Fidelity metrics for post-hoc XAI attribution methods.
Implements three complementary measures of how faithfully attribution
vectors reflect the underlying model behaviour:

- AOPC        : Area Over Perturbation Curve (Samek et al., 2017).
- Infidelity  : Expected squared error between attribution-predicted and
                actual prediction changes (Yeh et al., 2019).
- Completeness: Axiom-based check that attribution sums equal the
                prediction difference with respect to a baseline.
"""

from typing import Callable, Optional

import numpy as np


def aopc(
    phi: np.ndarray,
    x: np.ndarray,
    predict_fn: Callable,
    x_baseline: np.ndarray,
    K: Optional[int] = None,
) -> np.ndarray:
    """
    Compute the Area Over Perturbation Curve (AOPC).
    Features are masked in descending |phi| order and replaced by the
    corresponding baseline value. The mean prediction drop over the first
    K perturbation steps is returned as a per-instance fidelity score.

    Reference: Samek et al. (2017), "Evaluating the Visualization of
    What a Deep Neural Network has Learned."

    Args:
        phi: Attribution matrix of shape (N, d), where N is the number of
            instances and d the number of features.
        x: Input data of shape (N, d). A copy is made internally; the
            original array is not modified.
        predict_fn: Callable that accepts an array of shape (N, d) and
            returns a 1-D prediction array of shape (N,).
        x_baseline: Baseline feature vector of shape (d,) or broadcastable
            to (N, d). Replaces masked features at each perturbation step.
        K: Number of perturbation steps. Defaults to min(d, 10).

    Returns:
        ndarray of shape (N,) with the mean prediction drop per instance
        across perturbation steps 1 to K. Higher values indicate greater
        faithfulness of the attribution method.
    """
    N, d = phi.shape

    # Validate x_baseline
    x_baseline = np.asarray(x_baseline, dtype=np.float32)
    if x_baseline.shape[0] != d:
        raise ValueError(
            f"x_baseline must have d={d} features, but got shape {x_baseline.shape}"
        )
    if not np.all(np.isfinite(x_baseline)):
        raise ValueError(
            "x_baseline contains NaN or Inf values, which would corrupt AOPC computation"
        )

    if K is None:
        K = min(d, 10)
    order = np.argsort(-np.abs(phi), axis=1)
    f0 = predict_fn(x)
    drops = np.zeros((N, K + 1))
    x_pert = x.copy()
    for k in range(1, K + 1):
        x_pert[np.arange(N), order[:, k - 1]] = x_baseline[order[:, k - 1]]
        fk = predict_fn(x_pert)
        drops[:, k] = f0 - fk
    return drops.mean(axis=1)


def infidelity(
    phi: np.ndarray,
    x: np.ndarray,
    predict_fn: Callable,
    n_pert: int = 20,
    sigma: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """
    Compute the Infidelity score (expected squared fidelity error).
    Estimates E[(phi·delta - (f(x) - f(x-delta)))^2] via random Gaussian
    perturbations delta ~ N(0, sigma^2 * I).

    Reference: Yeh et al. (2019), "On the (In)fidelity and Sensitivity
    of Explanations."

    Args:
        phi: Attribution matrix of shape (N, d).
        x: Input data of shape (N, d).
        predict_fn: Callable that maps an array of shape (N, d) to a
            1-D prediction array of shape (N,).
        n_pert: Number of Gaussian perturbations used to estimate the
            expectation. Defaults to 20.
        sigma: Standard deviation of the Gaussian noise. Defaults to 0.1.
        seed: Seed for the random number generator. Defaults to 42.

    Returns:
        ndarray of shape (N,) with the per-instance infidelity estimate.
        Lower values indicate that attributions more accurately predict
        how the model output changes under perturbation.
    """
    rng = np.random.default_rng(seed)
    N, _ = phi.shape
    fx = predict_fn(x)
    sq = np.zeros(N)
    for _ in range(n_pert):
        delta = rng.normal(0, sigma, size=x.shape).astype(np.float32)
        fx_pert = predict_fn(x - delta)
        pred_change = fx - fx_pert
        attr_change = (phi * delta).sum(axis=1)
        sq += (attr_change - pred_change) ** 2
    return sq / n_pert


def completeness(
    phi: np.ndarray,
    model_pred_x: np.ndarray,
    baseline_pred: float | np.ndarray,
) -> np.ndarray:
    """
    Compute the Completeness axiom violation per instance.
    Measures |sum(phi) - (model_pred_x - baseline_pred)| for each instance.
    A value close to zero means the attribution satisfies the efficiency
    (completeness) axiom in the output space where it was computed.

    baseline_pred must match the reference distribution used by the attribution
    method — NOT a fixed training-mean baseline for all methods:
    - Gradient methods (IG, SG, DL): f(zeros), since Captum integrates from the
      zero feature vector.
    - KernelSHAP: mean(f(background)), the KernelExplainer expected_value.
    - TreeSHAP: TreeExplainer(model).expected_value.
    - LIME / RND: f(x_mean) as a reference comparison (axiom not expected).

    Args:
        phi: Attribution matrix of shape (N, d).
        model_pred_x: Model output for each instance, shape (N,). Must be in the
            same output space as the attribution method (e.g. logit for gradient
            methods, margin for XGB margin-based SHAP).
        baseline_pred: Baseline model output, scalar or broadcastable to (N,).
            Must correspond to the reference used by the attribution method.

    Returns:
        ndarray of shape (N,) with per-instance completeness violation.
        Lower values indicate closer satisfaction of the axiom.
    """
    return np.abs(phi.sum(axis=1) - (model_pred_x - np.asarray(baseline_pred)))
