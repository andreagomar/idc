# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Coherence metrics for XAI attribution methods.

Coherence (CC) measures whether explanations are sensitive to model parameters:
a good explanation should depend on the specific trained model, not be
coincidental noise. A coherence metric checks whether randomizing model
weights degrades explanation quality.

SanityCheck — Sanity Check via Full Model Randomization
    Computes attributions on both the original and fully randomized model,
    then measures Spearman rank correlation between |phi_real| and |phi_rand|.
    High correlation indicates explanations are NOT sensitive to model
    parameters (bad); low correlation indicates explanations ARE tied to
    the model (good).  A passing SanityCheck typically has correlation < 0.3.
"""

from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr  # type: ignore[import-untyped]


def sanity_check(
    phi_original: np.ndarray,
    X: np.ndarray,
    model: nn.Module,
    attribution_fn: Callable[..., Any],
    seed: int = 42,
) -> np.ndarray:
    """
    Sanity check: test whether explanations depend on model parameters.

    For each instance, measures Spearman rank correlation between the original
    attribution |phi_original| and the attribution computed on a fully
    randomized model |phi_randomized|.  The randomized model has all its
    weights replaced with independent Gaussian noise, preserving shapes but
    severing the connection between input and output.

    Motivation and interpretation
    ----------------------------
    A good explanation should be *sensitive* to the specific trained model —
    it should reflect which features the model actually uses, not just general
    properties of the task.  The sanity check verifies this by asking: "if we
    replace the model weights with random noise, do explanations change?"

    Expected behaviour:
    * **Good explainer**: Spearman(|phi_real|, |phi_rand|) ≈ -0.1 to 0.1
      (random or slightly negative — opposite ranking or uncorrelated)
    * **Poor explainer**: Spearman(|phi_real|, |phi_rand|) > 0.3
      (high correlation — explanations don't depend on model parameters)

    Note: The *direction* of the sanity check scores is:
    - **Lower is better**: Low correlation ≈ explanations depend on model.
    - **Threshold**: Typically report pass/fail at 0.3 (arbitrary but standard).

    For consistency with other metrics (higher-is-better), you may invert
    the score: `1 - correlation`, but the raw correlation is more interpretable.

    Relation to other coherence metrics
    -----------------------------------
    * **MPRT (Model Parameter Randomization Test)**: Progressive layer-by-layer
      randomization to trace where explanations become uncorrelated; more
      granular but expensive (requires recomputing attributions for each level).
    * **SanityCheck**: Single full randomization; simpler and faster; binary
      pass/fail signal.  Does not distinguish which layers cause the failure.

    Limitations
    -----------
    * **Single binary test**: Does not show *how much* explanations depend on
      each layer, only the aggregate result.
    * **Gaussian noise assumption**: Randomized weights are i.i.d. Gaussian,
      not a "typical" random network.  Other randomization schemes
      (e.g., permuting existing weights) may give different results.
    * **Attribution recomputation cost**: Requires running the attribution
      method on the randomized model, which can be expensive for methods
      like LIME or SHAP that require multiple forward passes.
    * **Model architecture assumption**: Assumes model is a PyTorch nn.Module
      with accessible state_dict.  XGBoost and other frameworks require
      separate handling.

    Args:
        phi_original: Attribution matrix on original model, shape (N, d).
        X: Input data, shape (N, d).  Used to pass to attribution_fn; must
            correspond row-for-row with phi_original.
        model: Trained PyTorch nn.Module to randomize.  Will be modified
            in-place during randomization (run model.train() or model.eval()
            as needed *before* calling this function).
        attribution_fn: Callable that computes attributions on the model.
            Signature: ``phi = attribution_fn(model, X)`` returning ndarray
            of shape (N, d).  The function should accept the possibly-randomized
            model and return attributions computed under that model's parameters.
        seed: Random seed for reproducible randomization. Defaults to 42.

    Returns:
        ndarray of shape (N,) with per-instance sanity check scores in [-1, 1].
        Scores are Spearman rank correlations between |phi_original| and
        |phi_randomized|.  Lower values (< 0.3) indicate the explanation
        method passes the sanity check (depends on model parameters).
        NaN is returned for instances where one of the rank vectors is
        constant (all features have equal attribution or equal randomized
        effect).

    Raises:
        ValueError: if phi_original and X have incompatible shapes.
        RuntimeError: if the randomized model fails to execute.
    """
    phi_original_arr = np.asarray(phi_original, dtype=np.float32)
    X_arr = np.asarray(X, dtype=np.float32)

    if phi_original_arr.shape != X_arr.shape:
        raise ValueError(
            f"phi_original and X must have the same shape; "
            f"got {phi_original_arr.shape} vs {X_arr.shape}"
        )

    N, d = phi_original_arr.shape

    # Randomize the model
    rng = np.random.RandomState(seed)
    original_state_dict = model.state_dict()

    try:
        randomized_state_dict = {}
        for key, param in original_state_dict.items():
            shape = param.shape
            randomized_state_dict[key] = torch.tensor(
                rng.randn(*shape).astype(np.float32)
            )

        model.load_state_dict(randomized_state_dict)

        # Compute attributions on randomized model
        phi_randomized = attribution_fn(model, X_arr)

        if phi_randomized.shape != phi_original_arr.shape:
            raise ValueError(
                f"attribution_fn returned shape {phi_randomized.shape} "
                f"but expected {phi_original_arr.shape}"
            )

        # Compute Spearman correlation per instance
        scores = np.full(N, np.nan, dtype=np.float32)
        for i in range(N):
            attr_orig_abs = np.abs(phi_original_arr[i])
            attr_rand_abs = np.abs(phi_randomized[i])

            orig_std = float(np.std(attr_orig_abs))
            rand_std = float(np.std(attr_rand_abs))

            if orig_std < 1e-10 or rand_std < 1e-10:
                # One of the vectors is constant; Spearman undefined
                continue

            rho, _ = spearmanr(attr_orig_abs.tolist(), attr_rand_abs.tolist())
            if np.isfinite(rho):
                scores[i] = float(rho)

    finally:
        # Restore original model weights
        model.load_state_dict(original_state_dict)

    return scores
