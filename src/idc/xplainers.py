# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Attribution method wrappers for gradient-based and perturbation-based XAI.
Provides two groups of functions:

- **predict_fn factories**: thin closures that wrap a model and return a
  numpy-based callable compatible with SHAP, LIME, and the metric functions
  in this package.
- **attribution functions**: one function per method (IG, SmoothGrad,
  DeepLIFT, KernelSHAP, LIME, TreeSHAP, and a random baseline), each
  returning a (N, d) float32 attribution matrix.
"""

from typing import Callable, Optional, Union

import lime
import lime.lime_tabular
import numpy as np
import shap
import torch
import torch.nn as nn
import xgboost
from captum.attr import DeepLift, IntegratedGradients, NoiseTunnel

# ── predict_fn factories ──────────────────────────────────────────────


def predict_fn_mlp_reg(model: nn.Module, device: str = "cpu") -> Callable:
    """
    Create a numpy predict callable for a regression MLP.
    The returned closure sets the model to eval mode on each call and
    returns raw scalar outputs without any post-processing.

    Args:
        model: Trained MLP instance with out_dim=1.
        device: PyTorch device string. Defaults to ``'cpu'``.

    Returns:
        Callable that maps a float32 array of shape (N, d) to a float32
        array of shape (N,).
    """

    def _fn(X: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            out = model(torch.tensor(X, dtype=torch.float32).to(device))
        return out.cpu().numpy()

    return _fn


def predict_fn_mlp_clf(model: nn.Module, device: str = "cpu") -> Callable:
    """
    Create a numpy predict callable that returns softmax probabilities for a classification
    MLP.

    Args:
        model: Trained MLP instance with out_dim equal to the number of classes.
        device: PyTorch device string. Defaults to ``'cpu'``.

    Returns:
        Callable that maps a float32 array of shape (N, d) to a float32
        probability array of shape (N, C).
    """

    def _fn(X: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(X, dtype=torch.float32).to(device))
            return torch.softmax(logits, dim=-1).cpu().numpy()

    return _fn


def predict_fn_xgb_reg(model: xgboost.XGBRegressor) -> Callable:
    """
    Create a numpy predict callable for an XGBoost regressor.

    Args:
        model: Trained ``XGBRegressor`` instance.

    Returns:
        Callable that maps an array of shape (N, d) to a float array of
        shape (N,).
    """
    return lambda X: model.predict(X)


def predict_fn_xgb_clf(model: xgboost.XGBClassifier) -> Callable:
    """
    Create a numpy predict callable that returns class probabilities for an XGBoost
    classifier.

    Args:
        model: Trained ``XGBClassifier`` instance.

    Returns:
        Callable that maps an array of shape (N, d) to a float array of
        shape (N, C) with class probabilities.
    """
    return lambda X: model.predict_proba(X)


def predict_fn_xgb_margin(model: xgboost.XGBClassifier) -> Callable:
    """
    Create a numpy predict callable that returns log-odds margin for an XGBoost classifier.

    Using the raw margin keeps KernelSHAP and TreeSHAP in the same output
    space, since TreeSHAP also operates on the margin by default.

    Args:
        model: Trained ``XGBClassifier`` instance.

    Returns:
        Callable that maps an array of shape (N, d) to a float array of
        shape (N,) containing log-odds margins.
    """
    return lambda X: model.predict(X, output_margin=True)


# ── gradient-based methods (MLP only) ────────────────────────────────


def attribute_ig(
    model: nn.Module,
    X: np.ndarray,
    target_class: Optional[Union[int, np.ndarray]] = None,
    n_steps: int = 50,
    baseline: Optional[np.ndarray] = None,
    device: str = "cpu",
) -> np.ndarray:
    """
    Compute Integrated Gradients attributions via Captum.
    Integrates the gradient of the model output with respect to the input
    along a straight path from baseline to X using n_steps Riemann steps.
    The zero vector is used as the baseline when none is provided.

    Args:
        model: Trained MLP instance.
        X: Input array of shape (N, d), will be cast to float32.
        target_class: Class index to attribute towards. Pass None for
            regression models or when attributing the scalar output directly.
            Can be a single int (applied to all instances) or a 1-D int array
            of length N for per-instance targets.
        n_steps: Number of approximation steps for the integral. Defaults to 50.
        baseline: Baseline array of shape (N, d) or (d,). Defaults to the
            zero vector when None.
        device: PyTorch device string. Defaults to ``'cpu'``.

    Returns:
        float32 ndarray of shape (N, d) with attribution values.
    """
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32, requires_grad=True).to(device)
    bl = (
        torch.zeros_like(X_t)
        if baseline is None
        else torch.tensor(baseline, dtype=torch.float32).to(device)
    )
    ig = IntegratedGradients(model)
    if target_class is None:
        attr = ig.attribute(X_t, baselines=bl, n_steps=n_steps)
    else:
        tgt = _to_target_tensor(target_class, X_t.size(0), device)
        attr = ig.attribute(X_t, baselines=bl, target=tgt, n_steps=n_steps)
    return attr.detach().cpu().numpy()


def attribute_smoothgrad(
    model: nn.Module,
    X: np.ndarray,
    target_class: Optional[Union[int, np.ndarray]] = None,
    n_samples: int = 20,
    stdev: float = 0.15,
    device: str = "cpu",
) -> np.ndarray:
    """
    Compute SmoothGrad attributions via NoiseTunnel over IntegratedGradients.
    Averages IG attributions over n_samples copies of the input perturbed
    with Gaussian noise of standard deviation stdev.

    Args:
        model: Trained MLP instance.
        X: Input array of shape (N, d), will be cast to float32.
        target_class: Class index or per-instance int array. Pass None for
            regression. Defaults to None.
        n_samples: Number of noisy samples to average over. Defaults to 20.
        stdev: Standard deviation of the additive Gaussian noise. Defaults to 0.15.
        device: PyTorch device string. Defaults to ``'cpu'``.

    Returns:
        float32 ndarray of shape (N, d) with attribution values.
    """
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32, requires_grad=True).to(device)
    nt = NoiseTunnel(IntegratedGradients(model))
    if target_class is None:
        attr = nt.attribute(
            X_t, nt_type="smoothgrad", nt_samples=n_samples, stdevs=stdev, n_steps=20
        )
    else:
        tgt = _to_target_tensor(target_class, X_t.size(0), device)
        attr = nt.attribute(
            X_t,
            nt_type="smoothgrad",
            nt_samples=n_samples,
            stdevs=stdev,
            n_steps=20,
            target=tgt,
        )
    return attr.detach().cpu().numpy()


def attribute_deeplift(
    model: nn.Module,
    X: np.ndarray,
    target_class: Optional[Union[int, np.ndarray]] = None,
    baseline: Optional[np.ndarray] = None,
    device: str = "cpu",
) -> Optional[np.ndarray]:
    """
    Compute DeepLIFT attributions via Captum.
    Uses the zero vector as the reference baseline unless an explicit one is
    provided. Returns None and prints a warning if Captum's DeepLIFT raises
    an exception (e.g. due to unsupported activation types).

    Args:
        model: Trained MLP instance.
        X: Input array of shape (N, d), will be cast to float32.
        target_class: Class index or per-instance int array. Pass None for
            regression. Defaults to None.
        baseline: Reference baseline array of shape (N, d) or (d,). Defaults
            to the zero vector when None.
        device: PyTorch device string. Defaults to ``'cpu'``.

    Returns:
        float32 ndarray of shape (N, d) with attribution values, or None if
        DeepLIFT fails on this architecture.
    """
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32, requires_grad=True).to(device)
    bl = (
        torch.zeros_like(X_t)
        if baseline is None
        else torch.tensor(baseline, dtype=torch.float32).to(device)
    )
    dl = DeepLift(model)
    try:
        if target_class is None:
            attr = dl.attribute(X_t, baselines=bl)
        else:
            tgt = _to_target_tensor(target_class, X_t.size(0), device)
            attr = dl.attribute(X_t, baselines=bl, target=tgt)
        return attr.detach().cpu().numpy()
    except Exception as e:
        print(f"  DeepLIFT failed: {e}")
        return None


# ── perturbation-based methods ────────────────────────────────────────


def attribute_kernelshap(
    predict_fn: Callable,
    X: np.ndarray,
    X_background: np.ndarray,
    target_class: Optional[Union[int, np.ndarray]] = None,
    nsamples: int = 100,
    seed: int = 11,
) -> np.ndarray:
    """
    Compute KernelSHAP attributions using the SHAP library.
    Samples up to 50 background instances from X_background to build the
    KernelExplainer. For multi-output models, selects the appropriate class
    column based on target_class.

    Args:
        predict_fn: Callable that maps (N, d) -> (N,) for regression or
            (N, C) for classification, as returned by the predict_fn factories
            in this module.
        X: Input array of shape (N, d) to explain.
        X_background: Background dataset of shape (M, d) used to build the
            SHAP reference distribution.
        target_class: Class index to explain. Ignored for 2-D model outputs.
            Can be a single int or a 1-D int array of length N. When None and
            the model has >= 2 outputs, class index 1 is used. Defaults to None.
        nsamples: Number of perturbation samples per instance. Defaults to 100.
        seed: Random seed for background sub-sampling. Defaults to 11.

    Returns:
        float32 ndarray of shape (N, d) with SHAP values.

    Raises:
        ValueError: If the SHAP values array has an unexpected number of dimensions.
    """
    bg = shap.sample(X_background, min(50, len(X_background)), random_state=seed)
    explainer = shap.KernelExplainer(predict_fn, bg)
    sv = explainer.shap_values(X, nsamples=nsamples, silent=True)
    sv_arr = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    if sv_arr.ndim == 2:
        return sv_arr
    if sv_arr.ndim == 3:
        n_classes = sv_arr.shape[-1]
        if target_class is None:
            return sv_arr[..., 1 if n_classes >= 2 else 0]
        if np.isscalar(target_class):
            return sv_arr[..., int(target_class)]
        tc = np.asarray(target_class, dtype=int)
        return np.stack([sv_arr[i, :, tc[i]] for i in range(sv_arr.shape[0])], axis=0)
    raise ValueError(f"KernelSHAP: unexpected shape {sv_arr.shape}")


def attribute_lime(
    predict_fn: Callable,
    X: np.ndarray,
    X_train_background: np.ndarray,
    feature_names: list[str],
    task: str,
    target_class: Optional[Union[int, np.ndarray]] = None,
    num_features: Optional[int] = None,
    num_samples: int = 2000,
    seed: int = 11,
) -> np.ndarray:
    """
    Compute LIME tabular attributions using the lime library.
    Builds one LimeTabularExplainer shared across all instances and explains
    each instance individually. For regression the map key is 0; for
    classification the map key is the per-instance target class.

    Args:
        predict_fn: Callable compatible with LimeTabularExplainer - maps
            (N, d) -> (N,) for regression or (N, C) for classification.
        X: Input array of shape (N, d) to explain.
        X_train_background: Training data of shape (M, d) used to build the
            LIME neighbourhood distribution.
        feature_names: List of d feature name strings.
        task: Either ``'regression'`` or ``'classification'``.
        target_class: For classification, the class to explain per instance.
            Can be a single int or a 1-D int array of length N. Ignored when
            task is ``'regression'``. Defaults to None.
        num_features: Number of features to include in each explanation.
            Defaults to d (all features).
        num_samples: Number of perturbed samples used per explanation.
            Defaults to 2000.
        seed: Random seed for the LimeTabularExplainer. Defaults to 11.

    Returns:
        float32 ndarray of shape (N, d) with LIME weights. Features not
        selected by LIME for a given instance are assigned weight 0.0.
    """
    if num_features is None:
        num_features = X.shape[1]
    mode = "regression" if task == "regression" else "classification"
    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train_background,
        feature_names=feature_names,
        mode=mode,
        discretize_continuous=False,
        random_state=seed,
        sample_around_instance=True,
    )
    attrs = np.zeros((X.shape[0], X.shape[1]), dtype=np.float32)
    for i in range(X.shape[0]):
        if mode == "regression":
            exp = explainer.explain_instance(
                X[i], predict_fn, num_features=num_features, num_samples=num_samples
            )
            for fidx, w in exp.as_map()[0]:
                attrs[i, fidx] = w
        else:
            cls = int(
                target_class[i] if not np.isscalar(target_class) else target_class
            )
            exp = explainer.explain_instance(
                X[i],
                predict_fn,
                num_features=num_features,
                num_samples=num_samples,
                labels=(cls,),
            )
            for fidx, w in exp.as_map()[cls]:
                attrs[i, fidx] = w
    return attrs


def attribute_treeshap(
    model: xgboost.XGBModel,
    X: np.ndarray,
    target_class: Optional[Union[int, np.ndarray]] = None,
) -> np.ndarray:
    """
    Compute TreeSHAP attributions for XGBoost models using the SHAP library.
    For multi-output models, selects the appropriate class column using the
    same logic as :func:`attribute_kernelshap`.

    Args:
        model: Trained ``XGBRegressor`` or ``XGBClassifier`` instance.
        X: Input array of shape (N, d) to explain.
        target_class: Class index to explain for multi-class models. Can be a
            single int or a 1-D int array of length N. When None and the model
            has >= 2 outputs, class index 1 is used. Defaults to None.

    Returns:
        float32 ndarray of shape (N, d) with TreeSHAP values.

    Raises:
        ValueError: If the SHAP values array has an unexpected number of dimensions.
    """
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    sv_arr = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    if sv_arr.ndim == 2:
        return sv_arr
    if sv_arr.ndim == 3:
        n_classes = sv_arr.shape[-1]
        if target_class is None:
            return sv_arr[..., 1 if n_classes >= 2 else 0]
        if np.isscalar(target_class):
            return sv_arr[..., int(target_class)]
        tc = np.asarray(target_class, dtype=int)
        return np.stack([sv_arr[i, :, tc[i]] for i in range(sv_arr.shape[0])], axis=0)
    raise ValueError(f"TreeSHAP: unexpected shape {sv_arr.shape}")


def attribute_random(X: np.ndarray, seed: int = 11) -> np.ndarray:
    """
    Generate a random attribution baseline sampled from N(0, 1).
    Used as the RND control method to establish a lower bound on metric
    scores achievable without any model information.

    Args:
        X: Input array of shape (N, d). Only used to determine the output
            shape; values are not read.
        seed: Seed for the random number generator. Defaults to 11.

    Returns:
        float32 ndarray of shape (N, d) with independent standard-normal
        samples.
    """
    return np.random.default_rng(seed).standard_normal(size=X.shape).astype(np.float32)


# ── internal helper ───────────────────────────────────────────────────


def _to_target_tensor(
    target_class: Union[int, np.ndarray],
    n: int,
    device: str,
) -> torch.Tensor:
    """
    Convert a target class specification to a long tensor for Captum.

    Args:
        target_class: Either a scalar int (broadcast to all N instances) or a
            1-D int array of length N with per-instance class indices.
        n: Number of instances; used only when target_class is a scalar.
        device: PyTorch device string for the output tensor.

    Returns:
        Long (int64) tensor of shape (N,) on the specified device.
    """
    if np.isscalar(target_class):
        return torch.tensor([int(target_class)] * n, device=device)
    return torch.tensor(target_class, dtype=torch.long, device=device)
