# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

from typing import Callable, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from captum.attr import IntegratedGradients, NoiseTunnel, DeepLift
import shap
import lime
import lime.lime_tabular


# ── predict_fn factories ──────────────────────────────────────────────

def predict_fn_mlp_reg(model: nn.Module, device: str = "cpu") -> Callable:
    def _fn(X: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            out = model(torch.tensor(X, dtype=torch.float32).to(device))
        return out.cpu().numpy()
    return _fn


def predict_fn_mlp_clf(model: nn.Module, device: str = "cpu") -> Callable:
    def _fn(X: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(X, dtype=torch.float32).to(device))
            return torch.softmax(logits, dim=-1).cpu().numpy()
    return _fn


def predict_fn_xgb_reg(model) -> Callable:
    return lambda X: model.predict(X)


def predict_fn_xgb_clf(model) -> Callable:
    return lambda X: model.predict_proba(X)


def predict_fn_xgb_margin(model) -> Callable:
    """Log-odds output — keeps KernelSHAP and TreeSHAP in the same output space."""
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
    """Integrated Gradients. For regression target_class=None."""
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32, requires_grad=True).to(device)
    bl = torch.zeros_like(X_t) if baseline is None else torch.tensor(baseline, dtype=torch.float32).to(device)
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
    """SmoothGrad via NoiseTunnel over IntegratedGradients."""
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32, requires_grad=True).to(device)
    nt = NoiseTunnel(IntegratedGradients(model))
    if target_class is None:
        attr = nt.attribute(X_t, nt_type='smoothgrad', nt_samples=n_samples, stdevs=stdev, n_steps=20)
    else:
        tgt = _to_target_tensor(target_class, X_t.size(0), device)
        attr = nt.attribute(X_t, nt_type='smoothgrad', nt_samples=n_samples, stdevs=stdev,
                            n_steps=20, target=tgt)
    return attr.detach().cpu().numpy()


def attribute_deeplift(
    model: nn.Module,
    X: np.ndarray,
    target_class: Optional[Union[int, np.ndarray]] = None,
    baseline: Optional[np.ndarray] = None,
    device: str = "cpu",
) -> Optional[np.ndarray]:
    """DeepLIFT with zero baseline. Returns None if DeepLIFT fails on this architecture."""
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32, requires_grad=True).to(device)
    bl = torch.zeros_like(X_t) if baseline is None else torch.tensor(baseline, dtype=torch.float32).to(device)
    dl = DeepLift(model)
    try:
        if target_class is None:
            attr = dl.attribute(X_t, baselines=bl)
        else:
            tgt = _to_target_tensor(target_class, X_t.size(0), device)
            attr = dl.attribute(X_t, baselines=bl, target=tgt)
        return attr.detach().cpu().numpy()
    except Exception as e:
        print(f'  DeepLIFT failed: {e}')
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
    """KernelSHAP. For classification with per-instance target_class, selects correct class column."""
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
    raise ValueError(f'KernelSHAP: unexpected shape {sv_arr.shape}')


def attribute_lime(
    predict_fn: Callable,
    X: np.ndarray,
    X_train_background: np.ndarray,
    feature_names: list,
    task: str,
    target_class: Optional[Union[int, np.ndarray]] = None,
    num_features: Optional[int] = None,
    num_samples: int = 2000,
    seed: int = 11,
) -> np.ndarray:
    """LIME tabular attributions. task='regression' or 'classification'."""
    if num_features is None:
        num_features = X.shape[1]
    mode = 'regression' if task == 'regression' else 'classification'
    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train_background, feature_names=feature_names, mode=mode,
        discretize_continuous=False, random_state=seed,
        sample_around_instance=True,
    )
    attrs = np.zeros((X.shape[0], X.shape[1]), dtype=np.float32)
    for i in range(X.shape[0]):
        if mode == 'regression':
            exp = explainer.explain_instance(X[i], predict_fn,
                                             num_features=num_features, num_samples=num_samples)
            for fidx, w in exp.as_map()[0]:
                attrs[i, fidx] = w
        else:
            cls = int(target_class[i] if not np.isscalar(target_class) else target_class)
            exp = explainer.explain_instance(X[i], predict_fn,
                                             num_features=num_features,
                                             num_samples=num_samples, labels=(cls,))
            for fidx, w in exp.as_map()[cls]:
                attrs[i, fidx] = w
    return attrs


def attribute_treeshap(
    model,
    X: np.ndarray,
    target_class: Optional[Union[int, np.ndarray]] = None,
) -> np.ndarray:
    """TreeSHAP for XGBoost models."""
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
    raise ValueError(f'TreeSHAP: unexpected shape {sv_arr.shape}')


def attribute_random(X: np.ndarray, seed: int = 11) -> np.ndarray:
    """Random attribution baseline — N(0,1) noise, shape matches X."""
    return np.random.default_rng(seed).standard_normal(size=X.shape).astype(np.float32)


# ── internal helper ───────────────────────────────────────────────────

def _to_target_tensor(
    target_class: Union[int, np.ndarray],
    n: int,
    device: str,
) -> torch.Tensor:
    if np.isscalar(target_class):
        return torch.tensor([int(target_class)] * n, device=device)
    return torch.tensor(target_class, dtype=torch.long, device=device)
