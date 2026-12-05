"""Prediction-level R1 residual stacking for frontal+lateral (PL) studies.

Architectural invariant:
* **R1 is prediction-level fusion** at the Stage-1 output:
  ``z_f = log p_f^OFF + a_f * log p_f^lateral + b_f`` with ``0 <= a_f <= 3``.
* **Never confuse R1 with feature-level View Fusion**
  (:mod:`merit_cxr.models.fusion.view_fusion`), which fuses anchor and
  auxiliary visual token sequences inside Stage 1 before MHCAC/Q-Former.
* **Missing-lateral invariant**: studies without a paired frontal+lateral view
  keep OFF predictions bit-for-bit untouched.
"""

from __future__ import annotations

import math

import numpy as np

EPS = 1e-7
LAM = 1e-2
A_MAX = 3.0
FOLD_SEED = 16
GATES = ("none", "entropy")


def crossfit_folds(keys: np.ndarray, seed: int = FOLD_SEED) -> np.ndarray:
    """0/1 fold per row: rows sorted by key, ``default_rng(seed).permutation(n) % 2``."""
    keys = np.asarray(keys)
    fold = np.empty(len(keys), dtype=np.int64)
    fold[np.argsort(keys, kind="stable")] = np.random.default_rng(seed).permutation(len(keys)) % 2
    return fold


def _logp(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0))


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def fit_r1_finding(
    base: np.ndarray,
    experts: list[np.ndarray],
    y: np.ndarray,
    lam: float = LAM,
    a_max: float = A_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit ``(a [k], b [3])`` for one finding via L-BFGS-B on log-probabilities."""
    from scipy.optimize import minimize

    k = len(experts)
    if len(y) == 0:
        return np.zeros(k), np.zeros(3)
    X = np.stack(experts, 0) if k else np.zeros((0,) + base.shape)
    onehot = np.eye(3)[np.asarray(y, dtype=int)]
    n = len(y)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = theta[:k], np.r_[0.0, theta[k:]]
        z = base + np.tensordot(a, X, 1) + b if k else base + b
        logz = z - z.max(1, keepdims=True)
        logz = logz - np.log(np.exp(logz).sum(1, keepdims=True))
        loss = -(onehot * logz).sum() / n + lam * float(theta @ theta)
        g = (np.exp(logz) - onehot) / n
        grad = np.r_[[float((g * X[e]).sum()) for e in range(k)], g.sum(0)[1:]] + 2 * lam * theta
        return float(loss), grad

    res = minimize(
        objective,
        np.zeros(k + 2),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, a_max)] * k + [(None, None)] * 2,
    )
    return res.x[:k].copy(), np.r_[0.0, res.x[k:]]


def off_entropy(p_off: np.ndarray) -> np.ndarray:
    """Normalized entropy ``H(p_OFF) / log 3`` in [0, 1] per row of ``[n, 3]``."""
    p = np.clip(np.asarray(p_off, dtype=np.float64), EPS, 1.0)
    return -(p * np.log(p)).sum(-1) / math.log(3.0)


def r1_features(
    p_off: np.ndarray, experts: list[np.ndarray], gate: str = "none"
) -> list[np.ndarray]:
    """Log-probability features for one finding (plain R1 or entropy-gated R1H)."""
    if gate not in GATES:
        raise ValueError(f"gate {gate!r} not in {GATES}")
    logs = [_logp(e) for e in experts]
    if gate == "none":
        return logs
    h = off_entropy(p_off)[:, None]
    return logs + [h * lg for lg in logs]


def apply_r1(
    p_off: np.ndarray, experts: list[np.ndarray], a: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """``[n, 3]`` combined probabilities for one finding; exact ``p_off`` when a=0, b=0."""
    if not np.any(a) and not np.any(b):
        return np.asarray(p_off).copy()
    z = _logp(p_off) + b
    for coef, lp in zip(a, experts, strict=True):
        z = z + coef * _logp(lp)
    return _softmax(z).astype(np.asarray(p_off).dtype)


def apply_r1_gated(
    p_off: np.ndarray,
    experts: list[np.ndarray],
    a: np.ndarray,
    b: np.ndarray,
    gate: str = "none",
) -> np.ndarray:
    """``apply_r1`` for ``gate="none"`` (bit-identical); entropy-gated R1H otherwise."""
    if gate == "none":
        return apply_r1(p_off, experts, a, b)
    if not np.any(a) and not np.any(b):
        return np.asarray(p_off).copy()
    z = _logp(p_off) + b
    for coef, ft in zip(a, r1_features(p_off, experts, gate), strict=True):
        z = z + coef * ft
    return _softmax(z).astype(np.asarray(p_off).dtype)


def r1_apply_params(
    p_off: np.ndarray,
    experts: list[np.ndarray],
    A: np.ndarray,
    B: np.ndarray,
    gate: str = "none",
) -> np.ndarray:
    """Apply per-finding ``(A [F, k], B [F, 3])`` to ``p_off [n, F, 3]``."""
    out = np.asarray(p_off).copy()
    for j in range(out.shape[1]):
        out[:, j] = apply_r1_gated(out[:, j], [e[:, j] for e in experts], A[j], B[j], gate)
    return out


def apply_r1_split(
    p_off: np.ndarray,
    pl_indices: np.ndarray,
    pl_experts: list[np.ndarray],
    A: np.ndarray,
    B: np.ndarray,
    gate: str = "none",
) -> np.ndarray:
    """Apply R1 ONLY on paired frontal+lateral rows; non-PL rows stay OFF bit-for-bit."""
    out = np.asarray(p_off).copy()
    pl_idx = np.asarray(pl_indices, dtype=np.int64)
    if pl_idx.size == 0:
        return out
    out[pl_idx] = r1_apply_params(out[pl_idx], pl_experts, A, B, gate=gate)
    return out


def r1_crossfit(
    p_off: np.ndarray,
    experts: list[np.ndarray],
    labels: np.ndarray,
    fold: np.ndarray,
    lam: float = LAM,
    gate: str = "none",
) -> tuple[np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Out-of-fold R1 probabilities ``[n, F, 3]`` and per-fold ``(A, B)`` parameters."""
    _n, num_findings, _ = p_off.shape
    out = p_off.copy()
    params: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    width = len(experts) * (1 if gate == "none" else 2)
    for f_fit, f_score in ((0, 1), (1, 0)):
        fit_rows, score_rows = fold == f_fit, fold == f_score
        A = np.zeros((num_findings, width))
        B = np.zeros((num_findings, 3))
        for j in range(num_findings):
            m = fit_rows & (labels[:, j] >= 0)
            A[j], B[j] = fit_r1_finding(
                _logp(p_off[m, j]),
                r1_features(p_off[m, j], [e[m, j] for e in experts], gate),
                labels[m, j],
                lam,
            )
            out[score_rows, j] = apply_r1_gated(
                p_off[score_rows, j],
                [e[score_rows, j] for e in experts],
                A[j],
                B[j],
                gate,
            )
        params[f_score] = (A, B)
    return out, params


def r1_trainfit(
    p_off_tr: np.ndarray,
    ex_tr: list[np.ndarray],
    y_tr: np.ndarray,
    p_off_va: np.ndarray,
    ex_va: list[np.ndarray],
    lam: float = LAM,
    gate: str = "none",
) -> tuple[np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Fit R1 on train PL (OOF experts) and apply to every validation PL row."""
    num_findings = p_off_va.shape[1]
    out = p_off_va.copy()
    width = len(ex_tr) * (1 if gate == "none" else 2)
    A = np.zeros((num_findings, width))
    B = np.zeros((num_findings, 3))
    for j in range(num_findings):
        m = y_tr[:, j] >= 0
        A[j], B[j] = fit_r1_finding(
            _logp(p_off_tr[m, j]),
            r1_features(p_off_tr[m, j], [e[m, j] for e in ex_tr], gate),
            y_tr[m, j],
            lam,
        )
        out[:, j] = apply_r1_gated(p_off_va[:, j], [e[:, j] for e in ex_va], A[j], B[j], gate)
    return out, {0: (A, B), 1: (A, B)}
