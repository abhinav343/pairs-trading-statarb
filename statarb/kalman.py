"""Kalman filter for a time-varying hedge ratio.

State:        theta_t = [alpha_t, beta_t],  theta_t = theta_{t-1} + w_t,  w ~ N(0, Q)
Observation:  y_t = alpha_t + beta_t x_t + v_t,                          v ~ N(0, R)

The one-step-ahead forecast error e_t = y_t - (alpha + beta x_t)_{t|t-1} and its variance S_t give a
z-score  z_t = e_t / sqrt(S_t)  that uses only information available before time t.
"""
from __future__ import annotations

import numpy as np


def kalman_hedge(y: np.ndarray, x: np.ndarray, theta0: np.ndarray, P0: np.ndarray | None = None,
                 delta: float = 1e-5, r: float = 1e-3):
    """Run the filter. Returns (alpha_t|t-1, beta_t|t-1, forecast errors e_t, forecast variances S_t).

    ``delta`` sets the state noise Q = delta / (1 - delta) * I (larger = faster-moving hedge ratio).
    """
    n = len(y)
    theta = np.array(theta0, float)
    P = np.eye(2) * 1e-2 if P0 is None else np.array(P0, float)
    Q = delta / (1 - delta) * np.eye(2)
    a_pred, b_pred, err, var = (np.empty(n) for _ in range(4))
    for t in range(n):
        P = P + Q                                   # predict (random-walk state)
        H = np.array([1.0, x[t]])
        a_pred[t], b_pred[t] = theta
        e = y[t] - H @ theta
        S = H @ P @ H + r
        K = P @ H / S
        theta = theta + K * e                       # update
        P = P - np.outer(K, H) @ P
        err[t], var[t] = e, S
    return a_pred, b_pred, err, var
