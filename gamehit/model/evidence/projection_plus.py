import numpy as np
from gamehit.model.evidence import joint_features as jd


def matrix(a, pre, mode):
    C, N, Z, M, G = jd.parts(a, pre)
    X = jd.features(a, pre)
    u = np.clip(Z[:, :2], -3, 3)
    v = np.clip(Z[:, 2:6], -3, 3)
    extra = []
    for k in range(2):
        for cut in [-1.0, 0.0, 1.0]:
            h = np.maximum(u[:, k] - cut, 0) * M[:, k]
            extra.extend([h * 0.35, h * G * 0.35])
    if mode == 1:
        for k in range(2):
            extra.extend([u[:, k] * v[:, j] * M[:, k] * M[:, j + 2] * 0.25 for j in range(4)])
            extra.extend([u[:, k] * C[:, j] * M[:, k] * 0.15 for j in range(C.shape[1])])
    return np.column_stack([X, np.array(extra).T])


def pred(h, X):
    from scipy.special import expit
    mu, sd, w = h
    return expit(w[0] + np.clip((X - mu) / sd, -6, 6) @ w[1:])


