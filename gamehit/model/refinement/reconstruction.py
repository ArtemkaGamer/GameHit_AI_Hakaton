from gamehit.model.evidence import joint_features as jd
from gamehit.model.evidence import latent_uncertainty as lu
import numpy as np


def inputs(a, p, k):
    C, N, Z, M, G = jd.parts(a, p)
    cols = [j for j in range(7) if j != k]
    return np.column_stack([C, G, N[:, cols]])


def design(a, pre, models, kind):
    p, imp = pre
    C, N, Z, M, G = jd.parts(a, p)
    D, V, g = lu.cond(imp, a)
    U = D[:, :6] + D[:, 6:12]
    S = np.sqrt(np.maximum(V.diagonal(axis1=1, axis2=2), 0))
    if kind:
        for k, model in enumerate(models):
            ix = ~M[:, k]
            if ix.any():
                U[ix, k] = 0.5 * U[ix, k] + 0.5 * model.predict(inputs(a, p, k)[ix])
    U = np.clip(U, -6, 6)
    B = jd.features(a, p)
    return np.column_stack([B, U, U * G[:, None], S, U[:, :2] ** 2, U[:, 0] * U[:, 1]])


def predict(m, a):
    return np.array([lr.decision_function(np.clip((design(a, m['pre'], m['models'], k) - mu) / sd, -6, 6)) for k, mu, sd, lr in m['heads']])


