from gamehit.model.evidence import joint_features as jd
from gamehit.model.evidence import economic_projection as ep
from itertools import combinations as combinations
import numpy as np
from scipy.special import logit as logit
from gamehit.model.evidence import projection_plus as pp


def design(a, pre, mode):
    X = ep.design(a, pre)
    if mode != 2:
        return X
    C, N, Z, M, G = jd.parts(a, pre)
    h = np.column_stack([Z[:, :2], G])
    mask = ~M[:, 2:6]
    pairs = np.column_stack([mask[:, i] * mask[:, j] for i, j in combinations(range(4), 2)])
    return np.column_stack([X, (h[:, None, :] * pairs[:, :, None]).reshape(len(a), -1)])


def predict(m, a):
    pre, base, mode, h = m
    p = jd.lrpred(base, jd.features(a, pre))
    q = pp.pred(h, design(a, pre, mode))
    return np.clip(logit(np.clip(q, 1e-08, 1 - 1e-08)) - logit(np.clip(p, 1e-08, 1 - 1e-08)), -2, 2)


