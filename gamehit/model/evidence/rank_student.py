from gamehit.model.evidence import joint_features as jd
from gamehit.model.evidence import economic_projection as ep
from gamehit.model.evidence import pattern_evidence as pe
import numpy as np
from scipy.special import logit as logit
from gamehit.model.evidence import projection_plus as pp


def design(a, pre, knots, mode):
    X = ep.design(a, pre)
    C, N, Z, M, G = jd.parts(a, pre)
    _, R, _, _, _ = pe.transforms(a, pre, 'rank', knots)
    R = np.nan_to_num(R)
    M = M[:, :6]
    ex = [R, R * G[:, None], R ** 2, (R[:, 0] * R[:, 1])[:, None]]
    if mode == 1:
        h = np.column_stack([Z[:, :6], G, R[:, :2]])
        ex.extend([(h[:, None, :] * (~M[:, :2])[:, :, None]).reshape(len(a), -1)])
    return np.column_stack([X, *ex])


def predict(m, a):
    pre, base, knots, mode, h = m
    p = jd.lrpred(base, jd.features(a, pre))
    q = pp.pred(h, design(a, pre, knots, mode))
    return np.clip(logit(np.clip(q, 1e-08, 1 - 1e-08)) - logit(np.clip(p, 1e-08, 1 - 1e-08)), -2, 2)


