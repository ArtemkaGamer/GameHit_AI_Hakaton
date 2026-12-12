import numpy as np
from gamehit.model.evidence import projection_plus as pp
from gamehit.model.evidence import joint_features as jd


def design(a, pre):
    X = pp.matrix(a, pre, 0)
    C, N, Z, M, G = jd.parts(a, pre)
    h = np.column_stack([Z[:, :6], G, Z[:, 0] * G, Z[:, 1] * G])
    mask = ~M[:, 2:6]
    return np.column_stack([X, (h[:, None, :] * mask[:, :, None]).reshape(len(a), -1)])


