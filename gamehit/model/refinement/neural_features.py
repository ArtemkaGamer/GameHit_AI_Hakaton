from gamehit.model.evidence import joint_features as jd
import numpy as np


def features(a, pre, knots):
    C, N, Z, M, G = jd.parts(a, pre)
    g = a.indie.to_numpy(int)
    r = jd.rawnum(a)
    Q = np.zeros_like(Z)
    for h in (0, 1):
        for k in range(7):
            ix = (g == h) & M[:, k]
            u, v = knots[h, k]
            Q[ix, k] = np.interp(r[ix, k], u, v)
    return np.column_stack([np.clip(Z, -4, 4), Q, M.astype(float), G, C]).astype(np.float32)


