import numpy as np
from gamehit.model.evidence import joint_features as jd


def matrix(a, pre, br):
    C, N, Z, M, G = jd.parts(a, pre)
    x = jd.features(a, pre)
    g = G
    known = M[:, 6]
    d = np.column_stack([np.ones(len(a)), Z[:, 2], Z[:, 0], Z[:, 1], Z[:, 3], Z[:, 4], Z[:, 5], M[:, :6], C])
    b = np.zeros(len(a))
    b[known] = N[known, 6] - br.predict(d[known])
    b = np.clip(b, -4, 4)
    budget = np.column_stack([b, b * g, known * g, b * Z[:, 2], b * Z[:, 0], b * Z[:, 1], b * Z[:, 4], b * ~M[:, 2], b * ~M[:, :2].all(1), known * ~M[:, 2], known * ~M[:, :2].all(1), b * b])
    miss = ~M[:, :6]
    pairs = np.column_stack([miss[:, i] * miss[:, j] for i in range(6) for j in range(i + 1, 6)])
    missX = np.column_stack([pairs, miss * C[:, -2:-1], miss * g[:, None], miss * Z[:, :6], miss.sum(1) ** 2])
    return (x, budget, missX)


