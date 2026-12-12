from itertools import combinations as combinations
import numpy as np


def design(C, prev, y, nonlinear):
    y = np.asarray(y)
    p = np.clip(prev, -3, 3)
    base = np.column_stack([np.ones(len(C)), C, y, p])
    pen = np.r_[0.001, np.full(C.shape[1], 45.0), 2.0, np.full(p.shape[1], 25.0)]
    if not nonlinear or not p.shape[1]:
        return (base, pen)
    Q = np.column_stack([p ** 2 - 1] + [p[:, i] * p[:, j] for i, j in combinations(range(p.shape[1]), 2)] + [p * (y[:, None] - 0.2)])
    return (np.column_stack([base, Q]), np.r_[pen, np.full(Q.shape[1], 150.0)])


