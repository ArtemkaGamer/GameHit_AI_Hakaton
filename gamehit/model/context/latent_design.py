import numpy as np
from gamehit.model.context import ranking_correction as cf


def design(a, d):
    X, names, ty, E, T = cf.tv.design(a, d)
    Y = E[:, T == 'context']
    X = np.column_stack([X, Y])
    return (X, names, ty, Y.shape[1])


