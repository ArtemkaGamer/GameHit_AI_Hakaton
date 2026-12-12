from gamehit.model.evidence.joint_features import clean
from gamehit.model.context import latent_design as ll
import numpy as np
from gamehit.model.evidence.joint_features import evidence

NUM = ['wish', 'views', 'team', 'size', 'price', 'languages', 'budget']

def compact_predict(m, a):
    d, mu, sd, w = m
    X, *_ = ll.design(a, d)
    return (X - mu) / sd @ w


def block(a, z, E):
    g = a.indie.to_numpy() - 0.5
    M = a[NUM].isna().to_numpy(float)
    q = np.clip(z, -7, 7)
    f = np.column_stack([np.ones(len(a)), q, E, E * g[:, None], M[:, :2], M[:, :2] * q[:, None], E[:, :2] * M[:, 0:1], E[:, :2] * M[:, 1:2], E[:, 2:] * M[:, 2:6].any(1)[:, None]])
    return f


def correction(m, F):
    mu, sd, w = m
    return np.clip((F - mu) / sd, -6, 6) @ w


def predict(m, a):
    z = compact_predict(m['base'], a)
    E = evidence(a, m['pre'], m['density'])
    F = block(a, z, E)
    D = np.array([w * correction(h, F) for h, (r, w) in zip(m['heads'], m['cfg'])])
    return (z, D)


