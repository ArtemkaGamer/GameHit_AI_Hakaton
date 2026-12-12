import numpy as np
from gamehit.model.base import sampled_likelihood as it
from gamehit.model.context import temporal_effects as tv

CATS = ['Action', 'Adventure', 'Horror', 'Platformer', 'Puzzle', 'RPG', 'Racing', 'Shooter', 'Simulation', 'Sports', 'Strategy', 'Survival']

def blocks(a, d):
    X, names, ty, E, T = tv.design(a, d)
    Y = E[:, T == 'context']
    yr = a.year.to_numpy()
    years = np.arange(2012, 2026)
    Z = (yr[:, None] == years[None, :]).astype(float)
    g = a.indie.to_numpy() - 0.5
    o = it.samples(a, d)
    C = np.column_stack([np.ones(len(a)), g, a.multi.to_numpy() - 0.5, a.early.to_numpy() - 0.5, o['controller'].mean(1) - 0.5] + [(o['genre'] == k).mean(1) for k in CATS])
    K = C.shape[1]
    B = (C[:, :, None] * Z[:, None, :]).reshape(len(a), K * 14)
    return (X, names, ty, Y, B, K)


def predict_smooth(m, a):
    X, _, _, Y, B, K = blocks(a, m['d'])
    A = (np.column_stack([X, Y]) - m['mu']) / m['sd']
    z = A @ m['w']
    return (z, np.array([np.column_stack([A, (B @ M - C0) / Cs]) @ w - z for M, C0, Cs, w in m['models']]))


