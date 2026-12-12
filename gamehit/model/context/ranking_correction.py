import numpy as np
from gamehit.model.context import temporal_effects as tv
from gamehit.model.base.preprocessing import clean

CATS = ['Action', 'Adventure', 'Horror', 'Platformer', 'Puzzle', 'RPG', 'Racing', 'Shooter', 'Simulation', 'Sports', 'Strategy', 'Survival']

def features(a, z):
    r = np.clip((z + 1) / 2, -3, 3)
    q = np.tanh(r)
    F = []
    G = []

    def add(x, g):
        F.append(np.asarray(x, float))
        G.append(g)
    add(np.ones(len(a)), 'global')
    add(r, 'global')
    add(q, 'global')
    add(np.exp(-0.5 * r * r), 'global')
    mw = a.wish.isna().to_numpy(float)
    mv = a.views.isna().to_numpy(float)
    g = a.indie.to_numpy() - 0.5
    for x in [mw, mv, mw * mv, a.team.isna(), a.price.isna(), a.genre.isna(), a.budget.notna(), a.languages.isna(), a['size'].isna(), a.controller.isna()]:
        x = np.asarray(x, float)
        add(x, 'quality')
        add(x * r, 'quality')
        add(x * q, 'curve')
    for x in [g, a.multi.to_numpy() - 0.5, a.early.to_numpy() - 0.5, a.controller.fillna(0.5).to_numpy() - 0.5]:
        add(x * r, 'studio')
        add(x * q, 'curve')
    for col, vals in [('genre', CATS), ('age', [3, 7, 12, 16, 18]), ('engine', ['Unity', 'Unreal Engine', 'Godot', 'GameMaker', 'Custom engine', 'Other'])]:
        for v in vals:
            x = (a[col] == v).to_numpy(float)
            add(x * r, 'category')
            add(x * q, 'curve')
    yr = (a.year.fillna(2020).to_numpy() - 2020) / 5
    for x in [yr, yr * g, yr * (a.multi.to_numpy() - 0.5), yr * (a.early.to_numpy() - 0.5)]:
        add(x * r, 'time')
        add(x * q, 'curve')
    diff = np.nan_to_num(np.clip(np.log1p(a.wish.to_numpy()) - np.log1p(a.views.to_numpy()) + 1, -4, 4))
    for x in [diff, np.abs(diff), diff * g]:
        add(x * r, 'discord')
        add(x * q, 'curve')
    return (np.column_stack(F), np.array(G))


def corrections(m, a, z):
    F, _ = features(a, z)
    A = (F - m['mu']) / m['sd']
    return np.array([A[:, ix] @ w for ix, w in m['models']])


