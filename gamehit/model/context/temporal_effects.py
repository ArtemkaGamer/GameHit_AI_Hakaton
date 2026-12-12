from gamehit.model.context import cohort_effects as c
import numpy as np

CATS = ['Action', 'Adventure', 'Horror', 'Platformer', 'Puzzle', 'RPG', 'Racing', 'Shooter', 'Simulation', 'Sports', 'Strategy', 'Survival']

def design(a, d):
    X, names = c.base_features(a, d)
    Y, _, ty = c.auxiliary(a, d)
    yr = a.year.fillna(2020).to_numpy()
    t = (yr - 2020) / 5
    known = a.year.notna().to_numpy()
    g = a.indie.to_numpy()
    E = []
    T = []

    def add(z, mode):
        E.append(np.asarray(z))
        T.append(mode)
    for group in [0, 1]:
        for k in [2013, 2016, 2019, 2022, 2025]:
            add(np.exp(-0.5 * ((yr - k) / 1.7) ** 2) * known * (g == group), 'context')
    for col in ['multi', 'early', 'controller']:
        add(t * (a[col].fillna(0.5).to_numpy() - 0.5) * known, 'context')
    for genre in CATS:
        add(t * (a.genre == genre).to_numpy() * known, 'context')
    vals = {'wish': X[:, names.index('wish')] - 2.5, 'views': X[:, names.index('views')] - 3.7, 'size': X[:, names.index('size')] - 1.5, 'team': np.log1p(a.team.fillna(12).to_numpy()) - 3, 'price': (X[:, names.index('price')] - 20) / 15, 'languages': (a.languages.fillna(8).to_numpy() - 8) / 5}
    for key, z in vals.items():
        z = np.clip(z, -4, 4)
        add(t * z * known, 'slope')
        add(t * z * known * (g - 0.5), 'slope')
        for k in [2014, 2018, 2022]:
            add(np.exp(-0.5 * ((yr - k) / 2) ** 2) * z * known, 'smooth')
    sel = np.isin(ty, ['year', 'cohort'])
    return (np.column_stack([X, Y[:, sel]]), names, ty[sel], np.column_stack(E), np.array(T))


def predict_time(m, a):
    X, _, _, E, _ = design(a, m['d'])
    A = (X - m['mu']) / m['sd']
    z = A @ m['w']
    B = (E - m['em']) / m['es']
    return (z, np.array([np.column_stack([A, B[:, ix]]) @ w - z for ix, w in m['out']]))


