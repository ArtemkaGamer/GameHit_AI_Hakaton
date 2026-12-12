import numpy as np
from gamehit.model.base import extended_features as old
from gamehit.model.base import sampled_likelihood as it

CATS = ['Action', 'Adventure', 'Horror', 'Platformer', 'Puzzle', 'RPG', 'Racing', 'Shooter', 'Simulation', 'Sports', 'Strategy', 'Survival']

def base_features(a, d):
    Z, names = old.features(a, d, 3)
    m = Z.mean(1)
    sd = Z.std(1)
    cols = ['wish', 'views', 'team', 'team_indie', 'price', 'size']
    return (np.column_stack([m, sd[:, [names.index(c) for c in cols]]]), names + ['unc_' + c for c in cols])


def auxiliary(a, d):
    o = it.samples(a, d)
    g = a.indie.to_numpy()
    yr = a.year.fillna(2020).to_numpy()
    known = a.year.notna().to_numpy()
    w = np.log(np.maximum(o['wish'], 0.05))
    v = np.log(np.maximum(o['views'], 0.05))
    ratio = w - v
    f = []
    names = []
    types = []

    def add(n, z, t):
        names.append(n)
        types.append(t)
        f.append(np.broadcast_to(z, (len(a),)))
    add('year_trend', (yr - 2019) * known / 5, 'year')
    for c in [2013, 2016, 2019, 2022, 2025]:
        add('year_smooth_' + str(c), np.exp(-0.5 * ((yr - c) / 1.5) ** 2) * known, 'year')
    for c in range(2012, 2026):
        add('year_' + str(c), (yr == c) * known, 'cohort')
    for c in [-3, -2, -1, 0, 1]:
        z = np.exp(-0.5 * ((ratio - c) / 0.65) ** 2).mean(1)
        add('engagement_' + str(c), z, 'engage')
        add('engagement_indie_' + str(c), z * (g - 0.5), 'engage_int')
    for c in CATS:
        z = (o['genre'] == c).mean(1)
        add('genre_indie_' + c, z * (g - 0.5), 'segment')
        add('genre_multi_' + c, z * (a.multi.to_numpy() - 0.5), 'segment')
        add('genre_early_' + c, z * (a.early.to_numpy() - 0.5), 'segment')
    for c in [3, 7, 12, 16, 18]:
        add('age_' + str(c), a.age.to_numpy() == c, 'segment')
        add('age_indie_' + str(c), (a.age.to_numpy() == c) * (g - 0.5), 'segment')
    for c in [1, 3, 5, 8, 12, 18, 24]:
        z = np.exp(-0.5 * ((o['languages'] - c) / 2.0) ** 2).mean(1)
        add('locale_' + str(c), z, 'segment')
        add('locale_indie_' + str(c), z * (g - 0.5), 'segment')
    return (np.column_stack(f), names, np.array(types))


def predict_deltas(m, b):
    X, _ = base_features(b, m['d'])
    E, _, _ = auxiliary(b, m['d'])
    A = (X - m['mu']) / m['sd']
    z = A @ m['w']
    return np.array([np.column_stack([A, (E[:, sel] - em) / es]) @ W - z for sel, em, es, W in m['models']])


