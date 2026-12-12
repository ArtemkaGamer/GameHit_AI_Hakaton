from gamehit.model.base import sampled_likelihood as it
import numpy as np
from gamehit.model.base.preprocessing import clean

CATS = ['Action', 'Adventure', 'Horror', 'Platformer', 'Puzzle', 'RPG', 'Racing', 'Shooter', 'Simulation', 'Sports', 'Strategy', 'Survival']

def features(x, dis, mode):
    o = it.samples(x, dis)
    n = len(x)
    k = it.NQ
    g = x.indie.to_numpy()[:, None]
    p = o['price']
    f = []
    names = []

    def add(name, z):
        names.append(name)
        f.append(np.broadcast_to(z, (n, k)))
    add('intercept', np.ones((n, 1)))
    for c in ['wish', 'views']:
        a = np.log(np.maximum(o[c], 0.05))
        add(c, np.log1p(o[c]) if mode in [0, 2] else a)
        if mode in [1, 3]:
            add(c + '2', (a - 3) ** 2)
            add(c + '_indie', a * g)
    for c in ['team', 'size']:
        a = np.log(o[c])
        add(c, a if c == 'size' else o[c] * (1 - g))
        add(c + '_indie', a * g if c == 'size' else o[c] * g)
    add('price', p)
    add('free', p == 0)
    add('controller', o['controller'])
    add('indie', g)
    for c in ['multi', 'early']:
        add(c, x[c].to_numpy()[:, None])
    for c in CATS:
        add(c, o['genre'] == c)
    add('price_indie', p * g)
    if mode in [0, 1, 3]:
        tiers = np.where(g == 1, np.where(p < 1, 0, np.where(p < 4, 1, np.where(p < 7, 2, np.where(p < 12, 3, np.where(p < 17, 4, 5))))), np.clip(np.round(p / 10), 1, 6) + 5)
        for v in range(12):
            add('tier' + str(v), tiers == v)
        nominal = np.where(g == 1, np.select([p < 1, p < 4, p < 7, p < 12, p < 17], [0, 3, 5, 10, 15], default=20), np.clip(np.round(p / 10), 1, 6) * 10)
        add('price_deviation', p - nominal)
        add('relative_deviation', (p - nominal) / (nominal + 1))
    if mode in [2, 3]:
        add('size2', np.log(o['size']) ** 2)
        add('team2', np.log(o['team']) ** 2)
        add('view_high', np.maximum(np.log(np.maximum(o['views'], 1e-300)) - 5, 0) * (1 - g))
        add('wish_high', np.maximum(np.log(np.maximum(o['wish'], 1e-300)) - 3, 0))
    return (np.stack(f, axis=2), names)


