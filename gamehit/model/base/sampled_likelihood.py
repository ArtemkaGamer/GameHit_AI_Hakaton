import numpy as np
from scipy.linalg import cholesky as cholesky
from scipy.stats import norm as norm
from scipy.special import expit as expit
from scipy.special import ndtr as ndtr

CATS = ['Action', 'Adventure', 'Horror', 'Platformer', 'Puzzle', 'RPG', 'Racing', 'Shooter', 'Simulation', 'Sports', 'Strategy', 'Survival']
COLS = ['wish', 'views', 'team', 'size', 'price', 'controller', 'languages', 'genre']
NQ = 24

def samples(x, dis):
    n = len(x)
    k = NQ
    rng = np.random.default_rng(42)
    u = (np.arange(k) + 0.5) / k
    out = {c: np.repeat(x[c].to_numpy()[:, None], k, 1) for c in COLS}
    g = x.indie.to_numpy()
    a = np.log(x[['wish', 'views']].clip(lower=0.05).to_numpy())
    U = np.array([rng.permutation(u) for _ in range(10)])
    Q = norm.ppf(U)
    for i, d in enumerate(dis):
        idx = g == i
        mu = d['mu']
        cov = d['cov']
        mask = np.isfinite(a)
        for m in [[True, False], [False, True], [False, False]]:
            m = np.array(m)
            ix = idx & np.all(mask == m, axis=1)
            q = ~m
            if not ix.any():
                continue
            if m.any():
                w = np.linalg.solve(cov[np.ix_(m, m)], cov[np.ix_(m, q)]).T
                z = mu[q] + (a[np.ix_(ix, m)] - mu[m]) @ w.T
                vv = cov[np.ix_(q, q)] - w @ cov[np.ix_(m, q)]
            else:
                z = np.tile(mu[q], (ix.sum(), 1))
                vv = cov[np.ix_(q, q)]
            draws = z[:, None, :] + (Q[:q.sum()].T @ cholesky(vv, lower=True).T)[None, :, :]
            for h, j in enumerate(np.flatnonzero(q)):
                out[COLS[j]][ix] = np.exp(draws[:, :, h])
        for j, c in enumerate(COLS[2:], 2):
            ix = idx & x[c].isna().to_numpy()
            emp = d['emp'][c]
            if ix.any():
                out[c][ix] = emp[np.minimum((U[j] * len(emp)).astype(int), len(emp) - 1)]
        ix = idx & x.team.isna().to_numpy() & x.budget.notna().to_numpy()
        if ix.any():
            out['team'][ix] = np.clip(np.exp(np.polyval(d['reg'], np.log(x.budget[ix].to_numpy()))[:, None] + d['res'] * Q[2]), 1 if i else 29, 15 if i else 418)
    return out


def features(x, dis, mode):
    o = samples(x, dis)
    n = len(x)
    k = NQ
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
        add(c, a if mode != 2 else np.log1p(o[c]))
        if mode == 1:
            add(c + '2', (a - 3) ** 2)
    for c in ['team', 'size']:
        add(c, np.log(o[c]))
    add('price', p)
    add('price2', p * p)
    add('free', p == 0)
    add('controller', o['controller'])
    add('languages', o['languages'])
    add('indie', g)
    for c in ['multi', 'early']:
        add(c, x[c].to_numpy()[:, None])
    for c in CATS:
        add(c, o['genre'] == c)
    for c in ['price', 'team', 'size']:
        a = o[c] if c == 'price' else np.log(o[c])
        add(c + '_indie', a * g)
    add('price2_indie', p * p * g)
    known = x.budget.notna().to_numpy()[:, None]
    br = (np.log1p(x.budget).fillna(0).to_numpy()[:, None] - np.log1p(o['team']) - np.log(40)) * known
    add('budget_known', known)
    add('budget_known_indie', known * g)
    add('budget_per_dev', br)
    add('budget_per_dev_indie', br * g)
    if mode == 1:
        for c in ['wish', 'views']:
            add(c + '_indie', np.log(np.maximum(o[c], 0.05)) * g)
    return (np.stack(f, axis=2), names)


def predict(m, b, feature_builder=features):
    Z, _ = feature_builder(b, m['dis'], m['mode'])
    z = (Z - m['mu']) / m['sd'] @ m['w']
    return (expit(z) if m['link'] == 'logit' else ndtr(z)).mean(1)


