import numpy as np
from scipy.special import ndtr as ndtr
from scipy.special import expit as expit

CATS = ['Action', 'Adventure', 'Horror', 'Platformer', 'Puzzle', 'RPG', 'Racing', 'Shooter', 'Simulation', 'Sports', 'Strategy', 'Survival']
CONT = ['wish', 'views', 'team', 'size', 'price', 'controller', 'languages']

def numeric(x, power, raw):
    a = x[CONT].to_numpy(float).copy()
    for k in [0, 1]:
        z = np.log(np.maximum(a[:, k], 0.05))
        a[:, k] = z if power == 0 else np.expm1(power * z) / power
    if not raw:
        a[:, 2] = np.log(a[:, 2])
    a[:, 3] = np.log(a[:, 3])
    return a


def cond(a, mu, cov):
    t = a.copy()
    v = np.zeros((len(a), a.shape[1], a.shape[1]))
    masks = np.isfinite(a)
    for m in np.unique(masks, axis=0):
        if m.all():
            continue
        ix = np.all(masks == m, axis=1)
        q = ~m
        co = cov[np.ix_(q, m)]
        w = np.linalg.solve(cov[np.ix_(m, m)], co.T).T
        t[np.ix_(ix, q)] = mu[q] + (a[np.ix_(ix, m)] - mu[m]) @ w.T
        v[np.ix_(ix, q, q)] = cov[np.ix_(q, q)] - w @ co.T
    return (t, v)


def transform(x, dis, power, raw, mode):
    a = numeric(x, power, raw)
    t = np.empty_like(a)
    v = np.zeros((len(x), 7, 7))
    g = x.indie.to_numpy()
    n = len(x)
    for k, (mu, cov) in enumerate(dis):
        ix = g == k
        if ix.any():
            t[ix], v[ix] = cond(a[ix], mu, cov)
    F = []
    J = []
    names = []

    def add(name, z, j=None):
        names.append(name)
        F.append(z)
        J.append(np.zeros((n, 7)) if j is None else j)
    add('intercept', np.ones(n))
    for i, c in enumerate(CONT):
        j = np.zeros((n, 7))
        j[:, i] = 1
        add(c, t[:, i], j)
    for c in ['indie', 'multi', 'early']:
        add(c, x[c].to_numpy(float))
    for c in CATS:
        add(c, (x.genre == c).to_numpy(float))
    p = t[:, 4]
    j = np.zeros((n, 7))
    j[:, 4] = 2 * p
    add('price2', p * p + v[:, 4, 4], j)
    add('free', (x.price == 0).to_numpy(float))
    for i, c in [(4, 'price'), (2, 'team'), (3, 'size')]:
        j = np.zeros((n, 7))
        j[:, i] = g
        add(c + '_indie', t[:, i] * g, j)
    j = np.zeros((n, 7))
    j[:, 4] = 2 * p * g
    add('price2_indie', (p * p + v[:, 4, 4]) * g, j)
    known = x.budget.notna().to_numpy(float)
    add('budget_known', known)
    add('budget_known_indie', known * g)
    br = (np.log1p(x.budget).fillna(0).to_numpy() - np.log1p(x.team).fillna(0).to_numpy() - np.log(40)) * known
    add('budget_per_dev', br)
    add('budget_per_dev_indie', br * g)
    if mode == 'hetero':
        for i in [0, 1]:
            j = np.zeros((n, 7))
            j[:, i] = g
            add(CONT[i] + '_indie', t[:, i] * g, j)
    return (np.stack(F, 1), np.stack(J, 1), v, names)


def predict(m, b):
    Z, K, v, _ = transform(b, m['dis'], m['power'], m['raw'], m['mode'])
    Z = (Z - m['mu']) / m['sd']
    K = K / m['sd'][None, :, None]
    k = Z.shape[1]
    w = m['w']
    u = np.einsum('nki,k->ni', K, w[:k])
    s2 = np.einsum('ni,nij,nj->n', u, v, u) + (np.exp(w[k] * b.indie.to_numpy()) if m['mode'] == 'hetero' else 1)
    z = Z @ w[:k] / np.sqrt(np.maximum(s2, 1e-06))
    return ndtr(z) if m['link'] == 'probit' else expit(z)


