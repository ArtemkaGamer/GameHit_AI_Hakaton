import numpy as np

BOUNDS = {'year': (2012, 2025), 'team': (1, 500), 'price': (0, 100), 'languages': (1, 40), 'size': (0.01, 500), 'wish': (0, 2000), 'views': (0, 10000), 'budget': (0, 100000), 'controller': (0, 1)}
CAT = ['genre', 'engine', 'age', 'multi', 'early', 'controller']
COLS = ['id', 'name', 'genre', 'year', 'indie', 'team', 'price', 'multi', 'early', 'controller', 'languages', 'size', 'wish', 'views', 'platform', 'engine', 'age', 'eur', 'gbp', 'budget']
NUM = ['wish', 'views', 'team', 'size', 'price', 'languages', 'budget']

def clean(raw):
    a = raw.iloc[:, :20].copy()
    a.columns = COLS
    for c, (lo, hi) in BOUNDS.items():
        a[c] = a[c].where(a[c].between(lo, hi))
    return a


def rawnum(a):
    x = a[NUM].to_numpy(float).copy()
    x[:, :2] = np.log(np.maximum(x[:, :2], 0.05))
    x[:, 2:4] = np.log(x[:, 2:4])
    x[:, 4:] = np.log1p(x[:, 4:])
    return x


def parts(a, pre):
    enc, mu, sd = pre
    g = a.indie.to_numpy(int)
    N = (rawnum(a) - mu[g]) / sd[g]
    C = enc.transform(a[CAT].fillna('missing').astype(str))
    yr = (a.year.fillna(2019).to_numpy() - 2019) / 5
    C = np.column_stack([C, yr, yr ** 2])
    Z = np.nan_to_num(N)
    M = np.isfinite(N)
    G = g - 0.5
    return (C, N, Z, M, G)


def features(a, pre):
    C, N, Z, M, G = parts(a, pre)
    p = a.price.fillna(-1).to_numpy()
    g = G + 0.5
    year = a.year.fillna(2019).to_numpy()
    tier = np.where(g == 1, np.select([p < 1, p < 4, p < 7, p < 12, p < 17], [0, 1, 2, 3, 4], default=5), np.clip(np.round(p / 10), 1, 6) + 5)
    T = np.column_stack([(tier == k) * (p >= 0) for k in range(12)])
    base = np.column_stack([C, G, Z, M.astype(float), Z * G[:, None], Z[:, :5] ** 2, M[:, :5] * G[:, None], T, p == 0, Z[:, 0] * Z[:, 1], np.nan_to_num(a.team.to_numpy()) / np.where(g == 1, 10, 200), np.column_stack([year == k for k in range(2012, 2026)])])
    return base


def evidence(a, pre, out):
    C, N, Z, M, G = parts(a, pre)
    res = []
    for cols, models in out:
        A = N[:, cols]
        valid = np.isfinite(A)
        v = np.zeros((len(a), 2))
        for gg, (B, V) in zip([-0.5, 0.5], models):
            for lab in [0, 1]:
                mu = np.column_stack([np.ones(len(a)), C, np.full(len(a), lab)]) @ B
                for m in np.unique(valid[G == gg], axis=0):
                    ix = (G == gg) & np.all(valid == m, axis=1)
                    if not m.any():
                        continue
                    cv = V[lab][np.ix_(m, m)]
                    E = A[np.ix_(ix, m)] - mu[np.ix_(ix, m)]
                    inv = np.linalg.inv(cv)
                    v[ix, lab] = -0.5 * (np.linalg.slogdet(cv)[1] + np.einsum('ni,ij,nj->n', E, inv, E))
        res.append(np.clip(v[:, 1] - v[:, 0], -12, 12))
    return np.column_stack(res)


def lrpred(m, X):
    mu, sd, lr = m
    return lr.predict_proba(np.clip((X - mu) / sd, -6, 6))[:, 1]


