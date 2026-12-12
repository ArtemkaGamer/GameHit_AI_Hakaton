import numpy as np
from scipy.special import expit as expit

NAMES = ['wish', 'views', 'team', 'size', 'price', 'languages']

def prepnum(x):
    return x[NAMES].to_numpy(float)


def feature(x, models, mode):
    a = prepnum(x)
    out = np.empty_like(a)
    for g, m in enumerate(models):
        idx = x.indie.to_numpy() == g
        if idx.any():
            if mode == 'quantile':
                out[idx] = m.transform(a[idx])
            else:
                out[idx] = a[idx]
                out[np.ix_(idx, [0, 1, 2, 3])] = np.log(np.maximum(a[np.ix_(idx, [0, 1, 2, 3])], 0.05))
    return out


def predict(m, b):
    v = feature(b, m['models'], m['mode'])
    out = np.zeros(len(b))
    masks = np.isfinite(v)
    for g, (both, cat) in enumerate(m['groups']):
        ix = b.indie.to_numpy() == g
        out[ix] = np.log(both[1][2] / both[0][2])
        for mask in np.unique(masks[ix], axis=0):
            idx = ix & np.all(masks == mask, axis=1)
            if not mask.any():
                continue
            for c, (mu, cov, n) in enumerate(both):
                z = v[np.ix_(idx, mask)] - mu[mask]
                cc = cov[np.ix_(mask, mask)]
                ll = -0.5 * (np.linalg.slogdet(cc)[1] + np.einsum('ni,ij,nj->n', z, np.linalg.inv(cc), z))
                out[idx] += (2 * c - 1) * ll
        for col, d in cat:
            out[ix] += b.loc[ix, col].astype(str).map(d).fillna(0).to_numpy()
    return expit(out)


