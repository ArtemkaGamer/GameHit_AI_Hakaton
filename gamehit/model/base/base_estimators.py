from gamehit.model.base.preprocessing import clean
from gamehit.model.base.preprocessing import design
from scipy.special import ndtr as ndtr
from gamehit.model.base.preprocessing import cat_features
import numpy as np


def predict_model(m, x):
    if m['kind'] == 'cat':
        return m['model'].predict_proba(cat_features(x))[:, 1]
    a = design(x, m['mode'], m['budget']).reindex(columns=m['cols'], fill_value=0)
    A = a.copy()
    for g, imp in m['imps'].items():
        mask = a.indie == g if g != -1 else np.ones(len(a), bool)
        if mask.any():
            A.loc[mask] = imp.transform(a.loc[mask])
    if m['kind'] == 'target':
        for c, sp in m['spl'].items():
            v = sp.transform(A[[c]])
            for k in range(v.shape[1]):
                A[c + '_spl' + str(k)] = v[:, k]
        A['free'] = (A.price == 0).astype(float)
        if m['style'] == 'focus_group':
            A['price_indie'] = A.price * A.indie
            A['price_nonindie'] = A.price * (1 - A.indie)
            A['wish_indie'] = A.wish * A.indie
            A['views_indie'] = A.views * A.indie
        return m['model'].predict_proba(A[m['selected']])[:, 1]
    if m['kind'] == 'probit':
        if m['extra'] == 'missing':
            for k in m['selected']:
                if k.endswith('_missing'):
                    A[k] = x[k[:-8]].isna().astype(float)
        a = np.c_[np.ones(len(A)), m['sc'].transform(A[m['selected']])]
        w = m['w']
        z = a @ w[:a.shape[1]]
        if m['hetero']:
            z /= np.sqrt(1 + x[['wish', 'views']].isna().to_numpy(dtype=float) @ np.exp(w[a.shape[1]:]))
        return ndtr(z)
    raise ValueError('Unknown model type')


def predict(bundle, raw):
    expected = bundle['columns']
    missing = set(expected) - set(raw.columns)
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    x = clean(raw[expected])
    p = np.zeros(len(x))
    for k, w in bundle['weights'].items():
        p += w * np.mean([predict_model(m, x) for m in bundle['models'][k]], axis=0)
    return np.clip(p, 0, 1)


