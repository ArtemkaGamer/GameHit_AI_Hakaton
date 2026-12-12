from gamehit.model.base.preprocessing import design
from gamehit.model.base import link_estimators as v2
from scipy.special import expit as expit
import numpy as np


def transform(A, x, price_style):
    d = v2.transform(A, x, 'rich')
    if price_style == 'tier':
        g = A.indie.to_numpy()
        p = A.price.to_numpy()
        p1 = np.array([0, 2.99, 4.99, 9.99, 14.99, 19.99])
        p0 = np.array([9.99, 19.99, 29.99, 39.99, 49.99, 59.99])
        tier = np.where(g == 1, p1[np.abs(p[:, None] - p1).argmin(axis=1)], p0[np.abs(p[:, None] - p0).argmin(axis=1)])
        for c in [0, 2.99, 4.99, 9.99, 14.99, 19.99, 29.99, 39.99, 49.99, 59.99]:
            d['tier_' + str(c)] = (tier == c).astype(float)
    if price_style == 'logprice':
        d['log_price'] = np.log1p(A.price.clip(lower=0))
        d['log_price_indie'] = d.log_price * A.indie
    if price_style == 'teamraw':
        d['teamraw'] = np.expm1(A.team)
        d['teamraw_indie'] = d.teamraw * A.indie
    return d


def predict(models, b):
    p = np.zeros(len(b))
    for m in models:
        idx = (b[['wish', 'views']].notna().to_numpy() == m['mask']).all(axis=1)
        if not idx.any():
            continue
        bb = b.loc[idx].copy()
        for c in m['drop']:
            bb[c] = 0.0
        a = design(v2.power_x(bb, m['power']), 'log1p', False).reindex(columns=m['cols'], fill_value=0)
        A = a.copy()
        for g, imp in m['imps'].items():
            mask = a.indie == g
            if mask.any():
                A.loc[mask] = imp.transform(a.loc[mask])
        z = transform(A, bb, m['price']).reindex(columns=m['selected'], fill_value=0)
        z = np.c_[np.ones(len(z)), m['sc'].transform(z)] @ m['w']
        p[idx] = expit(z) if m['link'] == 'logit' else __import__('scipy').special.ndtr(z)
    return p


