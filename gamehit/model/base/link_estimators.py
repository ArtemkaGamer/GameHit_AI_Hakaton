from gamehit.model.base.preprocessing import design
from scipy.special import expit as expit
from scipy.special import ndtr as ndtr
import numpy as np


def transform(A, x, style):
    g = A.indie
    d = A[['wish', 'views', 'multi', 'early', 'controller', 'indie', 'team', 'size', 'price'] + [c for c in A if c.startswith('genre_')]].copy()
    d['price2'] = A.price ** 2
    d['free'] = (A.price < 0.1).astype(float)
    if style in ['group', 'rich', 'inter']:
        d['price_indie'] = A.price * g
        d['price2_indie'] = A.price ** 2 * g
        d['team_indie'] = A.team * g
        d['size_indie'] = A['size'] * g
    if style in ['rich', 'inter']:
        d['budget'] = np.log1p(x.budget).fillna(0)
        d['budget_known'] = x.budget.notna().astype(float)
        d['budget_indie'] = d.budget * g
        d['budget_known_indie'] = d.budget_known * g
        d['wish_missing'] = x.wish.isna().astype(float)
        d['views_missing'] = x.views.isna().astype(float)
    if style == 'inter':
        for c in ['wish', 'views', 'multi', 'early', 'controller']:
            d[c + '_indie'] = A[c] * g
        d['wish2'] = A.wish ** 2
        d['views2'] = A.views ** 2
        d['wv'] = A.wish * A.views
    return d


def power_x(a, power):
    a = a.copy()
    if power != 0:
        for c in ['wish', 'views']:
            a[c] = np.expm1(((a[c] + 1) ** power - 1) / power)
    return a


def predict_new(m, x):
    a = design(power_x(x, m['power']), 'log1p', False).reindex(columns=m['cols'], fill_value=0)
    A = a.copy()
    for g, imp in m['imps'].items():
        mask = a.indie == g
        if mask.any():
            A.loc[mask] = imp.transform(a.loc[mask])
    b = transform(A, x, m['style']).reindex(columns=m['selected'], fill_value=0)
    b = np.c_[np.ones(len(b)), m['sc'].transform(b)]
    w = m['w']
    z = b @ w[:b.shape[1]]
    if m['link'] == 'probitH':
        z /= np.sqrt(1 + x[['wish', 'views']].isna().to_numpy(float) @ np.exp(w[b.shape[1]:]))
    return ndtr(z) if m['link'].startswith('probit') else expit(z)


