import numpy as np
import pandas as pd

BOUNDS = {'year': (2012, 2025), 'team': (1, 500), 'price': (0, 100), 'languages': (1, 40), 'size': (0.01, 500), 'wish': (0, 2000), 'views': (0, 10000), 'budget': (0, 100000)}
COLS = ['id', 'name', 'genre', 'year', 'indie', 'team', 'price', 'multi', 'early', 'controller', 'languages', 'size', 'wish', 'views', 'platform', 'engine', 'age', 'eur', 'gbp', 'budget']
LOG = ['team', 'size', 'wish', 'views', 'budget']
NUM = ['year', 'indie', 'team', 'price', 'multi', 'early', 'controller', 'languages', 'size', 'wish', 'views', 'age', 'budget']

def clean(df):
    x = df.iloc[:, :20].copy()
    x.columns = COLS
    for k, (lo, hi) in BOUNDS.items():
        x[k] = x[k].where(x[k].between(lo, hi))
    return x


def design(x, mode='log', budget=False):
    n = x[NUM].copy()
    if not budget:
        n = n.drop(columns='budget')
    for c in LOG:
        if c in n and mode != 'raw':
            n[c] = np.log(n[c] + (1 if mode == 'log1p' else 0.1))
    return pd.concat([n, pd.get_dummies(x[['genre', 'engine']].fillna('Unknown'), dtype=float)], axis=1)


def cat_features(x, budget=False):
    c = x[['genre', 'engine']].fillna('Unknown').copy()
    n = x[NUM].copy()
    if not budget:
        n = n.drop(columns='budget')
    for k in ['team', 'wish', 'views', 'size']:
        n['log_' + k] = np.log(n[k] + 0.1)
    return pd.concat([n, c], axis=1)


