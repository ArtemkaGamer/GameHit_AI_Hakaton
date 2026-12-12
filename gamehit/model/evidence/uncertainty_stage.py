from gamehit.model.evidence import joint_features as jd
from scipy.special import logit as logit
from gamehit.model.evidence import latent_uncertainty as lu
from scipy.special import expit as expit
from gamehit.model.evidence import conditional_components as cc
import numpy as np
import pandas as pd

FIELDS = ['wish', 'views', 'team', 'size', 'price', 'languages']

def predict_raw(raw, base, m):
    assert raw.id.is_unique and base.id.is_unique
    a = jd.clean(raw)
    p = raw.id.map(base.set_index('id').target).to_numpy()
    assert np.isfinite(p).all()
    mask = a[FIELDS[2:]].isna().any(axis=1).to_numpy() & ~a[FIELDS[:2]].isna().any(axis=1).to_numpy()
    q = p.copy()
    if mask.any():
        b = a.iloc[np.flatnonzero(mask)]
        c = cc.predict(m['components'], b)[0]
        d = lu.predict(m['latent'], b)[0][0]
        q[mask] = expit(logit(p[mask]) + 0.5 * c + d)
    return pd.DataFrame({'id': raw.id, 'target': q})


