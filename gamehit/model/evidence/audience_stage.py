from gamehit.model.evidence.local_density import predict_kde
from gamehit.model.evidence import joint_features as jd
from scipy.special import logit as logit
from scipy.special import expit as expit
import numpy as np
import pandas as pd


def predict_raw(raw, base, m):
    assert raw.id.is_unique and base.id.is_unique
    a = jd.clean(raw)
    p = raw.id.map(base.set_index('id').target).to_numpy()
    assert np.isfinite(p).all()
    mask = a[['wish', 'views']].isna().any(axis=1).to_numpy()
    d = predict_kde(m, a)[0]
    q = p.copy()
    q[mask] = expit(logit(np.clip(p[mask], 1e-08, 1 - 1e-08)) + 0.5 * d[mask])
    return pd.DataFrame({'id': raw.id, 'target': q})


