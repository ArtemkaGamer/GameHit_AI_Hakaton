from gamehit.model.evidence import correlation_evidence as co
from gamehit.model.evidence import joint_features as jd
from scipy.special import logit as logit
from scipy.special import expit as expit
from gamehit.model.evidence.mixture_evidence import masks
from gamehit.model.evidence import budget_crossfit as bc
import numpy as np
import pandas as pd


def predict_raw(raw, base, model):
    a = jd.clean(raw)
    p = raw.id.map(base.set_index('id').target).to_numpy()
    assert np.isfinite(p).all()
    q = p.copy()
    mask = masks(a)['economic']
    known = a.budget.notna().to_numpy()
    if known.any():
        q[known] = expit(logit(p[known]) + 0.5 * bc.predict_cf(model['budget'], a.iloc[np.flatnonzero(known)])[1])
    q = np.round(q, 10)
    if mask.any():
        q[mask] = expit(logit(q[mask]) + 0.5 * co.predict(model['covariance'], a.iloc[np.flatnonzero(mask)])[0])
    return pd.DataFrame({'id': raw.id, 'target': q})


