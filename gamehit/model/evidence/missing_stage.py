from gamehit.model.evidence import conditional_evidence as ce
from scipy.special import logit as logit
from scipy.special import expit as expit
import numpy as np
import pandas as pd

FIELDS = ['wish', 'views', 'team', 'size', 'price', 'languages']

def predict_raw(raw, base, m):
    assert raw.id.is_unique and base.id.is_unique
    a = ce.clean(raw)
    p = raw.id.map(base.set_index('id').target).to_numpy()
    assert np.isfinite(p).all()
    _, D = ce.predict(m, a)
    mask = a[FIELDS].isna().any(axis=1).to_numpy()
    q = p.copy()
    q[mask] = expit(logit(np.clip(p[mask], 1e-08, 1 - 1e-08)) + D[0, mask])
    return pd.DataFrame({'id': raw.id, 'target': q})


