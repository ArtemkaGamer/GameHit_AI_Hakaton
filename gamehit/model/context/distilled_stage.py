from gamehit.model.context.audience_distillation import predict_distill
from gamehit.model.context import ranking_correction as cf
from scipy.special import logit as logit
from scipy.special import expit as expit
from gamehit.model.context.field_distillation import predict_fields
import numpy as np
import pandas as pd


def predict_raw(raw, base, model):
    assert raw.id.is_unique and base.id.is_unique
    a = cf.clean(raw)
    p = raw.id.map(base.set_index('id').target).to_numpy()
    assert np.isfinite(p).all()
    _, u = predict_distill(*model['audience'], a)
    _, v = predict_fields(*model['fields'], a)
    delta = 0.25 * u[1] + v[1, 3:, :].sum(0)
    q = np.where(delta == 0, p, expit(logit(np.clip(p, 1e-08, 1 - 1e-08)) + delta))
    return pd.DataFrame({'id': raw.id, 'target': q})


