from gamehit.model.evidence import joint_features as jd
from gamehit.model.evidence import budget_signal as bs
from gamehit.model.evidence import conditional_evidence as ce
from scipy.special import logit as logit
import numpy as np


def predict_cf(m, a):
    pre, br, base, heads, cal = m
    X, B, U = bs.matrix(a, pre, br)
    z = logit(np.clip(jd.lrpred(base, X), 1e-08, 1 - 1e-08))
    return np.array([ce.correction(h, np.column_stack([np.ones(len(a)), z, B])) - ce.correction(c, np.column_stack([np.ones(len(a)), z])) for h, c in zip(heads, cal)])


