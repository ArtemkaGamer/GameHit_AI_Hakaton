from gamehit.model.evidence import residual_density as rd
import numpy as np
from gamehit.model.evidence import conditional_rank as cr
from gamehit.model.evidence import pattern_evidence as pe


def delta(model, rank, a):
    f, _ = pe.predict(rank, a)
    c, _ = cr.predict(model['conditional_rank'], a)
    d = rd.predict(model['residual'], a)[4]
    m = a[pe.jd.NUM[:6]].isna().to_numpy()
    economic = m.any(1) & ~m[:, :2].any(1)
    return 0.5 * (d + np.clip(c - f, -3, 3)) * economic


