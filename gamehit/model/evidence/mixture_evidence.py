import numpy as np
from gamehit.model.evidence import joint_features as jd


def masks(a):
    m = a[jd.NUM[:6]].isna().to_numpy()
    am = m[:, :2].any(1)
    return {'all': np.ones(len(a), bool), 'missing': m.any(1), 'audience': am, 'economic': m.any(1) & ~am}


