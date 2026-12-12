import numpy as np
from gamehit.model.context import latent_design as ll

FIELDS = ['team', 'price', 'size', 'genre', 'controller', 'languages']

def predict_fields(m, out, a):
    X, *_ = ll.design(a, m['d'])
    A = (X - m['mu']) / m['sd']
    z = A @ m['w']
    A[:, 0] = 1
    ds = np.zeros((3, len(FIELDS), len(a)))
    for c, (keep, models) in out.items():
        ix = a[c].isna().to_numpy()
        ds[:, FIELDS.index(c), ix] = np.array([A[ix][:, keep] @ w for w in models])
    return (z, ds)


