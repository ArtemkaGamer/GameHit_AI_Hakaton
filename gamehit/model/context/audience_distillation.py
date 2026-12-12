from gamehit.model.context import latent_design as ll
import numpy as np

CFG = [('soft', 100), ('soft+real', 100), ('soft+real', 400)]

def missing(a):
    return a[['wish', 'views']].isna().to_numpy()


def predict_distill(m, out, a):
    X, *_ = ll.design(a, m['d'])
    A = (X - m['mu']) / m['sd']
    z = A @ m['w']
    ds = np.zeros((len(CFG), len(a)))
    mask = missing(a)
    A[:, 0] = 1
    for pat, (keep, models) in out.items():
        ix = np.all(mask == pat, axis=1)
        ds[:, ix] = np.array([A[ix][:, keep] @ w for w in models])
    return (z, ds)


