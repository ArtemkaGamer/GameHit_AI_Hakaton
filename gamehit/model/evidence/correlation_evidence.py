from gamehit.model.evidence import joint_features as jd
import numpy as np


def predict(m, a):
    pre, models, out = m
    C, N, Z, M, G = jd.parts(a, pre)
    N = N[:, :6]
    M = M[:, :6]
    res = []
    for key, table in out.items():
        vals = a[key].fillna('missing').astype(str).to_numpy()
        base = np.zeros((len(a), 2))
        other = np.zeros((2, len(a), 2))
        for gg, (B, V) in zip([-0.5, 0.5], models):
            for l in [0, 1]:
                U = np.column_stack([np.ones(len(a)), C, np.full(len(a), l)]) @ B
                E = N - U
                for pat in np.unique(M[G == gg], axis=0):
                    ix = (G == gg) & np.all(M == pat, axis=1)
                    cols = np.flatnonzero(pat)
                    if not len(cols):
                        continue
                    cv = V[l][np.ix_(cols, cols)]
                    e = E[ix][:, cols]
                    base[ix, l] = -0.5 * (np.linalg.slogdet(cv)[1] + np.einsum('ni,ij,nj->n', e, np.linalg.inv(cv), e))
                    other[:, ix, l] = base[ix, l][None, :]
                    for cat in np.unique(vals[ix]):
                        if (gg, cat) not in table:
                            continue
                        sel = ix & (vals == cat)
                        e = E[sel][:, cols]
                        for k, arr in enumerate(table[gg, cat]):
                            cv = arr[l][np.ix_(cols, cols)]
                            other[k, sel, l] = -0.5 * (np.linalg.slogdet(cv)[1] + np.einsum('ni,ij,nj->n', e, np.linalg.inv(cv), e))
        res.extend(np.clip(other[:, :, 1] - other[:, :, 0] - (base[:, 1] - base[:, 0])[None, :], -3, 3))
    return np.array(res)


