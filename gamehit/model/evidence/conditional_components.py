from gamehit.model.evidence import joint_features as jd
from gamehit.model.evidence import conditional_evidence as ce
import numpy as np

CONFIG = [('components', 300), ('components', 900), ('pattern', 300), ('pattern', 900)]
FIELDS = ['wish', 'views', 'team', 'size', 'price', 'languages']

def components(a, pre, models):
    C, N, Z, M, G = jd.parts(a, pre)
    N = N[:, :6]
    M = M[:, :6]
    out = np.zeros((len(a), 6, 2))
    marg = out.copy()
    surprise = out.copy()
    for gg, (B, V) in zip([-0.5, 0.5], models[2][1]):
        for lab in [0, 1]:
            mu = np.column_stack([np.ones(len(a)), C, np.full(len(a), lab)]) @ B
            E = N - mu
            for pattern in np.unique(M[G == gg], axis=0):
                ix = (G == gg) & np.all(M == pattern, axis=1)
                cols = np.flatnonzero(pattern)
                if not len(cols):
                    continue
                cv = V[lab][np.ix_(cols, cols)]
                P = np.linalg.inv(cv)
                D = E[ix][:, cols]
                prec = P.diagonal()
                res = D @ P / np.sqrt(prec)
                v = -0.5 * (res ** 2 - np.log(prec))
                out[np.ix_(ix, cols, [lab])] = v[:, :, None]
                m = -0.5 * (D ** 2 / cv.diagonal() + np.log(cv.diagonal()))
                marg[np.ix_(ix, cols, [lab])] = m[:, :, None]
                surprise[np.ix_(ix, cols, [lab])] = res[:, :, None]
    return (np.clip(out[:, :, 1] - out[:, :, 0], -8, 8), np.clip(marg[:, :, 1] - marg[:, :, 0], -8, 8), np.clip(surprise[:, :, 0], -5, 5))


def design(a, z, E, P, Q, S):
    F = ce.block(a, z, E)
    M = a[FIELDS].isna().to_numpy(float)
    g = a.indie.to_numpy() - 0.5
    d = P - Q
    X = np.column_stack([P, d, P * g[:, None], d * g[:, None]])
    Y = np.column_stack([P * M[:, 0:1], P * M[:, 1:2], P * M[:, 2:].any(1)[:, None], d * M[:, 0:1], d * M[:, 1:2], d * M[:, 2:].any(1)[:, None]])
    return (F, X, Y)


def predict(m, a):
    z = ce.compact_predict(m['base'], a)
    E = jd.evidence(a, m['pre'], m['models'])
    P, Q, S = components(a, m['pre'], m['models'])
    F, X, Y = design(a, z, E, P, Q, S)
    return np.array([ce.correction(h, X if kind == 'components' else np.column_stack([X, Y])) for h, (kind, r) in zip(m['heads'], CONFIG)])


