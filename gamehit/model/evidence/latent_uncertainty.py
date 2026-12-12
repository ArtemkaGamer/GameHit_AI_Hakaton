from scipy.special import logit as logit
from gamehit.model.evidence import joint_features as jd
import numpy as np
from scipy.special import ndtr as ndtr


def cond(m, a):
    pre, models = m
    C, N, Z, M, G = jd.parts(a, pre)
    N = N[:, :6]
    M = M[:, :6]
    mu = N.copy()
    var = np.zeros((len(a), 6, 6))
    D = np.column_stack([np.ones(len(a)), C])
    g = G + 0.5
    for gg, (B, V) in zip([-0.5, 0.5], models):
        U = D @ B
        for pat in np.unique(M[G == gg], axis=0):
            ix = (G == gg) & np.all(M == pat, axis=1)
            q = ~pat
            if not q.any():
                continue
            if pat.any():
                cross = V[np.ix_(q, pat)]
                W = np.linalg.solve(V[np.ix_(pat, pat)], cross.T).T
                mu[np.ix_(ix, q)] = U[np.ix_(ix, q)] + (N[np.ix_(ix, pat)] - U[np.ix_(ix, pat)]) @ W.T
                cv = V[np.ix_(q, q)] - W @ cross.T
            else:
                mu[ix] = U[ix]
                cv = V
            var[np.ix_(ix, q, q)] = cv[None]
    X = np.column_stack([mu * (1 - g[:, None]), mu * g[:, None], C, G, M.astype(float), M * G[:, None], mu[:, :2] ** 2 + var.diagonal(axis1=1, axis2=2)[:, :2], mu[:, 0] * mu[:, 1] + var[:, 0, 1], (a.price.fillna(-1) == 0).astype(float), np.ones(len(a))])
    return (X, var, g)


def predict(m, a):
    model, std, heads = m
    X, V, g = cond(model, a)
    X /= std
    z = []
    for k, w in enumerate(heads):
        q = X @ w
        if k % 2:
            w0 = w[:6] / std[:6]
            w1 = w[6:12] / std[6:12]
            q /= np.sqrt(1 + (1 - g) * np.einsum('i,nij,j->n', w0, V, w0) + g * np.einsum('i,nij,j->n', w1, V, w1))
        z.append(logit(np.clip(ndtr(q), 1e-08, 1 - 1e-08)))
    return (np.array([z[1] - z[0], z[3] - z[2]]), np.array(z))


