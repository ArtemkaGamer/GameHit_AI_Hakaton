from gamehit.model.evidence import joint_features as jd
import numpy as np


def predict_kde(m, a):
    p, out = m
    C, N, Z, M, G = jd.parts(a, p)
    E = np.zeros((len(a), 2))
    Q = np.zeros((2, len(a), 2))
    for gg, (B, V, models) in zip([-0.5, 0.5], out):
        for lab in [0, 1]:
            mu = np.column_stack([np.ones(len(a)), C, np.full(len(a), lab)]) @ B
            for cols in [[0], [1], [0, 1]]:
                ix = (G == gg) & np.all(M[:, :2] == np.isin([0, 1], cols), axis=1)
                if not ix.any():
                    continue
                A = N[ix][:, cols] - mu[ix][:, cols]
                cv = V[lab][np.ix_(cols, cols)]
                L = np.linalg.cholesky(cv)
                Z = np.linalg.solve(L, A.T).T
                gauss = -0.5 * np.sum(Z ** 2, axis=1) - 0.5 * len(cols) * np.log(2 * np.pi) - np.log(np.diag(L)).sum()
                E[ix, lab] = gauss
                for k, scale in enumerate([1.0, 1.7]):
                    _, mod = models[lab, tuple(cols), scale]
                    q = mod.score_samples(Z) - np.log(np.diag(L)).sum()
                    Q[k, ix, lab] = np.logaddexp(np.log(0.65) + gauss, np.log(0.35) + q)
    return np.clip(Q[:, :, 1] - Q[:, :, 0] - (E[:, 1] - E[:, 0]), -2, 2)


