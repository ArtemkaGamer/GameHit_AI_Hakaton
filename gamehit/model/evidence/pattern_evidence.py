import numpy as np
from gamehit.model.evidence import joint_features as jd
from scipy.special import ndtri as ndtri


def transforms(a, pre, kind, knots=None):
    C, N, Z, M, G = jd.parts(a, pre)
    N = N[:, :6].copy()
    if kind == 'rank':
        if knots is None:
            knots = {}
            for gg in [-0.5, 0.5]:
                for k in range(6):
                    v = N[(G == gg) & np.isfinite(N[:, k]), k]
                    q = np.linspace(0.005, 0.995, 199)
                    u = np.quantile(v, q)
                    u, ind = np.unique(u, return_index=True)
                    knots[gg, k] = (u, ndtri(q[ind]))
        for gg in [-0.5, 0.5]:
            for k in range(6):
                ix = (G == gg) & np.isfinite(N[:, k])
                u, v = knots[gg, k]
                N[ix, k] = np.interp(N[ix, k], u, v)
    elif kind == 'count':
        if knots is None:
            raw = a[['team', 'languages']].to_numpy(float)
            raw = np.sqrt(raw)
            knots = {gg: (np.nanmean(raw[G == gg], axis=0), np.maximum(np.nanstd(raw[G == gg], axis=0), 0.1)) for gg in [-0.5, 0.5]}
        for gg in [-0.5, 0.5]:
            ix = G == gg
            mu, sd = knots[gg]
            N[np.ix_(ix, [2, 5])] = (np.sqrt(a.loc[ix, ['team', 'languages']].to_numpy(float)) - mu) / sd
    return (C, N, M[:, :6], G, knots)


def predict(m, a):
    pre, kind, knots, out = m
    C, N, M, G, _ = transforms(a, pre, kind, knots)
    F = np.zeros((len(a), 2))
    P = F.copy()
    codes = M @ 2 ** np.arange(6)
    for gg, (B, V, marg) in zip([-0.5, 0.5], out):
        for bits in np.unique(codes[G == gg]):
            if bits == 0:
                continue
            ix = (G == gg) & (codes == bits)
            pat = M[ix][0]
            n = N[ix][:, pat]
            b, v = marg.get(bits, (B[:, pat], V[:, pat][:, :, pat]))
            for l in [0, 1]:
                D = np.column_stack([np.ones(ix.sum()), C[ix], np.full(ix.sum(), l)])
                cv = V[l][np.ix_(pat, pat)]
                e = n - D @ B[:, pat]
                P[ix, l] = -0.5 * (np.linalg.slogdet(cv)[1] + np.einsum('ni,ij,nj->n', e, np.linalg.inv(cv), e))
                e = n - D @ b
                cv = v[l]
                F[ix, l] = -0.5 * (np.linalg.slogdet(cv)[1] + np.einsum('ni,ij,nj->n', e, np.linalg.inv(cv), e))
    return (np.clip(F[:, 1] - F[:, 0], -12, 12), np.clip(P[:, 1] - P[:, 0], -12, 12))


def delta(model, a):
    _, p = predict(model['log'], a)
    f, _ = predict(model['rank'], a)
    return 0.5 * np.clip(f - p, -3, 3) * a[jd.NUM[:6]].isna().any(axis=1).to_numpy()


