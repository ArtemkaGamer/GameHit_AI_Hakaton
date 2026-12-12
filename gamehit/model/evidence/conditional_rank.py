import numpy as np
from gamehit.model.evidence import joint_features as jd
from scipy.special import ndtri as ndtri


def transforms(a, pre, kind, knots=None):
    C, N, Z, M, G = jd.parts(a, pre)
    N = N[:, :6].copy()
    cats = a[kind].fillna('missing').astype(str).to_numpy()
    if knots is None:
        knots = {}
        for gg in [-0.5, 0.5]:
            for k in range(6):
                g = (G == gg) & np.isfinite(N[:, k])
                u, c = np.unique(N[g, k], return_counts=True)
                q = (np.cumsum(c) - 0.5 * c) / len(N[g, k])
                knots[gg, k] = (u, q)
                for cat in np.unique(cats[g]):
                    h = g & (cats == cat)
                    v, c = np.unique(N[h, k], return_counts=True)
                    w = (np.cumsum(c) - 0.5 * c) / h.sum()
                    knots[gg, k, cat] = (v, w, h.sum() / (h.sum() + 250.0))
    for gg in [-0.5, 0.5]:
        for k in range(6):
            ix = (G == gg) & np.isfinite(N[:, k])
            u, q = knots[gg, k]
            r = np.interp(N[ix, k], u, q)
            N[ix, k] = ndtri(np.clip(r, 0.003, 0.997))
            orig = (jd.rawnum(a)[:, k] - pre[1][a.indie.to_numpy(int), k]) / pre[2][a.indie.to_numpy(int), k]
            for cat in np.unique(cats[ix]):
                sel = ix & (cats == cat)
                if (gg, k, cat) not in knots:
                    continue
                v, w, alpha = knots[gg, k, cat]
                r = (1 - alpha) * np.interp(orig[sel], u, q) + alpha * np.interp(orig[sel], v, w)
                N[sel, k] = ndtri(np.clip(r, 0.003, 0.997))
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


