import numpy as np

from gamehit.model.base import base_estimators
from gamehit.model.base import compact_features
from gamehit.model.base import density_features
from gamehit.model.base import extended_features
from gamehit.model.base import latent_gaussian
from gamehit.model.base import link_estimators
from gamehit.model.base import missing_patterns
from gamehit.model.base import sampled_likelihood
from gamehit.model.base.preprocessing import clean


def predict_missing_ensemble(bundle, raw):

    x = clean(raw[bundle['columns']])
    base = base_estimators.predict(bundle['old'], raw)
    link = np.mean([link_estimators.predict_new(m, x) for m in bundle['new']], axis=0)
    missing = np.mean([missing_patterns.predict(m, x) for m in bundle['missing']], axis=0)
    return .30 * base + .35 * link + .35 * missing


def predict_marginal_ensemble(bundle, raw):
    x = clean(raw[bundle['base']['columns']])
    base = predict_missing_ensemble(bundle['base'], raw)
    heads = {
        key: np.mean([fn(m, x) for m in bundle['new'][key]], axis=0)
        for key, fn in (
            ('latent', latent_gaussian.predict),
            ('integrated', sampled_likelihood.predict),
            ('density', density_features.predict),
        )
    }
    weights = {'latent': .16, 'integrated': .24, 'density': .05}
    return .55 * base + sum(weights[key] * heads[key] for key in heads)


def predict_compact_ensemble(bundle, raw):
    base = predict_marginal_ensemble(bundle['marginal_ensemble'], raw)
    a = clean(raw)
    compact = np.mean([
        sampled_likelihood.predict(m, a, compact_features.features)
        for m in bundle['compact']
    ], axis=0)
    return .7 * base + .3 * compact


def predict(bundle, raw):
    base = predict_compact_ensemble(bundle['compact_ensemble'], raw)
    a = clean(raw)
    extended = np.mean([
        sampled_likelihood.predict(m, a, extended_features.features)
        for m in bundle['extended_heads']
    ], axis=0)
    return .7 * base + .3 * extended
