from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .base import base_ensemble, preprocessing
from .context import cohort_effects, temporal_effects, smooth_temporal, ranking_correction, distilled_stage
from .evidence import (
    joint_features, missing_stage, audience_stage, uncertainty_stage, budget_stage,
    pattern_evidence, rank_evidence, rank_student, mask_transfer,
)
from .refinement import neural_correction, reconstruction

WEIGHTS_DIR = Path(__file__).resolve().parent / 'weights'


def _adjust(probability, delta):

    return np.round(expit(logit(np.clip(probability, 1e-10, 1 - 1e-10)) + delta), 10)


class HitModel:
    def __init__(self):
        self.bundle = joblib.load(WEIGHTS_DIR / 'ensemble.joblib')
        self.studio = joblib.load(WEIGHTS_DIR / 'studio_correction.joblib')
        self.neural = joblib.load(WEIGHTS_DIR / 'neural_correction.joblib')
        self.reconstruction = joblib.load(WEIGHTS_DIR / 'reconstruction.joblib')
        self.columns = self.bundle['columns']

    def prepare(self, records):
        raw = records.copy().reset_index(drop=True)
        if 'id' not in raw:
            raw['id'] = [f'NEW{i+1}' for i in range(len(raw))]
        if not raw.id.is_unique or raw.id.isna().any():
            raise ValueError('IDs must be unique and nonmissing')
        for col in ('Инди-игра', 'Многопользовательский режим', 'Ранний доступ'):
            if col not in raw or not raw[col].isin([0, 1]).all():
                raise ValueError(f'{col}: use 0 or 1')
        for col in self.columns:
            if col not in raw:
                raw[col] = np.nan
        for col in ('Название игры', 'Жанр', 'Игровой движок', 'Платформа'):
            raw[col] = raw[col].astype(object)
        raw['Платформа'] = raw['Платформа'].fillna('Steam')
        if not raw['Платформа'].eq('Steam').all():
            raise ValueError('Only Steam was represented in training data')
        return raw[self.columns]

    def _base_probability(self, raw):
        b = self.bundle
        a = preprocessing.clean(raw)
        p = base_ensemble.predict(b['base_ensemble'], raw)
        z = logit(np.clip(p, 1e-7, 1 - 1e-7)) + .25 * cohort_effects.predict_deltas(b['cohort_effects'], a)[0]
        _, delta = temporal_effects.predict_time(b['temporal_effects'], a)
        z = logit(np.clip(expit(z), 1e-7, 1 - 1e-7)) + delta[0]
        _, delta = smooth_temporal.predict_smooth(b['smooth_temporal'], a)
        p = expit(logit(np.clip(expit(z), 1e-7, 1 - 1e-7)) + delta[0])
        z = logit(np.clip(p, 1e-7, 1 - 1e-7))
        return np.round(expit(z + .25 * ranking_correction.corrections(b['ranking_correction'], a, z)[0]), 10)

    def predict(self, records):
        raw = self.prepare(records)
        b = self.bundle
        p = pd.DataFrame({'id': raw.id, 'target': self._base_probability(raw)})

        for key, stage in (
            ('distillation', distilled_stage), ('missing_evidence', missing_stage), ('audience_density', audience_stage),
            ('uncertainty', uncertainty_stage), ('budget_covariance', budget_stage),
        ):
            p = stage.predict_raw(raw, p, b['stages'][key])
            p.target = p.target.round(10)
        a = joint_features.clean(raw)
        p.target = _adjust(p.target.to_numpy(), pattern_evidence.delta(b['pattern_evidence'], a))
        p.target = _adjust(p.target.to_numpy(), rank_evidence.delta(b['rank_evidence'], b['pattern_evidence']['rank'], a))
        missing = a[joint_features.NUM[:6]].isna().to_numpy()
        p.target = _adjust(p.target.to_numpy(), .25 * rank_student.predict(b['audience_transfer'], a) * missing[:, :2].any(1))
        p.target = _adjust(p.target.to_numpy(), .5 * mask_transfer.predict(b['economic_transfer'], a) * (missing.any(1) & ~missing[:, :2].any(1)))
        pre, mu, sd, w, sparse = self.studio
        features = joint_features.features(a, pre)
        x = np.column_stack([np.ones(len(a)), np.clip((features - mu) / sd, -6, 6)])
        p.target = _adjust(p.target.to_numpy(), .25 * np.clip(x @ (sparse - w), -2, 2) * (a.indie.to_numpy() == 0))
        _, delta = neural_correction.predict(self.neural, a)
        p.target = _adjust(p.target.to_numpy(), .1 * delta[5] * missing.any(1))
        z = reconstruction.predict(self.reconstruction, a)
        p.target = _adjust(p.target.to_numpy(), .5 * (z[2] - z[0]) * missing.any(1))
        if not np.isfinite(p.target).all():
            raise ValueError('Non-finite score')
        return p
