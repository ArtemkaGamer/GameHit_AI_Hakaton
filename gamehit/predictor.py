import os
import threading

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd
from .model.engine import HitModel, WEIGHTS_DIR

class Predictor:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._engine = HitModel()
        self.columns = tuple(self._engine.columns)

    def predict(self, records: pd.DataFrame) -> pd.DataFrame:
        if records.empty:
            raise ValueError('Нет игр для прогнозирования.')
        records = records.copy()
        text_columns = {'id', 'Название игры', 'Жанр', 'Игровой движок', 'Платформа'}
        for col in self.columns:
            if col in records and col not in text_columns:
                records[col] = pd.to_numeric(records[col], errors='coerce')
        with self._lock:
            result = self._engine.predict(records)
        values = result.target.to_numpy()
        if len(result) != len(records) or not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
            raise RuntimeError('Модель вернула некорректный результат.')
        return result
