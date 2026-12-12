import io
import json
from pathlib import Path
import pandas as pd
from .predictor import Predictor
from .schema import COLUMNS, KEY_FIELDS, REQUIRED, GameInput

RESOURCES = Path(__file__).resolve().parent / 'resources'
MODEL_INFO = json.loads((RESOURCES / 'model.json').read_text(encoding='utf-8'))
MAX_ROWS = 1600

class GameService:
    def __init__(self, predictor: Predictor) -> None:
        self.predictor = predictor

    def evaluate(self, game: GameInput) -> dict:
        variants = []
        for key, limit, increment, label in (
            ('wish', 2000, 1, 'Вишлисты +25%'),
            ('views', 10000, 1, 'Просмотры +25%'),
        ):
            value = getattr(game, key)
            if value is not None and value < limit:
                variants.append((key, min(limit, round(max(value * 1.25, value + increment), 2)), label))
        if game.price is not None and game.price > 0:
            variants.append(('price', round(game.price * 0.8, 2), 'Цена −20%'))
        if game.languages is not None and game.languages < 40:
            variants.append(('languages', min(40, game.languages + 2), 'Добавить 2 языка'))
        if game.controller == 0:
            variants.append(('controller', 1, 'Поддержка контроллера'))
        impact = [key for key in KEY_FIELDS if getattr(game, key) is not None]
        rows = [game.as_record()]
        for key, value, _ in variants:
            rows.append(game.model_copy(update={key: value}).as_record())
        scores = self.predictor.predict(pd.DataFrame(rows)).target.tolist()
        impact_rows = [game.as_record()] + [game.model_copy(update={key: None}).as_record() for key in impact]
        impact_scores = self.predictor.predict(pd.DataFrame(impact_rows)).target.tolist() if impact else []
        probability = float(scores[0])
        missing = [key for key in KEY_FIELDS if getattr(game, key) is None]
        reference = MODEL_INFO['groups'][str(game.indie)]
        comparisons = []
        warnings = []
        for key, summary in reference['fields'].items():
            value = getattr(game, key)
            comparisons.append({'key': key, 'value': value, **summary})
            if value is not None and not summary['min'] <= value <= summary['max']:
                warnings.append(f'{COLUMNS[key]}: значение вне наблюдавшегося диапазона этой группы студий.')
        if missing:
            warnings.append('Неизвестные характеристики учитываются моделью как пропуски; точность отдельного прогноза не гарантируется.')
        if game.budget is not None:
            warnings.append('Бюджет известен только у 394 обучающих игр; выводы о бюджете особенно неопределённы.')
        return {
            'model': 'V63',
            'name': game.name,
            'probability': probability,
            'completeness': round(100 * (len(KEY_FIELDS) - len(missing)) / len(KEY_FIELDS)),
            'missing': [COLUMNS[key] for key in missing],
            'warnings': warnings,
            'reference_hit_rate': reference['hit_rate'],
            'comparisons': comparisons,
            'impact': sorted([{'key': key, 'label': COLUMNS[key], 'delta': float(impact_scores[0] - score)} for key, score in zip(impact, impact_scores[1:])], key=lambda x: abs(x['delta']), reverse=True),
            'scenarios': sorted([
                {'label': label, 'key': key, 'value': value, 'probability': float(score), 'delta': float(score - probability)}
                for (key, value, label), score in zip(variants, scores[1:1+len(variants)])
            ], key=lambda scenario: scenario['delta'], reverse=True),
        }

    def batch(self, text: str) -> dict:
        try:
            frame = pd.read_csv(io.StringIO(text.lstrip('\ufeff')), sep=None, engine='python', dtype={'id': str})
        except Exception as exc:
            raise ValueError('Не удалось прочитать CSV. Используйте UTF-8 и заголовки шаблона.') from exc
        if not 1 <= len(frame) <= MAX_ROWS:
            raise ValueError(f'Допустимо от 1 до {MAX_ROWS} игр.')
        required = [COLUMNS[key] for key in REQUIRED]
        missing = [key for key in required if key not in frame]
        if missing:
            raise ValueError('Нет обязательных столбцов: ' + ', '.join(missing))
        for key in required:
            if not frame[key].isin([0, 1]).all():
                raise ValueError(f'{key}: допустимы только 0 и 1.')
        for key in ('id', COLUMNS['name'], COLUMNS['genre'], COLUMNS['engine'], 'Платформа'):
            if key in frame:
                frame[key] = frame[key].astype(object)
        if 'id' not in frame:
            frame['id'] = [f'GAME-{i + 1}' for i in range(len(frame))]
        if frame.id.isna().any() or not frame.id.is_unique:
            raise ValueError('Идентификаторы должны быть уникальными и непустыми.')
        for col in self.predictor.columns:
            if col in frame and col not in ('id', COLUMNS['name'], COLUMNS['genre'], COLUMNS['engine'], 'Платформа'):
                frame[col] = pd.to_numeric(frame[col], errors='coerce')
        result = self.predictor.predict(frame)
        names = frame.get(COLUMNS['name'], pd.Series(['Без названия'] * len(frame))).fillna('Без названия').astype(str)
        rows = [{'id': str(i), 'name': name, 'probability': float(score)} for i, name, score in zip(result.id, names, result.target)]
        return {
            'model': 'V63',
            'count': len(rows),
            'rows': sorted(rows, key=lambda row: row['probability'], reverse=True),
            'csv': result.to_csv(index=False, float_format='%.10f'),
        }
