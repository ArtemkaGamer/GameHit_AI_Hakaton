import io
import hashlib
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from gamehit.api import app
from gamehit.schema import EXAMPLE
from gamehit.service import MODEL_INFO
from gamehit.predictor import WEIGHTS_DIR, pd

@pytest.fixture(scope='module')
def client():
    with TestClient(app) as session:
        yield session


def test_resources(client):
    for path in ('/', '/api/health', '/api/model', '/api/example', '/api/template', '/docs', '/static/app.js', '/static/styles.css'):
        assert client.get(path).status_code == 200
    assert client.get('/api/health').json() == {'status': 'ok', 'model': 'V63'}


def test_weights_integrity():
    for name, digest in MODEL_INFO['weights'].items():
        assert hashlib.sha256((WEIGHTS_DIR / name).read_bytes()).hexdigest() == digest


def test_example_prediction(client):
    result = client.post('/api/predict', json=EXAMPLE.model_dump())
    assert result.status_code == 200, result.text
    data = result.json()
    assert data['model'] == 'V63'
    assert data['probability'] == pytest.approx(.695953736, abs=1e-6)
    assert data['completeness'] == 92
    assert all(0 <= scenario['probability'] <= 1 for scenario in data['scenarios'])
    assert all(scenario['delta'] == pytest.approx(scenario['probability'] - data['probability']) for scenario in data['scenarios'])


@pytest.mark.parametrize('game', [
    {'indie': 1, 'multi': 0, 'early': 0},
    {'indie': 0, 'multi': 1, 'early': 0, 'budget': 25000},
    {'indie': 1, 'multi': 1, 'early': 0, 'price': 0, 'wish': 0, 'views': 0},
])
def test_incomplete_or_zero_values(client, game):
    response = client.post('/api/predict', json=game)
    assert response.status_code == 200, response.text
    assert 0 <= response.json()['probability'] <= 1
    assert response.json()['warnings']


@pytest.mark.parametrize('game', [
    {'indie': 0, 'multi': 1},
    {'indie': 2, 'multi': 0, 'early': 0},
    {'indie': 1, 'multi': 0, 'early': 0, 'views': 1000000},
    {'indie': 1, 'multi': 0, 'early': 0, 'price': -5},
    {'indie': 1, 'multi': 0, 'early': 0, 'team': 1.5},
])
def test_invalid_inputs(client, game):
    assert client.post('/api/predict', json=game).status_code == 422


def test_batch(client):
    frame = pd.DataFrame([{'id': 'demo-1', **EXAMPLE.as_record()}, {'id': 'demo-2', **EXAMPLE.model_copy(update={'name': 'Second demo', 'wish': 10}).as_record()}])
    response = client.post('/api/batch', json={'csv': frame.to_csv(index=False)})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data['count'] == 2
    result = pd.read_csv(io.StringIO(data['csv']))
    assert result.id.tolist() == ['demo-1', 'demo-2']
    assert result.target.iloc[0] == pytest.approx(.695953736, abs=1e-6)
    assert result.target.between(0, 1).all()
    assert data['rows'][0]['probability'] >= data['rows'][1]['probability']


def test_invalid_batch(client):
    assert client.post('/api/batch', json={'csv': 'id,name\n1,A\n'}).status_code == 400
    text = 'id,Инди-игра,Многопользовательский режим,Ранний доступ\nx,1,0,0\nx,1,0,0\n'
    assert client.post('/api/batch', json={'csv': text}).status_code == 400


def test_analytics_routes(client):
    for path in ('/predictor', '/analytics', '/market', '/comparison', '/portfolio', '/history', '/static/ui.js', '/static/charts.js', '/static/pages.js'):
        assert client.get(path).status_code == 200
    for path in ('/api/health', '/api/model'):
        data = client.get(path).json()
        assert 'public_auc' not in data and 'validation_auc' not in data


def test_market_aggregates(client):
    data = client.get('/api/market').json()
    all_games = data['all']
    assert all_games['count'] == 6400 and all_games['hits'] == 1280
    assert all_games['rate'] == .2 and all_games['budget_known'] == 394
    assert data['indie']['count'] + data['studio']['count'] == all_games['count']
    assert data['indie']['hits'] + data['studio']['hits'] == all_games['hits']
    assert all_games['genres'][0]['name'] == 'Action'
    assert all_games['engines'][0]['name'] == 'Unity'
    assert sum(x['count'] for x in all_games['budget']) == 394
    assert all(0 <= item['value'] <= 1 for item in all_games['association'])
    assert all(len(q) == 21 for g in data['quantiles'].values() for q in g.values())


def test_report_and_impact(client):
    game = EXAMPLE.model_dump()
    data = client.post('/api/predict', json=game).json()
    assert len(data['impact']) == 11
    assert all(-1 <= x['delta'] <= 1 for x in data['impact'])
    result = client.post('/api/report', json=game)
    assert result.status_code == 200
    assert result.headers['content-type'] == 'application/pdf'
    assert result.content.startswith(b'%PDF')


def test_portfolio_report(client):
    template = (Path(__file__).parents[1] / 'gamehit/resources/template.csv').read_text(encoding='utf-8')
    prediction = client.post('/api/batch', json={'csv': template})
    assert prediction.status_code == 200
    data = prediction.json()
    assert data['count'] == 2
    result = client.post('/api/portfolio/report', json={'rows': data['rows']})
    assert result.status_code == 200
    assert result.content.startswith(b'%PDF')
    assert client.post('/api/portfolio/report', json={'rows': [{'id': 'demo', 'name': 'Demo', 'probability': 2}]}).status_code == 422
