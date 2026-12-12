from contextlib import asynccontextmanager
from pathlib import Path
import logging
from fastapi import FastAPI, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from .schema import GameInput, BatchInput, PortfolioReport, EXAMPLE
from .service import GameService, Predictor, MODEL_INFO, RESOURCES
from .report import make_report, make_portfolio_report
import json

log = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent / 'static'

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = GameService(Predictor())
    yield
    del app.state.service

app = FastAPI(
    title='GameHit AI',
    version='1.0.0',
    description='Аналитика игровых проектов и прогноз перспективности.',
    lifespan=lifespan,
)
app.mount('/static', StaticFiles(directory=STATIC), name='static')

@app.middleware('http')
async def headers(request: Request, call_next):
    if request.method == 'POST':
        limit = 12_000_000 if request.url.path in ('/api/batch', '/api/portfolio/report') else 64_000
        try:
            length = int(request.headers.get('content-length', '0'))
        except ValueError:
            return JSONResponse(status_code=400, content={'error': 'Некорректный размер запроса.'})
        if length > limit:
            return JSONResponse(status_code=413, content={'error': 'Запрос слишком большой.'})
        body = await request.body()
        if len(body) > limit:
            return JSONResponse(status_code=413, content={'error': 'Запрос слишком большой.'})
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['X-Frame-Options'] = 'DENY'
    if request.url.path.startswith('/api/'):
        response.headers['Cache-Control'] = 'no-store'
    return response

@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    errors = [{'field': '.'.join(map(str, item['loc'][1:])), 'message': item['msg']} for item in exc.errors()]
    return JSONResponse(status_code=422, content={'error': 'Проверьте значения полей и допустимые диапазоны.', 'details': errors})

@app.get('/', include_in_schema=False)
@app.get('/predictor', include_in_schema=False)
@app.get('/analytics', include_in_schema=False)
@app.get('/market', include_in_schema=False)
@app.get('/comparison', include_in_schema=False)
@app.get('/portfolio', include_in_schema=False)
@app.get('/history', include_in_schema=False)
def index():
    return FileResponse(STATIC / 'index.html')

@app.get('/api/health')
def health(request: Request):
    return {'status': 'ok', 'model': 'V63'}

@app.get('/api/model')
def model_info():
    return {key: value for key, value in MODEL_INFO.items() if key != 'weights'}

@app.get('/api/example')
def example():
    return EXAMPLE.model_dump()

@app.get('/api/template')
def template():
    return FileResponse(RESOURCES / 'template.csv', filename='gamehit_template.csv', media_type='text/csv')

@app.post('/api/predict')
def predict(game: GameInput, request: Request):
    try:
        return request.app.state.service.evaluate(game)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        log.exception('Prediction failed')
        raise HTTPException(500, 'Ошибка вычисления прогноза.') from exc

@app.post('/api/batch')
def batch(payload: BatchInput, request: Request):
    try:
        return request.app.state.service.batch(payload.csv)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        log.exception('Batch prediction failed')
        raise HTTPException(500, 'Ошибка вычисления прогнозов.') from exc

@app.get('/api/market')
def market():
    return json.loads((RESOURCES / 'market.json').read_text(encoding='utf-8'))

@app.post('/api/report')
def report(game: GameInput, request: Request):
    try:
        data = request.app.state.service.evaluate(game)
        pdf = make_report(game, data)
    except Exception as exc:
        log.exception('Report failed')
        raise HTTPException(500, 'Ошибка создания PDF-отчёта.') from exc
    return Response(pdf, media_type='application/pdf', headers={'Content-Disposition': 'attachment; filename="gamehit_report.pdf"'})

@app.post('/api/portfolio/report')
def portfolio_report(payload: PortfolioReport):
    try:
        pdf = make_portfolio_report(payload.rows)
    except Exception as exc:
        log.exception('Portfolio report failed')
        raise HTTPException(500, 'Ошибка создания PDF-отчёта.') from exc
    return Response(pdf, media_type='application/pdf', headers={'Content-Disposition': 'attachment; filename="gamehit_portfolio.pdf"'})
