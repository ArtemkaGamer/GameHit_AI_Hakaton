function navigate(path, push = true) { if (!routes.some(r => r[0] === path))
    path = '/'; page = path; if (push && location.pathname !== path)
    window.history.pushState({}, '', path); $('sidebar').classList.remove('open'); closePopovers(); render(); window.scrollTo(0, 0); }
function render() { renderToken++; const route = routes.find(r => r[0] === page) || routes[0]; $('breadcrumb').textContent = route[1]; document.title = `${route[1]} — GameHit AI`; document.querySelectorAll('.nav-link').forEach(n => { const active = n.getAttribute('href') === page; n.classList.toggle('active', active); if (active)
    n.setAttribute('aria-current', 'page');
else
    n.removeAttribute('aria-current'); }); if (!market) {
    $('content').innerHTML = '<div class="skeleton">Загрузка аналитики…</div>';
    return;
} const pages = { '/': overview, '/predictor': predictor, '/analytics': analytics, '/market': trends, '/comparison': comparison, '/portfolio': portfolioPage, '/history': historyPage }; $('content').innerHTML = pages[page](); wirePage(); }
function wireResult() { if ($('export-pdf'))
    $('export-pdf').onclick = e => exportPDF(currentGame, e.currentTarget); }
function wireComparisonPDF() { [0, 1].forEach(i => { if ($(`comp-pdf-${i}`))
    $(`comp-pdf-${i}`).onclick = e => exportPDF(compared[i].game, e.currentTarget); }); }
function wirePortfolio() {
    if ($('download')) $('download').onclick = () => download(portfolio.csv, 'gamehit_predictions.csv', 'text/csv;charset=utf-8');
    if ($('portfolio-pdf')) $('portfolio-pdf').onclick = e => exportDocument('/api/portfolio/report', {rows: portfolio.rows}, 'gamehit_portfolio.pdf', e.currentTarget, 'PDF');
}
function wirePage() {
    if ($('cohort'))
        $('cohort').onchange = e => { cohort = e.target.value; render(); };
    if (page === '/predictor') {
        const form = $('game-form');
        $('example').onclick = async () => { try {
            populate(form, await request('/api/example'));
        }
        catch (e) {
            showError('form-error', e.message);
        } };
        form.onreset = () => { currentGame = null; currentResult = null; setTimeout(() => { if (page === '/predictor')
            render(); }, 0); };
        form.onsubmit = async (e) => { e.preventDefault(); const token = renderToken; const game = payload(form); const node = $('predict'); busy(node, true, 'Рассчитать прогноз'); showError('form-error', ''); try {
            const result = await request('/api/predict', game);
            currentGame = game;
            currentResult = result;
            record(game, result);
            if (token === renderToken) {
                $('result').innerHTML = resultHTML(result);
                $('recommendations').hidden = false;
                $('scenario-list').innerHTML = recs(result);
                $('impact-card').hidden = false;
                $('impact-list').innerHTML = impact(result);
                wireResult();
                toast('Прогноз сохранён');
            }
        }
        catch (e) {
            if (token === renderToken)
                showError('form-error', e.message);
        }
        finally {
            busy(node, false, 'Рассчитать прогноз');
        } };
        wireResult();
    }
    if (page === '/comparison') {
        const form = $('compare-form');
        const readSide = i => { const out = {}; for (const node of $(`compare-fields-${i}`).querySelectorAll('[name]')) {
            const v = node.value;
            const k = node.name;
            if (v === '') {
                if (k !== 'name')
                    out[k] = null;
            }
            else
                out[k] = ['name', 'genre', 'engine'].includes(k) ? v : Number(v);
        } return out; };
        form.addEventListener('change', () => compareInputs = [readSide(0), readSide(1)]);
        [0, 1].forEach(i => $(`compare-example-${i}`).onclick = async () => { try {
            let ex = await request('/api/example');
            if (i)
                ex = { ...ex, name: 'Studio Horizon', indie: 0, team: 220, price: 39.99, wish: 80, views: 240, budget: 8000, engine: 'Unreal Engine', languages: 14, size: 20 };
            for (const node of $(`compare-fields-${i}`).querySelectorAll('[name]'))
                node.value = ex[node.name] ?? '';
            compareInputs = [readSide(0), readSide(1)];
        }
        catch (e) {
            showError('compare-error', e.message);
        } });
        $('compare-reset').onclick = () => { compareInputs = [{}, {}]; compared = null; render(); };
        form.onsubmit = async (e) => { e.preventDefault(); const token = renderToken; const node = $('compare-run'); compareInputs = [readSide(0), readSide(1)]; const games = compareInputs.map(x => ({ ...x })); busy(node, true, 'Сравнить игры'); showError('compare-error', ''); try {
            const results = await Promise.all(games.map(g => request('/api/predict', g)));
            compared = games.map((game, i) => ({ game, result: results[i] }));
            compared.forEach(x => record(x.game, x.result));
            if (token === renderToken) {
                $('compare-output').innerHTML = comparisonHTML(compared);
                wireComparisonPDF();
                toast('Сравнение готово');
            }
        }
        catch (e) {
            if (token === renderToken)
                showError('compare-error', e.message);
        }
        finally {
            busy(node, false, 'Сравнить игры');
        } };
        wireComparisonPDF();
    }
    if (page === '/portfolio') {
        const file = $('file');
        file.onchange = () => $('run-batch').disabled = !file.files.length;
        $('run-batch').onclick = async () => { const f = file.files[0]; if (!f)
            return; if (f.size > 2000000) {
            showError('batch-error', 'Файл превышает 2 МБ.');
            return;
        } const token = renderToken; const node = $('run-batch'); busy(node, true, 'Анализировать'); showError('batch-error', ''); $('batch-status').textContent = 'Модель рассчитывает прогнозы…'; try {
            portfolio = await request('/api/batch', { csv: await f.text() });
            save('portfolio', portfolio);
            if (token === renderToken) {
                render();
                toast(`Проанализировано ${portfolio.count} игр`);
            }
        }
        catch (e) {
            if (token === renderToken) {
                showError('batch-error', e.message);
                $('batch-status').textContent = '';
            }
        }
        finally {
            busy(node, false, 'Анализировать');
        } };
        if ($('clear-portfolio'))
            $('clear-portfolio').onclick = () => { portfolio = null; save('portfolio', null); render(); };
        wirePortfolio();
    }
    if (page === '/history') {
        if ($('clear-history'))
            $('clear-history').onclick = () => { if (confirm('Удалить все сохранённые прогнозы?')) {
                forecastHistory = [];
                currentGame = null;
                currentResult = null;
                save('history', forecastHistory);
                render();
            } };
        document.querySelectorAll('[data-open]').forEach(n => n.onclick = () => { const item = forecastHistory.find(r => r.id === n.dataset.open); if (item) {
            currentGame = item.game;
            currentResult = item.result;
            navigate('/predictor');
        } });
        document.querySelectorAll('[data-pdf]').forEach(n => n.onclick = () => { const item = forecastHistory.find(r => r.id === n.dataset.pdf); if (item)
            exportPDF(item.game, n); });
        document.querySelectorAll('[data-delete]').forEach(n => n.onclick = () => { forecastHistory = forecastHistory.filter(r => r.id !== n.dataset.delete); save('history', forecastHistory); render(); });
    }
}
function closePopovers() { $('notification-panel').hidden = true; }
$('navigation').innerHTML = routes.map(([path, name, ico]) => `<a href="${path}" class="nav-link" data-route>${icon(ico)}<span>${name}</span></a>`).join('');
$('notifications').innerHTML = icon('bell');
$('mobile-menu').innerHTML = icon('menu');
$('notifications').onclick = () => { const open = $('notification-panel').hidden; closePopovers(); $('notification-panel').hidden = !open; $('notification-panel').innerHTML = '<strong>Последние события</strong><p class="muted">' + (forecastHistory.length ? `Последний прогноз: ${esc(forecastHistory[0].result.name)} — ${pct(forecastHistory[0].result.probability)}` : 'Пока нет новых прогнозов.') + '</p>' + (portfolio ? `<p class="muted">Последний портфель: ${portfolio.count} игр.</p>` : '') + '<a href="/history" data-route>Открыть историю →</a>'; };
$('mobile-menu').onclick = () => $('sidebar').classList.toggle('open');
document.addEventListener('click', e => { const a = e.target.closest('a[data-route]'); if (a && !e.ctrlKey && !e.metaKey && !e.shiftKey && e.button === 0) {
    e.preventDefault();
    navigate(a.getAttribute('href'));
    return;
} if (!e.target.closest('.popover-wrap'))
    closePopovers(); if (!e.target.closest('.sidebar,.mobile-menu'))
    $('sidebar').classList.remove('open'); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') {
    closePopovers();
    $('sidebar').classList.remove('open');
} });
window.addEventListener('popstate', () => navigate(location.pathname, false));
navigate(location.pathname, false);
request('/api/market').then(data => { market = data; render(); }).catch(e => { $('content').innerHTML = `<div class="card">${empty('Не удалось загрузить данные', e.message, button('Повторить', 'id="retry"'))}</div>`; $('retry').onclick = () => location.reload(); });
