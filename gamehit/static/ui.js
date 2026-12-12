'use strict';
const $ = id => document.getElementById(id);
const icons = {
    home: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    predict: '<path d="m12 2 2.8 7.2L22 12l-7.2 2.8L12 22l-2.8-7.2L2 12l7.2-2.8L12 2Z"/>',
    analytics: '<path d="M3 3v18h18M7 16l4-5 4 2 6-7"/><circle cx="7" cy="16" r="1"/><circle cx="15" cy="13" r="1"/>',
    market: '<path d="M4 20V10m5 10V4m6 16v-7m5 7V7M2 21h20"/>',
    compare: '<rect x="3" y="4" width="7" height="16" rx="1.5"/><rect x="14" y="4" width="7" height="16" rx="1.5"/><path d="M5.5 9h2M16.5 15h2"/>',
    portfolio: '<rect x="3" y="6" width="18" height="15" rx="2"/><path d="M8 6V3h8v3M3 12h18m-11 0v3h4v-3"/>',
    history: '<path d="M3 11a9 9 0 1 1 3 7M3 5v6h6m3-4v5l3 2"/>',
    bell: '<path d="M18 8a6 6 0 0 0-12 0c0 6-3 7-3 9h18c0-2-3-3-3-9m-8 12a2 2 0 0 0 4 0"/>',
    menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
    arrow: '<path d="M4 12h15m-6-6 6 6-6 6"/>',
    download: '<path d="M12 3v12m-5-5 5 5 5-5M4 17v4h16v-4"/>',
    game: '<path d="M6 7h12c2 0 3 2 4 6l.5 3c.4 3-2.5 4-4 2l-3-3h-7l-3 3c-1.6 2-4.4 1-4-2l.5-3c1-4 2-6 4-6ZM6 10v5m-2.5-2.5h5m8-1h.1m3 2h.1"/>',
    chart: '<path d="M3 20h18M6 17v-6m6 6V4m6 13V8"/>',
    layers: '<path d="m12 3 10 5-10 5L2 8l10-5Zm-10 9 10 5 10-5m-20 5 10 5 10-5"/>',
    target: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
};
const icon = name => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name] || icons.chart}</svg>`;
const routes = [['/', 'Обзор', 'home'], ['/predictor', 'AI Predictor', 'predict'], ['/analytics', 'Game Analytics', 'analytics'], ['/market', 'Market Trends', 'market'], ['/comparison', 'Game Comparison', 'compare'], ['/portfolio', 'Портфель / CSV', 'portfolio'], ['/history', 'История прогнозов', 'history']];
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = (v, d = 1) => v == null || !Number.isFinite(Number(v)) ? '—' : new Intl.NumberFormat('ru-RU', { maximumFractionDigits: d }).format(v);
const pct = v => `${num(v * 100, 1)}%`;
const delta = v => `${v >= 0 ? '+' : ''}${num(v * 100, 2)} п.п.`;
const read = (key, fallback) => { try {
    return JSON.parse(localStorage.getItem('gamehit.' + key)) ?? fallback;
}
catch {
    return fallback;
} };
const save = (key, value) => { try {
    localStorage.setItem('gamehit.' + key, JSON.stringify(value));
    return true;
}
catch {
    return false;
} };
let market = null, currentGame = null, currentResult = null, forecastHistory = read('history', []), portfolio = read('portfolio', null), cohort = 'all', page = '/', renderToken = 0;
if (forecastHistory.length) {
    currentGame = forecastHistory[0].game;
    currentResult = forecastHistory[0].result;
}
let toastTimer;
const fields = [['Основное', [
            ['name', 'Название игры', 'text', null, true], ['genre', 'Жанр', 'select', ['Action', 'Adventure', 'Horror', 'Platformer', 'Puzzle', 'RPG', 'Racing', 'Shooter', 'Simulation', 'Sports', 'Strategy', 'Survival']], ['year', 'Год выпуска', 'number', [2012, 2025, 1]], ['indie', 'Тип студии *', 'required', [[1, 'Инди'], [0, 'Неинди']]], ['engine', 'Игровой движок', 'select', ['Custom engine', 'GameMaker', 'Godot', 'Other', 'Unity', 'Unreal Engine']], ['age', 'Возрастной рейтинг', 'select', [3, 7, 12, 16, 18]], ['team', 'Команда, человек', 'number', [1, 500, 1]]
        ]], ['Аудитория и экономика', [
            ['wish', 'Вишлисты, тыс.', 'number', [0, 2000, .1]], ['views', 'Просмотры трейлера, тыс.', 'number', [0, 10000, .1]], ['price', 'Стоимость, $', 'number', [0, 100, .01]], ['budget', 'Бюджет издателя, тыс. $', 'number', [0, 100000, .1]]
        ]], ['Характеристики игры', [
            ['languages', 'Количество языков', 'number', [1, 40, 1]], ['size', 'Размер игры, ГБ', 'number', [.01, 500, .01]], ['multi', 'Мультиплеер *', 'required', [[0, 'Нет'], [1, 'Да']]], ['early', 'Ранний доступ *', 'required', [[0, 'Нет'], [1, 'Да']]], ['controller', 'Поддержка контроллера', 'select', [[0, 'Нет'], [1, 'Да']]]
        ]]];
const labels = { name: 'Название', genre: 'Жанр', year: 'Год', indie: 'Тип студии', engine: 'Движок', age: 'Возрастной рейтинг', team: 'Команда, чел.', wish: 'Вишлисты, тыс.', views: 'Просмотры, тыс.', price: 'Цена, $', budget: 'Бюджет, тыс. $', languages: 'Языки', size: 'Размер, ГБ', multi: 'Мультиплеер', early: 'Ранний доступ', controller: 'Контроллеры' };
const button = (text, attrs = '', kind = '', ico = '') => `<button class="button ${kind}" ${attrs}>${ico ? icon(ico) : ''}${esc(text)}</button>`;
const link = (text, path, kind = '', ico = '') => `<a class="button ${kind}" href="${path}" data-route>${ico ? icon(ico) : ''}${esc(text)}</a>`;
const card = (title, desc, body, action = '') => `<section class="card"><div class="card-heading"><div><h2>${esc(title)}</h2>${desc ? `<p>${esc(desc)}</p>` : ''}</div>${action}</div>${body}</section>`;
const heading = (title, desc, action = '') => `<div class="page-heading"><div><h1>${esc(title)}</h1><p>${esc(desc)}</p></div>${action}</div>`;
const empty = (title, desc, action = '') => `<div class="empty"><span class="empty-icon">${icon('target')}</span><strong>${esc(title)}</strong><p>${esc(desc)}</p>${action}</div>`;
const error = (id) => `<p class="error" id="${id}" role="alert" hidden></p>`;
const stat = (label, value, detail, ico) => `<article class="stat"><div class="stat-top"><span>${esc(label)}</span>${icon(ico)}</div><div class="stat-value">${esc(value)}</div><small>${esc(detail)}</small></article>`;
const sourceNote = 'Источник: обучающая выборка Steam, 2012–2025. Не полный рынок и не актуальная статистика продаж.';
async function request(path, body) { const res = await fetch(path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }); if (!res.ok) {
    let d = {};
    try {
        d = await res.json();
    }
    catch { }
    throw new Error((d.error || d.detail || `Ошибка ${res.status}`) + (d.details ? '\n' + d.details.map(x => `${labels[x.field] || x.field}: ${x.message}`).join('\n') : ''));
} return res.json(); }
function showError(id, msg) { const node = $(id); if (node) {
    node.hidden = !msg;
    node.textContent = msg || '';
} }
function busy(node, on, label) { if (!node)
    return; node.disabled = on; node.textContent = on ? 'Вычисление…' : label; }
function toast(msg) { $('toast').textContent = msg; $('toast').hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => $('toast').hidden = true, 3300); }
function download(data, name, type) { const url = URL.createObjectURL(new Blob([data], { type })); const a = document.createElement('a'); a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 2000); }
async function exportDocument(path, data, filename, node, label) {
    if (!data) return;
    busy(node, true, label);
    try {
        const response = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
        if (!response.ok) throw new Error('Не удалось создать PDF.');
        download(await response.blob(), filename, 'application/pdf');
        toast('Отчёт PDF готов');
    } catch (error) {
        toast(error.message);
    } finally {
        busy(node, false, label);
    }
}
function exportPDF(game, node) {
    return exportDocument('/api/report', game, 'gamehit_report.pdf', node, 'Экспорт PDF');
}
function record(game, result) { forecastHistory.unshift({ id: globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`, date: new Date().toISOString(), game, result }); forecastHistory = forecastHistory.slice(0, 100); if (!save('history', forecastHistory))
    toast('История сохранена только на время сеанса'); }
function formHTML(prefix, initial = {}) { return fields.map(([title, items]) => `<fieldset class="form-group"><legend>${title}</legend><div class="fields">${items.map(([key, label, type, opts, full]) => { let v = initial[key] ?? ''; let control; if (['select', 'required'].includes(type)) {
    control = `<select id="${prefix}-${key}" name="${key}" ${type === 'required' ? 'required' : ''}><option value="">${type === 'required' ? 'Выберите' : 'Неизвестно'}</option>${opts.map(o => { const [value, name] = Array.isArray(o) ? o : [o, o]; return `<option value="${esc(value)}" ${String(value) === String(v) ? 'selected' : ''}>${esc(name)}</option>`; }).join('')}</select>`;
}
else {
    const attr = type === 'number' ? `min="${opts[0]}" max="${opts[1]}" step="${opts[2]}" placeholder="Неизвестно"` : 'maxlength="150" placeholder="Название проекта"';
    control = `<input id="${prefix}-${key}" name="${key}" type="${type}" ${attr} value="${esc(v)}">`;
} return `<div class="field ${full ? 'full' : ''}"><label for="${prefix}-${key}">${label}</label>${control}</div>`; }).join('')}</div></fieldset>`).join(''); }
function payload(form) { const out = {}; for (const [key, val] of new FormData(form)) {
    if (val === '') {
        if (key !== 'name')
            out[key] = null;
    }
    else
        out[key] = ['name', 'genre', 'engine'].includes(key) ? val : Number(val);
} return out; }
function populate(form, data) { for (const [k, v] of Object.entries(data)) {
    if (form.elements.namedItem(k))
        form.elements.namedItem(k).value = v ?? '';
} }
