import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import vm from 'node:vm';

const root = resolve(import.meta.dirname, '..');
const source = name => readFileSync(resolve(root, 'gamehit/static', name), 'utf8');
const marketData = JSON.parse(readFileSync(resolve(root, 'gamehit/resources/market.json'), 'utf8'));
const game = { name: '<Demo>', indie: 1, multi: 0, early: 1, wish: 50, views: 120, team: 12, languages: 8, size: 5.5, price: 15, genre: 'RPG' };
const prediction = { name: '<Demo>', probability: .695953736, completeness: 75, reference_hit_rate: .135, warnings: ['Тестовое предупреждение'], scenarios: [{ label: 'Вишлисты +25%', probability: .75, delta: .054046264 }], impact: [{ key: 'wish', label: 'Вишлисты', delta: .2 }], comparisons: [{ key: 'wish', value: 50, median: 8.8 }] };
const context = vm.createContext({ marketData, game, prediction, localStorage: {getItem: () => null, setItem: () => {}}, console });
for (const name of ['ui.js', 'charts.js', 'pages.js']) vm.runInContext(source(name), context, {filename: name});
vm.runInContext('market=marketData;', context);
const run = code => vm.runInContext(code, context);

test('seven pages render without a prediction', () => {
    for (const [view, expected] of [['overview','Predict Game Success'],['predictor','Рассчитать прогноз'],['analytics','Game DNA'],['trends','Рейтинг жанров'],['comparison','Сравнить игры'],['portfolioPage','Загрузка CSV'],['historyPage','История пуста']]) {
        const html = run(`${view}()`);
        assert.ok(html.includes(expected));
        assert.ok(!html.includes('NaN'));
        assert.ok(!html.includes('public_auc'));
    }
});

test('cohort filters and market graphs use actual aggregates', () => {
    assert.equal(run('market.all.count'), 6400);
    for (const group of ['all','indie','studio']) {
        const html=run(`cohort='${group}';trends()`);
        assert.ok(html.includes('Бюджет и успех'));
        assert.ok(!html.includes('NaN'));
        assert.ok(html.includes('chart-svg'));
    }
});

test('prediction, scenario, DNA and comparison render escaped user text', () => {
    run('currentGame=game;currentResult=prediction;');
    const result = run('predictor()');
    assert.ok(result.includes('&lt;Demo&gt;'));
    assert.ok(!result.includes('<Demo>'));
    assert.ok(result.includes('69,6%'));
    assert.ok(result.includes('AI Recommendations'));
    assert.ok(run('analytics()').includes('radar-chart'));
    assert.ok(run('comparisonHTML([{game,result:prediction},{game,result:prediction}])').includes('Прогнозы совпадают.'));
    assert.equal(run('percentile(null,[1,2,3])'), null);
});

test('portfolio ranking and history support exports', () => {
    run(`portfolio={count:2,rows:[{id:'one',name:'& Test',probability:.7},{id:'two',name:'Test',probability:.1}],csv:'id,target\\none,.7\\ntwo,.1'};record(game,prediction);`);
    assert.ok(run('portfolioPage()').includes('portfolio-pdf'));
    assert.ok(run('portfolioPage()').includes('&amp; Test'));
    assert.ok(run('historyPage()').includes('data-open'));
    assert.ok(run('historyPage()').includes('data-pdf'));
});
