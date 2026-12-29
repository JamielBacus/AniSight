// Run with: node --test 'app/tests/*.test.mjs'
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
  esc, inlineText, formatSigned, formatCI, formatShare, ciVerdict, splitCaveats,
  renderFindings, figureAlt, bootstrapMinQuarters, firstAwaitingQuarter, isScored,
  renderAccuracy, renderAbout, sourcesHTML, tableBlockHTML, mapAttributionHTML, productionRangeHTML,
} from '../js/lib/pages.js';
import { formatNumber, quarterLabel } from '../js/lib/format.js';

const appDir = fileURLToPath(new URL('..', import.meta.url));
const load = (p) => JSON.parse(readFileSync(`${appDir}/${p}`, 'utf8'));
const findings = load('data/findings.json');
const meta = load('data/meta.json');
const live = load('data/live_accuracy.json');
const scored = load('tests/fixtures/live_accuracy_scored.json');
const clone = (o) => JSON.parse(JSON.stringify(o));

function assertClean(html) {
  assert.ok(!/NaN|undefined|\[object Object\]|Infinity/.test(html), 'no NaN/undefined in output');
}

test('esc, inlineText and number formatting', () => {
  assert.equal(esc('<a href="x">&\'</a>'), '&lt;a href=&quot;x&quot;&gt;&amp;&#39;&lt;/a&gt;');
  assert.equal(inlineText('see `a<b`'), 'see <code>a&lt;b</code>');
  assert.equal(formatSigned(0.0123), '+0.012');
  assert.equal(formatSigned(-0.02), '\u22120.020');
  assert.equal(formatSigned(-0.0001), '0.000');
  assert.equal(formatSigned(null), '\u2014');
  assert.equal(formatCI(-0.045458, -0.002776), '[\u22120.045, \u22120.003]');
  assert.equal(formatCI(null, 0.1), '');
  assert.equal(formatShare(0.8434), '84%');
  assert.equal(ciVerdict(-0.05, -0.02), 'better (CI below zero)');
  assert.equal(ciVerdict(0.001, 0.01), 'worse (CI above zero)');
  assert.equal(ciVerdict(-0.01, 0.01), 'no clear difference (CI includes zero)');
  assert.equal(ciVerdict(null, 1), null);
});

test('splitCaveats finds the B3 post-hoc caveats and the Requirement 6.1 deviation', () => {
  const c = splitCaveats(findings.caveats);
  assert.equal(c.postHoc.length, Object.keys(findings.selection).length);
  assert.equal(c.deviation.length, 1);
  assert.equal(c.general.length, 1);
  const total = c.postHoc.length + c.deviation.length + c.general.length + c.other.length;
  assert.equal(total, findings.caveats.length);
});

test('findings: headline first, caveats before the selection tables, all rows rendered', () => {
  const html = renderFindings(findings);
  assertClean(html);
  const iHead = html.indexOf(esc(findings.headline.statement));
  const iDev = html.indexOf(esc(splitCaveats(findings.caveats).deviation[0]).slice(0, 60));
  const iTable = html.indexOf('<table');
  assert.ok(iHead >= 0 && iHead < iDev && iDev < iTable, 'headline < deviation < first table');
  for (const [crop, sel] of Object.entries(findings.selection)) {
    for (const r of sel.rows) {
      assert.ok(html.includes(esc(r.candidate)), `${crop} ${r.candidate}`);
      assert.ok(html.includes(formatNumber(r.mae, 3)), `${crop} ${r.candidate} MAE`);
      if (r.d_b2_lo != null) assert.ok(html.includes(formatCI(r.d_b2_lo, r.d_b2_hi)));
      if (r.d_b0_lo != null) assert.ok(html.includes(formatCI(r.d_b0_lo, r.d_b0_hi)));
    }
  }
  for (const s of [...findings.likely_reasons, ...findings.limitations, ...findings.next_steps]) {
    assert.ok(html.includes(inlineText(s)), s.slice(0, 40));
  }
  assert.equal((html.match(/class="is-selected"/g) ?? []).length, Object.keys(findings.selection).length);
});

test('findings numbers come from the JSON', () => {
  const f = clone(findings);
  f.headline.n_satellite_runs = 987654;
  f.selection.corn.rows[0].mae = 9.87654;
  f.interval_coverage[0].coverage = 0.4321;
  const html = renderFindings(f);
  assert.ok(html.includes('987,654'));
  assert.ok(html.includes('9.877'));
  assert.ok(html.includes('43%'));
});

test('every figure has descriptive alt text', () => {
  const html = renderFindings(findings);
  for (const g of findings.figures) {
    const alt = figureAlt(g);
    assert.ok(alt.length > 40 && !alt.startsWith('Figure:'), g.file);
    assert.ok(html.includes(`src="${esc(g.file)}" alt="${esc(alt)}"`));
  }
  assert.equal(figureAlt({ file: 'x/new.png', title: 'new' }), 'Figure: new');
});

test('accuracy: awaiting state explains the first test and the scoring', () => {
  assert.equal(isScored(live), false);
  assert.equal(firstAwaitingQuarter(live), '2026Q4');
  assert.equal(bootstrapMinQuarters(live), 8);
  const html = renderAccuracy(live, meta);
  assertClean(html);
  assert.ok(html.includes('Status: awaiting PSA release'));
  assert.ok(html.includes('The first live test is the PSA release for <strong>Q4 2026</strong>'));
  assert.ok(html.includes('at least 8 quarters'));
  assert.ok(html.includes(esc(live.primary_metric)));
  assert.ok(html.includes('first figure PSA publishes') && html.includes('revised'));
  assert.ok(!html.includes('summary-title'), 'no summary table before anything is scored');
  const awaitingCells = html.match(/class="awaiting">(?:<span class="cell-val">)?awaiting PSA release</g) ?? [];
  assert.equal(awaitingCells.length, live.rows.length);
  assert.ok(html.includes(esc(meta.definitions.area_note)));
  const expected = `${meta.labels.forecast_history_through[0].toUpperCase()}${meta.labels.forecast_history_through.slice(1)} `
    + `${quarterLabel(meta.forecast_history_through)} (same rule as the back-test); `
    + `${meta.labels.data_vintage}: ${quarterLabel(live.rows[0].data_vintage)}.`;
  assert.ok(html.includes(esc(expected)), 'history sentence from meta fields');
  assert.ok(html.includes(esc(meta.definitions.history_through)), 'history note shown');
  assert.ok(!/PSA data (up to|through)/.test(html));
});

test('accuracy: history sentence follows meta labels and fields, not fixed text', () => {
  const m = clone(meta);
  m.labels = { forecast_history_through: 'history ends', data_vintage: 'newest PSA' };
  m.forecast_history_through = '2019Q4';
  const bare = clone(live);
  for (const r of bare.rows) delete r.history_through; // fall back to meta
  const html = renderAccuracy(bare, m);
  assert.ok(html.includes('History ends Q4 2019 (same rule as the back-test); newest PSA:'));
  m.latest_forecast_quarter = '2030Q1'; // no group matches and rows lack history_through
  assert.ok(!renderAccuracy(bare, m).includes('History ends'));
});

test('accuracy: row-level history_through wins over meta when present', () => {
  const m = clone(meta);
  m.labels = { forecast_history_through: 'history ends', data_vintage: 'newest PSA' };
  m.forecast_history_through = '2019Q4';
  const la = clone(live);
  for (const r of la.rows) r.history_through = '2021Q4';
  const html = renderAccuracy(la, m);
  assert.ok(html.includes('History ends Q4 2021 (same rule as the back-test)'));
  assert.ok(!html.includes('Q4 2019'));
  m.latest_forecast_quarter = '2030Q1'; // rows still carry their own history
  assert.ok(renderAccuracy(la, m).includes('History ends Q4 2021'));
});

test('about: ERA5/C3S disclaimer and citation, Open-Meteo note and terms', () => {
  const html = renderAbout(meta);
  const era5 = meta.sources.find((s) => s.name.includes('ERA5'));
  const om = meta.sources.find((s) => s.name.includes('Open-Meteo'));
  assert.ok(era5 && om, 'both sources exported');
  for (const k of ['attribution', 'disclaimer', 'citation']) assert.ok(html.includes(esc(era5[k])), `ERA5 ${k}`);
  assert.equal(html.split(esc(era5.disclaimer)).length - 1, 1, 'disclaimer shown once even if note repeats it');
  assert.ok(html.includes(esc(om.attribution)) && html.includes(esc(om.note)), 'Open-Meteo attribution and note');
  assert.ok(html.includes(`<a href="${esc(om.terms_url)}" rel="noopener">`), 'Open-Meteo terms linked');
  const generic = sourcesHTML({ sources: [{ name: 'Y', disclaimer: 'D1', terms_url: 'https://t.example/', note: 'N1' }] });
  assert.ok(generic.includes('<dt>Disclaimer</dt><dd>D1</dd>') && generic.includes('href="https://t.example/"') && generic.includes('N1'));
  assert.ok(!sourcesHTML({ sources: [{ name: 'Z', terms_url: 'javascript:1' }] }).includes('href'));
});

test('findings: production range coverage table and caveat, never called an 80% range', () => {
  const html = productionRangeHTML(findings);
  assertClean(html);
  for (const r of findings.production_range_coverage.rows) {
    assert.ok(html.includes(`${formatNumber(r.coverage * 100)}%`), `${r.crop} coverage`);
    assert.ok(html.includes(`<td>${formatNumber(r.n)}</td>`));
  }
  assert.ok(html.includes(esc(findings.production_range_coverage.note)));
  const cav = findings.caveats.find((s) => /production range/i.test(s));
  assert.ok(html.includes(esc(cav)));
  assert.ok(!/80% (production )?range/.test(html.replace(esc(cav), '')), 'only the caveat may mention 80%');
  const page = renderFindings(findings);
  assert.ok(page.includes('prod-title'));
  const hist = findings.caveats.find((s) => s === findings.forecast_history_note);
  assert.ok(hist && page.includes(esc(hist)), 'history caveat shown');
  assert.equal(page.split(esc(cav)).length - 1, 1, 'production caveat shown once');
});

test('map attribution for geoBoundaries comes from meta.json', () => {
  const gb = meta.sources.find((s) => s.name.includes('geoBoundaries'));
  const html = mapAttributionHTML(gb);
  assert.ok(html.includes(esc(gb.attribution)));
  assert.ok(html.includes(`<a href="${esc(gb.licence_url)}" rel="noopener">${esc(gb.licence)}</a>`));
  assert.ok(html.includes(`href="${esc(gb.source_url)}"`) && html.includes(`title="${esc(gb.citation)}"`));
  assert.ok(!html.includes('CC BY 4.0'));
  const other = mapAttributionHTML({ name: 'X', attribution: 'Data: X', licence: 'L1', url: 'javascript:1' });
  assert.equal(other, 'Data: X (L1)');
  assert.equal(mapAttributionHTML(null), '');
});

test('accuracy: scored fixture renders metrics, CIs, revisions and statuses', () => {
  assert.equal(isScored(scored), true);
  const html = renderAccuracy(scored, meta);
  assertClean(html);
  assert.ok(html.includes('Status: 1 quarter scored'));
  assert.ok(html.includes('Still awaiting PSA: Q1 2027'));
  assert.ok(html.includes('summary-title'));
  assert.ok(html.includes('\u22120.012<br><span class="ci">[\u22120.030, +0.004]</span>'), 'bootstrap CI');
  assert.ok(html.includes('no CI yet (insufficient: 1 scored quarters &lt; 8)'));
  assert.ok(!/Palay \(rice\)<br><span class="role">vs/.test(html), 'awaiting crop summary omitted');
  assert.ok(html.includes('revised: 2.25 t/ha'));
  assert.ok(html.includes('B3 \u22120.100'));
  assert.ok(html.includes('inside 80% range') && html.includes('outside 80% range'));
  assert.ok(html.includes('no area forecast'));
  assert.ok(html.includes('not counted'), 'backfill marked');
  assert.ok(html.indexOf('Q1 2027, Corn') < html.indexOf('Q4 2026, Corn'), 'newest first');
  assert.ok(html.indexOf('Q4 2026, Corn') < html.indexOf('Q3 2026, Corn'));
});

test('about: every source, licence and attribution; honest method text', () => {
  const html = renderAbout(meta);
  assertClean(html);
  for (const s of meta.sources) {
    for (const k of ['name', 'licence', 'attribution']) assert.ok(html.includes(esc(s[k])), `${s.name} ${k}`);
    if (s.note) assert.ok(html.includes(esc(s.note)));
  }
  for (const word of ['PSA', 'Open-Meteo', 'ERA5', 'OpenStreetMap', 'ODbL']) {
    assert.ok(html.includes(word), word);
  }
  const gb = meta.sources.find((s) => s.name.includes('geoBoundaries'));
  for (const k of ['citation', 'source_url', 'licence_url']) assert.ok(html.includes(esc(gb[k])), `geoBoundaries ${k}`);
  assert.ok(html.includes(`<a href="${esc(gb.licence_url)}" rel="noopener">${esc(gb.licence)}</a>`));
  assert.ok(html.includes(`<dt>Latest PSA quarter loaded</dt><dd>${esc(quarterLabel(meta.data_vintage))}</dd>`));
  assert.ok(html.includes(`<dt>Forecast uses PSA history through</dt><dd>${esc(quarterLabel(meta.forecast_history_through))}`));
  assert.ok(!/PSA data (up to|through)/.test(html));
  assert.ok(html.includes(esc(meta.definitions.conditions_note)));
  assert.ok(html.includes(esc(meta.definitions.area_note)));
  assert.ok(!/satellite-predicted|predicted by satellite/i.test(html));
  const bad = sourcesHTML({ sources: [{ name: 'X', url: 'javascript:alert(1)' }] });
  assert.ok(!bad.includes('href'), 'non-http URLs are not linked');
});

test('all pages share the nav and mark the current page', () => {
  const pages = ['index.html', 'findings.html', 'accuracy.html', 'case-study.html', 'about.html'];
  for (const p of pages) {
    const html = readFileSync(`${appDir}/${p}`, 'utf8');
    const nav = /<nav class="site-nav" aria-label="Main">([\s\S]*?)<\/nav>/.exec(html);
    assert.ok(nav, `${p} has the nav`);
    const hrefs = [...nav[1].matchAll(/href="([^"]+)"/g)].map((m) => m[1]);
    assert.deepEqual(hrefs, pages, `${p} nav links`);
    const current = [...nav[1].matchAll(/href="([^"]+)" aria-current="page"/g)].map((m) => m[1]);
    assert.deepEqual(current, [p], `${p} aria-current`);
    assert.ok(html.includes('href="css/style.css"'));
    assert.equal((html.match(/<h1[\s>]/g) ?? []).length, 1, `${p} has one h1`);
  }
});

test('tableBlockHTML keeps the caption outside the scroll box and names the table', () => {
  const a = tableBlockHTML('Cap <b>x</b>', '<tr><th>H</th></tr>', '<tr><td>1</td></tr>');
  const b = tableBlockHTML('Other', '<tr><th>H</th></tr>', '');
  const id = /<p class="table-caption" id="([^"]+)">Cap <b>x<\/b><\/p>/.exec(a)?.[1];
  assert.ok(id, 'caption paragraph with an id');
  assert.ok(a.indexOf('table-caption') < a.indexOf('table-scroll'), 'caption before the scroll box');
  assert.ok(a.includes(`class="table-scroll" role="region" tabindex="0" aria-labelledby="${id}"`));
  assert.ok(a.includes(`<table class="data-table" aria-labelledby="${id}">`));
  assert.ok(!a.includes('<caption'));
  assert.ok(!b.includes(`id="${id}"`), 'ids are unique per call');
  const s = tableBlockHTML('S', '<tr></tr>', '', { stack: true });
  assert.ok(s.includes('class="data-table data-table-stack" role="table"'));
  assert.ok(s.includes('<thead role="rowgroup">') && s.includes('<tbody role="rowgroup">'));
});

test('accuracy tables label every cell for the phone card layout', () => {
  for (const la of [live, scored]) {
    const html = renderAccuracy(la, meta);
    const tds = html.match(/<td\b[^>]*>/g) ?? [];
    assert.ok(tds.length > 0);
    for (const td of tds) assert.match(td, /role="cell" data-label="[^"]+"/);
    assert.ok(!html.includes('<caption'));
  }
});
