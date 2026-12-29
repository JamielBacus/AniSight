// Run with: node --test 'app/tests/*.test.mjs'
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  formatDate, quarterSpan, sameQuarterLastYear, buildChartSeries, chartTableRows, chartSummary,
  vsLast5Sentence, flagMessages, forecastFlags, indexAnomWords, formatMm, conditionsLines, regroupNotes,
  forecastCard, backtestSentence, partialWindowFlag, productionRangeLabel, productionCoverageText,
  noNormalRegroupNote,
} from '../js/lib/detail.js';
import { vsLast5Short } from '../js/lib/format.js';

const row = (y, q, extra = {}) => ({
  y, q, actual: 3, pred: 3.1, lo: 2.8, hi: 3.4, b0: 3.2, b2: 3.0, flags: [], ...extra,
});

const fRow = {
  model: 'B3', data_vintage: '2026Q3', yield: 2.732, lo: 2.277, hi: 3.225, b0: 2.949, b2: 2.532,
  history_last_year: 2025, history_through: '2025Q4',
  area_ha: 1849, area_source: 'last_year', production_mt: 5052, production_lo_yield_only_mt: 4211,
  production_hi_yield_only_mt: 5963, pct: 27.1, flags: [],
  conditions: {
    rain_anom: null, rain_pct: null, ndvi_anom: 0.038, evi_anom: -0.095,
    window_start: '2026-07-01', window_end: '2026-12-31', data_through: '2026-09-30', partial_window: true,
  },
};

test('formatDate, quarterSpan, sameQuarterLastYear', () => {
  assert.equal(formatDate('2026-09-30'), '30 Sep 2026');
  assert.equal(formatDate(null), null);
  assert.deepEqual(quarterSpan('2020Q3', '2021Q2'), ['2020Q3', '2020Q4', '2021Q1', '2021Q2']);
  assert.deepEqual(quarterSpan('2021Q2', '2020Q3'), []);
  assert.equal(sameQuarterLastYear('2026Q4'), '2025Q4');
});

test('buildChartSeries: null band stays null and missing quarters are gaps', () => {
  const rows = [
    row(2014, 4, { lo: null, hi: null }),
    row(2015, 1),
    // 2015Q2..2015Q3 missing (unit regrouped)
    row(2015, 4, { flags: ['outlier'] }),
  ];
  const s = buildChartSeries(rows);
  assert.deepEqual(s.labels, ['2014Q4', '2015Q1', '2015Q2', '2015Q3', '2015Q4']);
  assert.deepEqual(s.lo, [null, 2.8, null, null, 2.8]);
  assert.deepEqual(s.actual, [3, 3, null, null, 3]);
  assert.deepEqual(s.outlier, [false, false, false, false, true]);
  assert.equal(s.hasBand, true);
  assert.equal(s.forecast, null);
  assert.ok(!s.lo.includes(0), 'no zeros substituted for missing intervals');
});

test('buildChartSeries: forecast quarter appended with its B0/B2', () => {
  const s = buildChartSeries([row(2026, 2), row(2026, 3)], { forecastQuarter: '2026Q4', forecastRow: fRow });
  assert.deepEqual(s.labels, ['2026Q2', '2026Q3', '2026Q4']);
  assert.equal(s.pred[2], null);
  assert.equal(s.actual[2], null);
  assert.equal(s.b0[2], 2.949);
  assert.equal(s.b2[2], 2.532);
  assert.deepEqual(s.forecast, { x: '2026Q4', y: 2.732, lo: 2.277, hi: 3.225, b0: 2.949, b2: 2.532 });
});

test('buildChartSeries: no band at all', () => {
  const s = buildChartSeries([row(2012, 1, { lo: null, hi: null })]);
  assert.equal(s.hasBand, false);
});

test('chartTableRows newest first, forecast on top; chartSummary', () => {
  const rows = chartTableRows([row(2026, 2), row(2026, 3, { flags: ['outlier', 'preliminary'] })],
    { forecastQuarter: '2026Q4', forecastRow: fRow });
  assert.deepEqual(rows.map((r) => r.quarter), ['2026Q4', '2026Q3', '2026Q2']);
  assert.equal(rows[0].kind, 'forecast');
  assert.equal(rows[0].preliminary, false);
  assert.equal(rows[0].actual, 'not yet published');
  assert.equal(rows[0].range, '2.28\u20133.23');
  assert.equal(rows[1].outlier, true);
  assert.equal(rows[1].preliminary, true);
  const s = buildChartSeries([row(2026, 2)], { forecastQuarter: '2026Q4', forecastRow: fRow });
  const text = chartSummary('Davao City', 'Corn', s);
  assert.match(text, /Q2 2026 to Q4 2026/);
  assert.match(text, /1 PSA figures/);
  assert.match(text, /Q4 2026 forecast is 2\.73 t\/ha/);
  assert.equal(chartSummary('X', 'Corn', buildChartSeries([])), 'No history for X.');
});

test('flagMessages: known wording, meta fallback, name fallback', () => {
  const m = flagMessages(['b0_fallback', 'new_flag', 'other_thing'], { new_flag: 'from meta' });
  assert.match(m[0].text, /same quarter last year/);
  assert.equal(m[1].text, 'from meta');
  assert.equal(m[2].text, 'other thing');
  assert.deepEqual(flagMessages(undefined), []);
});

test('flagMessages: preliminary flag reads as a plain sentence', () => {
  const defs = { preliminary: 'PSA may revise these figures. ... this flag marks the 4 most recent published quarters.' };
  const [m] = flagMessages(['preliminary'], defs);
  assert.equal(m.text, 'Preliminary PSA figure: PSA may revise these figures in later releases.');
  assert.doesNotMatch(m.text, /this flag/);
});

test('forecastFlags adds area fallbacks', () => {
  assert.deepEqual(forecastFlags(fRow), []);
  assert.deepEqual(forecastFlags({ ...fRow, area_source: 'unit_mean' }), ['area_unit_mean']);
  assert.deepEqual(forecastFlags({ ...fRow, area_ha: null, area_source: null }), ['no_area_forecast']);
  assert.deepEqual(forecastFlags(null), []);
});

test('indexAnomWords and formatMm', () => {
  assert.equal(indexAnomWords(0.038, 'NDVI'), 'NDVI 0.04 above normal');
  assert.equal(indexAnomWords(-0.095, 'EVI'), 'EVI 0.10 below normal');
  assert.equal(indexAnomWords(0.003, 'EVI'), 'EVI about normal');
  assert.equal(indexAnomWords(null, 'EVI'), null);
  assert.equal(formatMm(335.2), '+335 mm');
  assert.equal(formatMm(-1234.4), '\u22121,234 mm');
  assert.equal(formatMm(null), null);
});

test('conditionsLines: forecast quarter with partial window and no rainfall', () => {
  const { lines, notes } = conditionsLines(fRow.conditions);
  assert.equal(lines[0].text, 'Rainfall: not yet available for this quarter');
  assert.equal(lines.length, 2, 'NDVI/EVI lines are replaced by one greenness line');
  assert.equal(lines[1].text, 'Greenness: available after the quarter ends '
    + "(this quarter's imagery so far would be compared with full-quarter history)");
  assert.equal(notes.length, 1);
  assert.match(notes[0], /data through 30 Sep 2026/);
  assert.match(notes[0], /1 Jul 2026\u201331 Dec 2026/);
  // No anomaly value leaks into any text while the window is partial.
  const all = JSON.stringify({ lines, notes, flag: partialWindowFlag(fRow.conditions) });
  assert.doesNotMatch(all, /NDVI|EVI|0\.04|0\.10|above normal|below normal|may change/);
});

test('conditionsLines: partial_window false keeps NDVI/EVI', () => {
  const { lines } = conditionsLines({ ...fRow.conditions, partial_window: false });
  assert.equal(lines[1].text, 'Greenness (NDVI) 0.04 above normal');
  assert.equal(lines[2].text, 'Greenness (EVI) 0.10 below normal');
});

test('conditionsLines: historical quarter', () => {
  const { lines, notes } = conditionsLines({ rain_pct: 43.8, rain_anom: 335.2, ndvi_anom: -0.004, evi_anom: null });
  assert.equal(lines[0].text, 'Rainfall 44% above normal (+335 mm)');
  assert.equal(lines[1].text, 'Greenness (NDVI) about normal');
  assert.equal(lines[2].text, 'Greenness (EVI): no data');
  assert.deepEqual(notes, []);
});

const features = [
  { properties: { unit: 'Davao City', members: ['Davao City'], first: '2012Q1', last: '2026Q4' } },
  { properties: { unit: 'Davao del Sur', members: ['Davao del Sur'], first: '2019Q1', last: '2026Q4' } },
  { properties: { unit: 'Davao del Sur+Davao City', members: ['Davao del Sur', 'Davao City'], first: '2021Q1', last: '2025Q1' } },
  { properties: { unit: 'Davao del Sur+Davao Occidental', members: ['Davao del Sur', 'Davao Occidental'], first: '2012Q1', last: '2018Q4' } },
  { properties: { unit: 'Davao Oriental', members: ['Davao Oriental'], first: '2012Q1', last: '2026Q4' } },
];

test('regroupNotes', () => {
  const city = regroupNotes('Davao City', features);
  assert.equal(city.length, 1);
  assert.match(city[0], /^Q1 2021\u2013Q1 2025: PSA reported Davao City together with Davao del Sur as "Davao del Sur\+Davao City"/);
  const sur = regroupNotes('Davao del Sur', features);
  assert.equal(sur.length, 2);
  assert.match(sur[0], /^Q1 2012\u2013Q4 2018/);
  const combo = regroupNotes('Davao del Sur+Davao City', features);
  assert.deepEqual(combo, ['Combined reporting unit: PSA reported Davao del Sur and Davao City together from Q1 2021 to Q1 2025.']);
  assert.deepEqual(regroupNotes('Davao Oriental', features), []);
});

test('noNormalRegroupNote: present only when a combined unit overlaps Y-5..Y-1', () => {
  const note = (unit, quarter, pct = null) => noNormalRegroupNote({ unit, quarter, pct, features });
  const city = 'PSA reported it as part of Davao del Sur+Davao City in 2021\u20132025';
  assert.equal(note('Davao City', '2026Q4'), city);
  // 2026: window 2021-2025; the 2012-2018 combination is outside it.
  assert.equal(note('Davao del Sur', '2026Q4'), city);
  // 2020: window 2015-2019 overlaps only Davao del Sur+Davao Occidental.
  assert.equal(note('Davao del Sur', '2020Q2'),
    'PSA reported it as part of Davao del Sur+Davao Occidental in 2012\u20132018');
  // 2022: window 2017-2021 overlaps both.
  assert.equal(note('Davao del Sur', '2022Q1'),
    'PSA reported it as part of Davao del Sur+Davao Occidental in 2012\u20132018 '
    + 'and as part of Davao del Sur+Davao City in 2021\u20132025');
  // 2031: window 2026-2030, after the combination ended -> no note.
  assert.equal(note('Davao City', '2031Q4'), null);
  // 2020: window 2015-2019 ends before 2021 -> no note for Davao City.
  assert.equal(note('Davao City', '2020Q4'), null);
  assert.equal(note('Davao City', '2026Q4', 3.1), null, 'only when the normal is missing');
  assert.equal(note('Davao Oriental', '2026Q4'), null);
  assert.equal(note('Davao del Sur+Davao City', '2022Q1'), null, 'not for the combined unit itself');
  assert.equal(note('Davao City', 'bad'), null);
});

test('n/a wording with and without the regroup note', () => {
  const n = 'PSA reported it as part of Davao del Sur+Davao City in 2021\u20132025';
  assert.equal(vsLast5Short(null, n),
    `n/a: fewer than 3 of the last 5 years reported for this area (${n})`);
  assert.equal(vsLast5Short(null), 'n/a: fewer than 3 of the last 5 years reported for this area');
  assert.equal(vsLast5Short(2.4, n), '+2% vs last 5 years');
  assert.equal(vsLast5Sentence(null, '2026Q4', { nYears: 1, regroupNote: n }),
    `Compared with the last 5 years: n/a, fewer than 3 of the last 5 years reported for this area (1 of 5 for Q4; ${n}).`);
  const c = forecastCard({ ...fRow, pct: null, normal_5y_n_years: 1 }, { quarter: '2026Q4', regroupNote: n });
  assert.match(c.vsNormal, /\(1 of 5 for Q4; PSA reported it as part of Davao del Sur\+Davao City in 2021\u20132025\)\.$/);
});

test('forecastCard: area, production range, note and model wording', () => {
  const c = forecastCard(fRow, {
    quarter: '2026Q4',
    note: 'assumes the same harvested area as the same quarter last year',
    rangeNote: "range from yield uncertainty only; area held at last year's value",
  });
  assert.equal(c.yieldText, '2.73 t/ha (80% range 2.28\u20133.23 t/ha)');
  assert.equal(c.vsNormal, "Forecast about 27% above the last 5 years' Q4 average.");
  assert.match(c.area, /^1,849 ha \(PSA harvested area for Q4 2025; not a forecast of planted area\)$/);
  assert.equal(c.production,
    "5,052 t (4,211\u20135,963 t: range from yield uncertainty only (area held at last year's value))");
  assert.doesNotMatch(c.production, /80%/);
  assert.equal(c.productionCoverage, null);
  assert.match(c.model, /blends the same quarter last year \(2\.95 t\/ha\) with the area's average \+ trend \(2\.53 t\/ha\)/);
  assert.doesNotMatch(JSON.stringify(c), /satellite/i);
  assert.equal(forecastCard(null, { quarter: '2026Q4' }), null);
});

test('forecastCard: no area forecast and unit-mean area', () => {
  const none = forecastCard({ ...fRow, area_ha: null, production_mt: null }, { quarter: '2026Q4' });
  assert.match(none.area, /No area forecast/);
  assert.equal(none.production, 'no production forecast');
  const mean = forecastCard({ ...fRow, area_source: 'unit_mean' }, { quarter: '2026Q4' });
  assert.match(mean.area, /average PSA harvested area/);
  const noNormal = forecastCard({ ...fRow, pct: null, normal_5y: null, normal_5y_n_years: 1 }, { quarter: '2026Q4' });
  assert.equal(noNormal.vsNormal,
    'Compared with the last 5 years: n/a, fewer than 3 of the last 5 years reported for this area (1 of 5 for Q4).');
});

test('vsLast5Sentence', () => {
  assert.equal(vsLast5Sentence(2.4, '2026Q4', { nYears: 5 }), "Forecast about 2% above the last 5 years' Q4 average.");
  assert.equal(vsLast5Sentence(0.3, '2026Q4'), "Forecast about the last 5 years' Q4 average.");
  assert.equal(vsLast5Sentence(-3.4, '2020Q2', { subject: 'B3 back-test', nYears: 4 }),
    "B3 back-test about 3% below the last 5 years' Q2 average (4 of the 5 years reported).");
  assert.match(vsLast5Sentence(null, '2020Q2', { subject: 'B3 back-test' }), /^Compared with the last 5 years: n\/a, fewer than 3/);
});

test('backtestSentence', () => {
  assert.match(backtestSentence(row(2026, 3, { actual: 3.911, pred: 4.145, lo: 3.789, hi: 4.58 })),
    /PSA figure 3\.91 t\/ha\. AniSight's estimate 4\.15 t\/ha \(80% range 3\.79\u20134\.58 t\/ha\).*inside the 80% range/);
  assert.match(backtestSentence(row(2026, 3, { actual: 5 })), /above the 80% range/);
  assert.match(backtestSentence(row(2013, 1, { lo: null, hi: null })), /no 80% range for this quarter/);
  assert.equal(backtestSentence(null), null);
  assert.match(backtestSentence(row(2026, 3, { flags: ['preliminary'] })),
    /^PSA figure 3\.00 t\/ha \(preliminary; PSA may revise it\)\. AniSight's estimate/);
});

test('partialWindowFlag: short pointer only for partial windows', () => {
  const t = partialWindowFlag({ partial_window: true, data_through: '2026-09-30' });
  assert.match(t, /through 30 Sep 2026/);
  assert.match(t, /greenness is shown after the quarter ends/);
  assert.doesNotMatch(t, /anomal|uses imagery/i);
  assert.match(t, /does not use it/);
  assert.doesNotMatch(t, /satellite-predicted/i);
  assert.equal(partialWindowFlag({ partial_window: false }), null);
  assert.equal(partialWindowFlag(null), null);
});

test('production range: label from forecast.json note, coverage from findings or meta', () => {
  const note = "range from yield uncertainty only; area held at last year's value";
  assert.equal(productionRangeLabel(note), "range from yield uncertainty only (area held at last year's value)");
  assert.equal(productionRangeLabel(null), 'range from yield uncertainty only');
  const findings = { production_range_coverage: { rows: [
    { crop: 'corn', model: 'B3', n: 237, coverage: 0.6878, years: '2015-2026' },
    { crop: 'palay', model: 'B3', n: 237, coverage: 0.5612, years: '2015-2026' },
  ] } };
  const definitions = { production_range: 'Not an 80% range for production. Back-test coverage: corn 69%' };
  assert.equal(productionCoverageText('palay', { findings, definitions }),
    'In the back-test this range held the PSA production in 56% of palay quarters (n=237, 2015-2026).');
  assert.equal(productionCoverageText('corn', { findings: null, definitions }), definitions.production_range);
  assert.equal(productionCoverageText('corn', {}), null);
  const cov = productionCoverageText('corn', { findings });
  const c = forecastCard(fRow, { quarter: '2026Q4', rangeNote: note, coverage: cov });
  assert.equal(c.productionCoverage, cov);
  assert.match(cov, /69% of corn quarters/);
  // Old field names are no longer read.
  const old = { ...fRow, production_lo_yield_only_mt: undefined, production_hi_yield_only_mt: undefined,
    production_lo_mt: 1, production_hi_mt: 2 };
  assert.equal(forecastCard(old, { quarter: '2026Q4', rangeNote: note, coverage: cov }).production, '5,052 t');
});

test('forecast card fields used for the history sentence come from forecast rows', () => {
  assert.equal(fRow.history_through, '2025Q4');
  assert.equal(fRow.data_vintage, '2026Q3');
});
