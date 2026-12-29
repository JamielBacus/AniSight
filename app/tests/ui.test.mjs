// Range-bar scale, the large figures and the shared page shell.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { rangeScale, positionOnScale, contrastRatio } from '../js/lib/format.js';
import { forecastStats } from '../js/lib/detail.js';
import { keyFiguresHTML } from '../js/lib/pages.js';
import { renderCaseStudy, errorBarsHTML } from '../js/lib/case.js';

const read = (p) => readFileSync(new URL(`../${p}`, import.meta.url), 'utf8');
const json = (n) => JSON.parse(read(`data/${n}.json`));
const [forecast, predictions, ranges, findings] = ['forecast', 'predictions', 'ranges', 'findings'].map(json);

test('rangeScale covers every value and positions stay in order', () => {
  const s = rangeScale([{ lo: 2.41, hi: 2.93, value: 2.64, normal5y: 2.73, actual: null },
    { lo: 4.73, hi: 5.75, value: 5.18, normal5y: null, actual: 6.02 }]);
  assert.deepEqual(s, { min: 2, max: 6.5 });
  assert.equal(positionOnScale(2, s), 0);
  assert.equal(positionOnScale(6.5, s), 100);
  assert.equal(positionOnScale(99, s), 100);
  assert.ok(positionOnScale(2.41, s) < positionOnScale(2.64, s));
  assert.equal(rangeScale([{ lo: null, hi: null }]), null);
});

test('every published value lies inside its scale', () => {
  for (const units of Object.values(predictions)) {
    for (const rows of Object.values(units)) {
      for (const r of rows) {
        const vals = [r.lo, r.hi, r.pred, r.normal_5y, r.actual].filter((v) => v !== null);
        const s = rangeScale([{ lo: r.lo, hi: r.hi, value: r.pred, normal5y: r.normal_5y, actual: r.actual }]);
        assert.ok(s.min < s.max && vals.every((v) => v >= s.min && v <= s.max));
      }
    }
  }
});

test('forecastStats: figures match the data for every live forecast', () => {
  for (const [crop, units] of Object.entries(forecast.forecasts)) {
    for (const [unit, row] of Object.entries(units)) {
      const stats = forecastStats(row, { quarter: forecast.target_quarter, ranges, crop, unit });
      assert.equal(stats.length, 3);
      assert.doesNotMatch(JSON.stringify(stats), /NaN|undefined|null/);
      const a = ranges.crops[crop].areas[unit];
      assert.equal(stats[2].value, `${Math.round(a.share * 100)}%`);
      assert.equal(stats[2].warn, a.below_target);
      if (a.below_target) assert.match(stats[2].sub, /rough guide/);
      if (row.pct === null) assert.match(stats[0].sub, /fewer than 3/);
    }
  }
});

test('forecastStats: no forecast, no area forecast, no ranges file', () => {
  assert.deepEqual(forecastStats(null, {}), []);
  const s = forecastStats({ pct: null, area_ha: null, production_mt: null }, { quarter: '2026Q4', ranges: null, crop: 'corn', unit: 'X' });
  assert.deepEqual(s.map((x) => x.value), ['n/a', 'n/a']);
});

test('key figures on the findings page come from findings.json', () => {
  const html = keyFiguresHTML(findings);
  assert.match(html, new RegExp(`${findings.headline.n_better_than_b2} of ${findings.headline.n_satellite_runs}`));
  for (const c of findings.interval_coverage) assert.ok(html.includes(`${Math.round(c.coverage * 100)}%`));
  assert.equal(keyFiguresHTML({}), '');
});

test('header, forecast and test colours are readable', () => {
  const css = read('css/style.css');
  const v = (n) => new RegExp(`--${n}: (#[0-9a-f]{6})`).exec(css)[1];
  assert.ok(contrastRatio('#ffffff', v('accent')) >= 4.5);
  for (const n of ['forecast', 'test']) assert.ok(contrastRatio('#ffffff', v(n)) >= 3, n);
});

test('all pages share the header, icon and one h1', () => {
  for (const p of ['index', 'findings', 'accuracy', 'about', 'case-study']) {
    const html = read(`${p}.html`);
    assert.equal(html.match(/<h1/g).length, 1, p);
    assert.match(html, /class="brand"><a href="index.html">/, p);
    assert.match(html, /favicon\.svg/, p);
    assert.equal(html.match(/aria-current="page"/g).length, 1, p);
    assert.match(html, /og:image" content="https:\/\/anisight-app\.vercel\.app\/assets\/share-card\.png"/, p);
    assert.match(html, /<a href="case-study\.html"/, p);
    assert.ok(html.includes('Built by Jamiel Myles Bacus'), p);
    assert.ok(html.includes('href="https://www.linkedin.com/in/jamiel-myles-bacus-49380b37a/"'), p);
  }
});

test('link preview image is a 1200 x 630 PNG small enough to share', () => {
  const png = readFileSync(new URL('../assets/share-card.png', import.meta.url));
  assert.equal(png.toString('latin1', 1, 4), 'PNG');
  assert.deepEqual([png.readUInt32BE(16), png.readUInt32BE(20)], [1200, 630]);
  assert.ok(png.length < 300_000);
});

test('case study: figures come from the data and the wording still holds', () => {
  const live = json('live_accuracy');
  const html = renderCaseStudy(findings, live);
  assert.doesNotMatch(html, /undefined|NaN|\[object/);
  assert.equal(html.split('https://www.linkedin.com/in/jamiel-myles-bacus-49380b37a/').length - 1, 2, 'byline and contact link');
  assert.ok(html.includes(`I ran ${findings.headline.n_satellite_runs} models`));
  // Claims made in words: rewrite the page if one of these stops being true.
  assert.equal(findings.headline.satellite_improved, false);
  const ours = (crop) => findings.selection[crop].rows.find((r) => r.selected);
  assert.ok(ours('palay').d_b0_hi < 0, 'rice clearly beats last year');
  for (const c of ['palay', 'corn']) {
    assert.equal(ours(c).candidate, 'B3');
    assert.ok(findings.selection[c].rows.every((r) => r.mae >= ours(c).mae));
  }
  const changed = structuredClone(findings);
  changed.headline.n_satellite_runs = 987654;
  assert.match(renderCaseStudy(changed, live), /987,654/);
  assert.equal(errorBarsHTML({}), '');
});
