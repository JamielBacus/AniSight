// Wording and tables built from app/data/ranges.json (cropyield range-check).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { rangeReliability, psaUpdatedSentence } from '../js/lib/detail.js';
import { areaCoverageHTML, renderFindings } from '../js/lib/pages.js';

const ranges = {
  target: 0.8, years: '2015-2026', psa_data_through: '2026Q3', psa_updated: '2026-10-29T01:00:00Z',
  method: 'From past errors.',
  crops: {
    palay: {
      tested: 249, held: 203, share: 0.8153, limits: ['Cannot see typhoons.'],
      areas: {
        'Davao del Norte': { tested: 47, held: 44, share: 0.9362, below_target: false },
        'Davao <Occidental>': { tested: 31, held: 22, share: 0.7097, below_target: true },
      },
    },
  },
};

test('rangeReliability: crop, good area, weak area and unknown area', () => {
  const ok = rangeReliability(ranges, 'palay', 'Davao del Norte');
  assert.equal(ok.crop, "The range aims to hold PSA's figure 80% of the time. In the back-test (2015\u20132026) it did so for palay in 203 of 249 past quarters (82%).");
  assert.equal(ok.area, 'For Davao del Norte it held 44 of 47 past quarters (94%).');
  assert.deepEqual(ok.limits, ['Cannot see typhoons.']);
  assert.match(rangeReliability(ranges, 'palay', 'Davao <Occidental>').area, /22 of 31 .*\(71%\), below the 80% goal\. Treat .* rough guide\.$/);
  assert.match(rangeReliability(ranges, 'palay', 'New').area, /^New has no past quarters/);
});

test('missing ranges.json leaves the page working', () => {
  assert.equal(rangeReliability(null, 'palay', 'Davao del Norte'), null);
  assert.equal(rangeReliability(ranges, 'corn', 'Davao del Norte'), null);
  assert.equal(psaUpdatedSentence(null, '2026Q3'), null);
  assert.equal(areaCoverageHTML(null), '');
  assert.doesNotMatch(renderFindings({}), /area-cov-title/);
});

test('PSA date shows only when the file matches the forecast data', () => {
  assert.equal(psaUpdatedSentence(ranges, '2026Q3'), 'PSA data last updated 29 Oct 2026.');
  assert.equal(psaUpdatedSentence(ranges, '2026Q4'), null);
});

test('areaCoverageHTML: one escaped row per area, weak areas marked in words', () => {
  const html = areaCoverageHTML(ranges);
  assert.equal(html.match(/<tr><th scope="row">/g).length, 2);
  assert.match(html, /Davao &lt;Occidental&gt;/);
  assert.match(html, /71%[^<]* \(below goal\)/);
  assert.doesNotMatch(html, /94%[^<]*below goal|NaN|undefined/);
  assert.match(renderFindings({}, ranges), /area-cov-title/);
});
