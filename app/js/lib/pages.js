// Pure render helpers for findings.html, accuracy.html and about.html. Each function
// takes the parsed JSON from app/data/ and returns an HTML string; no DOM access, so the
// logic is testable with `node --test 'app/tests/*.test.mjs'`. Every number shown comes
// from the JSON; text from the JSON is escaped before it is inserted.
import {
  CROPS, CROP_LABELS, isNum, formatNumber, formatYield, formatRange, quarterLabel,
  quarterIndex, historyVintageSentence, DEFAULT_LABELS,
} from './format.js';
import { formatDate } from './detail.js';

const MINUS = '\u2212';
const EN_DASH = '\u2013';
const DASH = '\u2014';

// ---------------------------------------------------------------- basics

/** Escape text for HTML element content and attribute values. */
export function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}

/** Escape, then turn `backtick` spans into <code>. */
export function inlineText(s) {
  return esc(s).replace(/`([^`]+)`/g, '<code>$1</code>');
}

/** Signed number: 0.0123 -> "+0.012", -0.02 -> "−0.020", 0 -> "0.000". */
export function formatSigned(v, digits = 3) {
  if (!isNum(v)) return DASH;
  const r = Number(v.toFixed(digits));
  if (r === 0) return (0).toFixed(digits);
  return `${r > 0 ? '+' : MINUS}${Math.abs(r).toFixed(digits)}`;
}

/** "[−0.045, −0.003]"; empty string when either end is missing. */
export function formatCI(lo, hi, digits = 3) {
  if (!isNum(lo) || !isNum(hi)) return '';
  return `[${formatSigned(lo, digits)}, ${formatSigned(hi, digits)}]`;
}

/** Share 0..1 as a whole percent: 0.8434 -> "84%". */
export function formatShare(v) {
  return isNum(v) ? `${formatNumber(v * 100, 0)}%` : DASH;
}

/** "Plain" reading of a 95% CI of a difference (candidate − reference, lower is better). */
export function ciVerdict(lo, hi) {
  if (!isNum(lo) || !isNum(hi)) return null;
  if (hi < 0) return 'better (CI below zero)';
  if (lo > 0) return 'worse (CI above zero)';
  return 'no clear difference (CI includes zero)';
}

function cropLabel(c) {
  return CROP_LABELS[c] ?? c;
}

function cropsIn(obj) {
  const keys = Object.keys(obj ?? {});
  return [...CROPS.filter((c) => keys.includes(c)), ...keys.filter((c) => !CROPS.includes(c))];
}

function yearSpan(pair) {
  return Array.isArray(pair) && pair.length === 2 ? `${pair[0]}${EN_DASH}${pair[1]}` : '';
}

let tableSeq = 0;

/**
 * A data table with its caption kept outside the horizontal scroll box, so on a phone the
 * caption wraps and stays in view while the table scrolls. The caption paragraph names
 * both the scroll region (focusable, so keyboard users can scroll it) and the table.
 * `stack: true` adds ARIA table roles and lets CSS show each row as a card on phones
 * (cells need `data-label`); the roles keep table semantics when CSS changes `display`.
 */
export function tableBlockHTML(captionHtml, headHtml, bodyHtml, { stack = false } = {}) {
  tableSeq += 1;
  const id = `table-cap-${tableSeq}`;
  const cls = stack ? 'data-table data-table-stack' : 'data-table';
  const role = stack ? ' role="table"' : '';
  return `<div class="table-block">
<p class="table-caption" id="${id}">${captionHtml}</p>
<div class="table-scroll" role="region" tabindex="0" aria-labelledby="${id}">
<table class="${cls}"${role} aria-labelledby="${id}">
<thead${stack ? ' role="rowgroup"' : ''}>${headHtml}</thead>
<tbody${stack ? ' role="rowgroup"' : ''}>${bodyHtml}</tbody></table></div></div>`;
}

function listHTML(items, cls = '') {
  if (!items?.length) return '<p>None listed.</p>';
  return `<ul${cls ? ` class="${cls}"` : ''}>${items.map((t) => `<li>${inlineText(t)}</li>`).join('')}</ul>`;
}

// ---------------------------------------------------------------- findings

export const ERA_LABELS = { modis: 'MODIS era', s2: 'Sentinel-2 era' };

/**
 * Split findings.caveats into the B3 post-hoc caveats, the Requirement 6.1 deviation
 * and the rest, by their text prefix (the export writes them in a fixed form).
 */
export function splitCaveats(caveats = [], crops = CROPS) {
  const out = { postHoc: [], deviation: [], general: [], other: [] };
  for (const c of caveats) {
    const s = String(c);
    if (/^Deviation from Requirement/i.test(s)) out.deviation.push(s);
    else if (/^Caveats\./.test(s)) out.general.push(s);
    else if (crops.some((k) => s.startsWith(`${k}:`)) && /post hoc|after seeing/i.test(s)) {
      out.postHoc.push(s);
    } else out.other.push(s);
  }
  return out;
}

/** Short key for the model names used in the technical tables. */
export function modelKeyHTML() {
  return `<p class="model-key"><strong>Names in the tables:</strong> <b>B3</b> is AniSight's forecast, a
blend of <b>B0</b> (same quarter last year) and <b>B2</b> (the area's average + trend).</p>`;
}

/** Large figures for the top of the findings page, all read from findings.json. */
export function keyFiguresHTML(f) {
  const h = f?.headline ?? {};
  const tiles = [];
  if (isNum(h.n_satellite_runs)) {
    tiles.push([`${formatNumber(h.n_better_than_b2)} of ${formatNumber(h.n_satellite_runs)}`,
      'satellite and rainfall models clearly beat a simple average + trend']);
  }
  // One tile per measure, crops in the site's usual order: "6.7% / 10.5%".
  const pair = (values, text) => {
    const has = CROPS.filter((c) => values[c]);
    if (has.length) tiles.push([has.map((c) => values[c]).join(' / '), `${text}, ${has.map((c) => cropLabel(c).toLowerCase()).join(' / ')}`]);
  };
  const error = {};
  for (const c of cropsIn(f?.selection)) {
    const r = f.selection[c]?.rows?.find((x) => x.selected);
    if (r) error[c] = `${formatNumber(r.mape, 1)}%`;
  }
  pair(error, 'typical error in past tests');
  const held = Object.fromEntries((f?.interval_coverage ?? []).map((c) => [c.crop, formatShare(c.coverage)]));
  pair(held, 'of PSA figures fell inside the 80% range');
  if (!tiles.length) return '';
  return `<ul class="stats key-figures" aria-label="Key figures">${tiles.map(([v, t]) => (
    `<li class="stat"><span class="stat-value">${v}</span> <span class="stat-sub">${esc(t)}</span></li>`)).join('')}</ul>`;
}

export function headlineHTML(f) {
  const h = f?.headline ?? {};
  return `<section class="headline card" aria-labelledby="headline-title">
  <h2 id="headline-title">Main result</h2>
  <p class="headline-statement"><strong>${esc(h.statement)}</strong></p>
  ${keyFiguresHTML(f)}
  <p>The forecast shown on the map is therefore built from PSA history only. Rainfall and
  satellite greenness appear on the map page as context, not used in the forecast.</p>
  <p class="note">${esc(h.detail)}</p>
  ${modelKeyHTML()}
</section>`;
}

/** One crop's selection table (candidates vs B2 and vs B0 with 95% CIs). */
export function selectionTableHTML(crop, sel, nTestYears) {
  const rows = (sel?.rows ?? []).map((r) => {
    const mark = r.selected ? ' <strong class="tag">Selected</strong>' : '';
    const ph = r.post_hoc ? ' <span class="tag tag-muted">post hoc</span>' : '';
    const d = (v, lo, hi, isRef) => (isRef
      ? '<td>reference</td>'
      : `<td>${formatSigned(v)}<br><span class="ci">${formatCI(lo, hi)}</span></td>`);
    return `<tr${r.selected ? ' class="is-selected"' : ''}>
  <th scope="row">${esc(r.candidate)}${mark}${ph}<br><span class="role">${esc(r.role)}</span></th>
  <td>${formatNumber(r.mae, 3)}</td><td>${formatNumber(r.rmse, 3)}</td><td>${formatNumber(r.mape, 1)}%</td>
  ${d(r.d_b2, r.d_b2_lo, r.d_b2_hi, r.candidate === 'B2')}
  ${d(r.d_b0, r.d_b0_lo, r.d_b0_hi, r.candidate === 'B0')}
  <td>${r.qualifies ? 'yes' : 'no'}</td>
</tr>`;
  }).join('\n');
  const n = sel?.rows?.[0]?.n;
  const years = isNum(nTestYears) ? ` over ${nTestYears} test years` : '';
  return tableBlockHTML(
    `${esc(cropLabel(crop))}: candidates scored on ${formatNumber(n)} held-out rows${years}.
Selected: <strong>${esc(sel?.selected)}</strong>.`,
    `<tr><th scope="col">Candidate</th><th scope="col">MAE (t/ha)</th><th scope="col">RMSE (t/ha)</th>
<th scope="col">MAPE</th><th scope="col">Δ MAE vs B2 [95% CI]</th><th scope="col">Δ MAE vs B0 [95% CI]</th>
<th scope="col">Qualifies</th></tr>`,
    `\n${rows}\n`,
  );
}

export function selectionSectionHTML(f) {
  const sel = f?.selection ?? {};
  const crops = cropsIn(sel);
  const cav = splitCaveats(f?.caveats, crops);
  const models = crops.map((c) => `${cropLabel(c)}: ${esc(sel[c]?.selected)}`).join('; ');
  const nYears = f?.counts?.n_test_years;
  return `<section aria-labelledby="selection-title">
  <h2 id="selection-title">Which forecast was selected</h2>
  <p class="selected-line"><strong>Selected model. ${models}.</strong> B3 is the average, in
  log-yield, of B0 ("same quarter last year") and B2 ("average + trend" for the same area
  and quarter).</p>
  <div class="callout" role="note" aria-labelledby="caveat-title">
    <h3 id="caveat-title">Read this with the result</h3>
    ${listHTML([...cav.postHoc, ...cav.general, ...cav.deviation])}
  </div>
  <p class="note">Δ MAE is the candidate's MAE minus the baseline's, in t/ha; negative means
  more accurate. Brackets give the 95% bootstrap confidence interval. "Qualifies" is the
  selection rule's test (see the deviation note above).</p>
  ${crops.map((c) => `<h3>${esc(cropLabel(c))}</h3>\n${selectionTableHTML(c, sel[c], nYears)}`).join('\n')}
</section>`;
}

export function satelliteSectionHTML(f) {
  const best = f?.best_satellite ?? [];
  const models = f?.models ?? [];
  const h = f?.headline ?? {};
  const bestRows = best.map((b) => `<tr><th scope="row">${esc(cropLabel(b.crop))}</th>
<td>${esc(ERA_LABELS[b.era] ?? b.era)}</td><td>${esc(b.model)}</td><td>${formatNumber(b.mae, 3)}</td>
<td>${formatSigned(b.mae_diff)} <span class="ci">${formatCI(b.mae_diff_ci_low, b.mae_diff_ci_high)}</span></td>
<td>${esc(ciVerdict(b.mae_diff_ci_low, b.mae_diff_ci_high) ?? DASH)}</td></tr>`).join('\n');
  const modelRows = models.map((m) => `<tr><th scope="row">${esc(m.model)}</th>
<td>${esc(cropLabel(m.crop))}</td><td>${esc(ERA_LABELS[m.era] ?? m.era)}</td><td>${esc(m.test_years)}</td>
<td>${formatNumber(m.n_test)}</td><td>${formatNumber(m.mae, 3)}</td><td>${formatNumber(m.rmse, 3)}</td>
<td>${formatNumber(m.mape, 1)}%</td>
<td>${m.ref_model ? `${formatSigned(m.mae_diff)} <span class="ci">${formatCI(m.mae_diff_ci_low, m.mae_diff_ci_high)}</span>` : 'reference / baseline'}</td>
<td>${esc(m.ref_model ? (ciVerdict(m.mae_diff_ci_low, m.mae_diff_ci_high) ?? DASH) : DASH)}</td></tr>`).join('\n');
  return `<section aria-labelledby="sat-title">
  <h2 id="sat-title">Satellite and rainfall models vs B2</h2>
  <p>${formatNumber(h.n_satellite_runs)} satellite/rainfall model runs were compared with B2.
  ${formatNumber(h.n_better_than_b2)} were clearly better; ${formatNumber(h.n_worse_than_b2)}
  were clearly worse. The best run per crop and era (chosen after seeing the results):</p>
  ${tableBlockHTML(
    "Best satellite/rainfall model per crop and era. Δ = its MAE minus B2's, t/ha, with 95% CI.",
    `<tr><th scope="col">Crop</th><th scope="col">Era</th><th scope="col">Model</th>
  <th scope="col">MAE (t/ha)</th><th scope="col">Δ vs B2 [95% CI]</th><th scope="col">Reading</th></tr>`,
    bestRows,
  )}
  <details><summary>All ${formatNumber(models.length)} model runs</summary>
  ${tableBlockHTML(
    "Every model run (reports/experiments.csv). Δ = MAE minus the reference model's MAE.",
    `<tr><th scope="col">Model</th><th scope="col">Crop</th><th scope="col">Era</th>
  <th scope="col">Test years</th><th scope="col">Rows</th><th scope="col">MAE</th><th scope="col">RMSE</th>
  <th scope="col">MAPE</th><th scope="col">Δ vs B2 [95% CI]</th><th scope="col">Reading</th></tr>`,
    modelRows,
  )}</details>
</section>`;
}

export function coverageHTML(f) {
  const items = (f?.interval_coverage ?? []).map((c) => `${cropLabel(c.crop)} (${esc(c.model)}):
the 80% range contained the PSA value in ${formatShare(c.coverage)} of ${formatNumber(c.n_with_interval)}
rows (${esc(c.years)}); ${formatShare(c.below)} fell below it and ${formatShare(c.above)} above it.
Mean width ${formatYield(c.mean_width_t_ha)}.`);
  return `<section aria-labelledby="cov-title"><h2 id="cov-title">How reliable is the yield 80% range?</h2>
${items.length ? `<ul>${items.map((t) => `<li>${t}</li>`).join('')}</ul>` : '<p>No interval data.</p>'}</section>`;
}

/** Coverage of the yield 80% range by area (ranges.json); empty when that file is missing. */
export function areaCoverageHTML(ranges) {
  const rows = Object.entries(ranges?.crops ?? {}).flatMap(([crop, c]) => Object.entries(c.areas ?? {})
    .map(([area, a]) => `<tr><th scope="row">${esc(area)}</th><td>${esc(cropLabel(crop))}</td>
<td>${formatNumber(a.tested)}</td><td>${formatNumber(a.held)}</td>
<td>${formatShare(a.share)}${a.below_target ? ' (below goal)' : ''}</td></tr>`));
  if (!rows.length) return '';
  return `<section aria-labelledby="area-cov-title"><h2 id="area-cov-title">Where the yield range holds less often</h2>
<p>${esc(ranges.method)} With so few quarters per area, some gaps from the
${formatShare(ranges.target)} goal can be chance.</p>
${tableBlockHTML(
    `Back-test quarters where the 80% range held the PSA yield, by area (${esc(ranges.years)}).`,
    `<tr><th scope="col">Area</th><th scope="col">Crop</th><th scope="col">Quarters tested</th>
<th scope="col">Range held</th><th scope="col">Share</th></tr>`,
    rows.join('\n'),
  )}</section>`;
}

/** True for the findings caveat about the production range (shown in its own section). */
const isProductionRangeCaveat = (s) => /production range/i.test(s);

/** Back-test coverage of the production range (findings.production_range_coverage). */
export function productionRangeHTML(f) {
  const pr = f?.production_range_coverage;
  const rows = pr?.rows ?? [];
  const cav = splitCaveats(f?.caveats).other.filter(isProductionRangeCaveat);
  if (!rows.length && !cav.length) return '';
  const body = rows.map((r) => `<tr><th scope="row">${esc(cropLabel(r.crop))}</th>
<td>${esc(r.model)}</td><td>${esc(r.years)}</td><td>${formatNumber(r.n)}</td>
<td>${formatShare(r.coverage)}</td><td>${formatShare(r.below)}</td><td>${formatShare(r.above)}</td></tr>`).join('\n');
  const table = rows.length ? tableBlockHTML(
    `Production range (${esc(pr?.note ?? 'range from yield uncertainty only')}): share of back-test quarters where it held the PSA production.`,
    `<tr><th scope="col">Crop</th><th scope="col">Model</th><th scope="col">Years</th><th scope="col">Rows</th>
<th scope="col">Inside range</th><th scope="col">Below</th><th scope="col">Above</th></tr>`,
    body,
  ) : '';
  return `<section aria-labelledby="prod-title"><h2 id="prod-title">How reliable is the production range?</h2>
${cav.map((s) => `<p>${inlineText(s)}</p>`).join('')}
${table}</section>`;
}

export function perUnitHTML(f) {
  const rows = (f?.per_unit ?? []).map((u) => `<tr><th scope="row">${esc(u.reporting_unit)}</th>
<td>${esc(cropLabel(u.crop))}</td><td>${formatNumber(u.n)}</td><td>${formatNumber(u.mae, 3)}</td>
<td>${formatNumber(u.mae_b0, 3)}</td><td>${formatNumber(u.mae_b2, 3)}</td><td>${formatNumber(u.mape, 1)}%</td></tr>`).join('\n');
  return `<section aria-labelledby="unit-title"><h2 id="unit-title">Error by area and crop</h2>
${tableBlockHTML(
    'Held-out yield error of the selected model per reporting area, with the two baselines (t/ha).',
    `<tr><th scope="col">Area</th><th scope="col">Crop</th><th scope="col">Rows</th>
<th scope="col">B3 MAE</th><th scope="col">B0 MAE</th><th scope="col">B2 MAE</th><th scope="col">B3 MAPE</th></tr>`,
    rows,
  )}</section>`;
}

export function rainShiftHTML(f) {
  const r = f?.rain_shift;
  const cav = splitCaveats(f?.caveats).other.filter((s) => /rain/i.test(s));
  if (!r) return '';
  return `<section aria-labelledby="rain-title"><h2 id="rain-title">Rainfall anomalies are shifted</h2>
<p>Mean rainfall anomaly: ${formatSigned(r.mean_all_mm, 1)} mm over ${yearSpan(r.years_all)};
${formatSigned(r.mean_modis_era_mm, 1)} mm over ${yearSpan(r.years_modis_era)}.</p>
${cav.map((s) => `<p>${inlineText(s)}</p>`).join('')}</section>`;
}

/** Descriptive alt text for the known Phase 2 figures; falls back to the title. */
const FIGURE_ALT = {
  'mae_by_model.png': 'Bar charts, one per crop and era, of held-out MAE for every model. '
    + 'Baselines are grey and satellite/rainfall models green; a dashed line marks B2. '
    + 'No green bar is clearly shorter than the best grey bar.',
  'observed_vs_predicted_corn.png': 'Small multiples, one per corn reporting area: PSA yield '
    + 'as dots, the B3 held-out prediction as a line and its 80% range as a shaded band.',
  'observed_vs_predicted_palay.png': 'Small multiples, one per palay reporting area: PSA yield '
    + 'as dots, the B3 held-out prediction as a line and its 80% range as a shaded band.',
  'residuals_by_year.png': 'Box plots per test year of B3 log-residuals (log of actual over '
    + 'predicted) for corn and palay, centred near zero with a few outlying years.',
};

export function figureAlt(fig) {
  const base = String(fig?.file ?? '').split('/').pop();
  return FIGURE_ALT[base] ?? `Figure: ${fig?.title ?? base}`;
}

function sentenceCase(s) {
  const t = String(s ?? '');
  return t ? t[0].toUpperCase() + t.slice(1) : t;
}

export function figuresHTML(f) {
  const figs = f?.figures ?? [];
  if (!figs.length) return '';
  return `<section aria-labelledby="fig-title"><h2 id="fig-title">Figures</h2>
${figs.map((g) => `<figure class="fig">
  <a href="${esc(g.file)}"><img src="${esc(g.file)}" alt="${esc(figureAlt(g))}" loading="lazy" decoding="async"></a>
  <figcaption>${esc(sentenceCase(g.title))} (open full size)</figcaption>
</figure>`).join('\n')}</section>`;
}

export function countsHTML(f) {
  const c = f?.counts ?? {};
  const src = f?.sources ?? {};
  return `<section aria-labelledby="counts-title"><h2 id="counts-title">What was tested</h2>
<ul>
  <li>Test years ${yearSpan(c.test_years)} (${formatNumber(c.n_test_years)} years, rolling origin: each year predicted from earlier years only).</li>
  <li>${formatNumber(c.prediction_rows)} held-out rows across ${formatNumber(c.reporting_units)} reporting areas; ${formatNumber(c.rows_with_interval)} have an 80% range.</li>
  <li>${formatNumber(c.b0_fallback_rows)} rows used a fallback for B0; ${formatNumber(c.no_area_forecast_rows)} have no area forecast; ${formatNumber(c.outlier_rows)} PSA values are flagged as outliers.</li>
</ul>
<p class="note">Built from ${Object.values(src).map((s) => `<code>${esc(s)}</code>`).join(', ')}.</p>
</section>`;
}

export function renderFindings(f, ranges = null) {
  const cav = splitCaveats(f?.caveats);
  const other = cav.other.filter((s) => !/rain/i.test(s) && !isProductionRangeCaveat(s));
  return [
    headlineHTML(f),
    selectionSectionHTML(f),
    satelliteSectionHTML(f),
    `<section aria-labelledby="why-title"><h2 id="why-title">Likely reasons satellites did not help</h2>${listHTML(f?.likely_reasons)}</section>`,
    coverageHTML(f),
    areaCoverageHTML(ranges),
    productionRangeHTML(f),
    perUnitHTML(f),
    rainShiftHTML(f),
    `<section aria-labelledby="lim-title"><h2 id="lim-title">Limitations</h2>${listHTML([...(f?.limitations ?? []), ...other])}</section>`,
    `<section aria-labelledby="next-title"><h2 id="next-title">Next steps</h2>${listHTML(f?.next_steps)}</section>`,
    figuresHTML(f),
    countsHTML(f),
  ].join('\n');
}

// ---------------------------------------------------------------- live accuracy

/** Bootstrap threshold parsed from a summary row's "insufficient: n scored quarters < N". */
export function bootstrapMinQuarters(la) {
  for (const s of la?.summary ?? []) {
    for (const k of ['b3_vs_b2_bootstrap', 'b3_vs_b0_bootstrap']) {
      const m = /<\s*(\d+)/.exec(String(s[k] ?? ''));
      if (m) return Number(m[1]);
    }
  }
  return null;
}

/** Earliest target quarter of a live forecast still awaiting PSA, or null. */
export function firstAwaitingQuarter(la) {
  const qs = (la?.rows ?? [])
    .filter((r) => r.kind === 'live' && r.status === 'awaiting PSA release')
    .map((r) => r.target_quarter);
  if (!qs.length) return null;
  return qs.reduce((a, b) => (quarterIndex(b) < quarterIndex(a) ? b : a));
}

export function isScored(la) {
  return isNum(la?.n_scored_quarters) && la.n_scored_quarters > 0;
}

export function accuracyStatusHTML(la) {
  const nMin = bootstrapMinQuarters(la);
  const awaiting = firstAwaitingQuarter(la);
  const boot = nMin
    ? `Confidence intervals for those differences are computed by bootstrap (resampling quarters) once at least ${formatNumber(nMin)} quarters are scored.`
    : 'Confidence intervals for those differences are shown when the export provides them.';
  const how = `<ul>
  <li>Primary metric, fixed before any result: ${esc(la?.primary_metric)}.</li>
  <li>Each forecast is scored twice: against the first figure PSA publishes and against the latest, possibly revised, figure.</li>
  <li>B3 is compared with its two parts, B0 ("same quarter last year") and B2 ("average + trend").</li>
  <li>${boot}</li>
  <li>Only forecasts logged before PSA first published the quarter count; backfills are listed but never counted.</li>
</ul>`;
  if (!isScored(la)) {
    const first = awaiting
      ? `The first live test is the PSA release for <strong>${esc(quarterLabel(awaiting))}</strong>.`
      : 'No live forecast has been logged yet.';
    return `<section class="callout status-awaiting" aria-labelledby="status-title">
  <h2 id="status-title">Status: ${esc(la?.status ?? 'awaiting PSA release')}</h2>
  <p>No forecast has been scored yet. ${first} The forecasts below were logged before that
  release; when PSA publishes it, <code>cropyield score</code> fills in the actual values
  and errors.</p>
  ${modelKeyHTML()}
  <h3>How it will be scored</h3>${how}
  <p class="note">${esc(la?.source)}</p>
</section>`;
  }
  return `<section class="callout" aria-labelledby="status-title">
  <h2 id="status-title">Status: ${formatNumber(la.n_scored_quarters)} quarter${la.n_scored_quarters === 1 ? '' : 's'} scored</h2>
  <p>Last scored ${esc(la.scored_at_utc ?? DASH)}.${awaiting ? ` Still awaiting PSA: ${esc(quarterLabel(awaiting))} and later.` : ''}</p>
  <h3>How it is scored</h3>${how}
  <p class="note">${esc(la?.source)}</p>
</section>`;
}

const BASIS_LABELS = { first: 'first PSA figure', latest: 'latest PSA figure' };

const SUMMARY_COLS = ['Crop / basis', 'Quarters / rows', 'B3 MAE', 'B0 MAE', 'B2 MAE', 'Δ vs B2',
  'Δ vs B0', 'Inside yield 80% range', 'B3 production MAE (t)'];
const ROW_COLS = ['Area', 'B3 forecast', 'B0 / B2 (t/ha)', 'Predicted production*',
  'PSA actual (first)', 'Error'];

/** Header row for a stacked table (column labels are plain text, escaped). */
function stackHead(cols) {
  return `<tr role="row">${cols.map((c) => `<th scope="col" role="columnheader">${esc(c)}</th>`).join('')}</tr>`;
}

/** Cell of a stacked table; `data-label` is shown before the value on phones. */
function stackCell(label, html, cls = '') {
  // One wrapper so the phone card grid has exactly two items: label and value.
  return `<td role="cell" data-label="${esc(label)}"${cls ? ` class="${cls}"` : ''}><span class="cell-val">${html}</span></td>`;
}

function diffCell(s, ref) {
  const pre = `b3_vs_${ref}`;
  const d = s[`${pre}_mae_diff`];
  if (!isNum(d)) return DASH;
  const ci = s[`${pre}_bootstrap`] === 'ok'
    ? `<span class="ci">${formatCI(s[`${pre}_ci_low`], s[`${pre}_ci_high`])}</span>`
    : `<span class="ci">no CI yet (${esc(s[`${pre}_bootstrap`] ?? '')})</span>`;
  return `${formatSigned(d)}<br>${ci}`;
}

export function accuracySummaryHTML(la) {
  const rows = (la?.summary ?? []).filter((s) => s.status === 'scored' && s.n > 0);
  if (!rows.length) return '';
  const [, ...cols] = SUMMARY_COLS;
  const body = rows.map((s) => `<tr role="row"><th scope="row" role="rowheader">${esc(cropLabel(s.crop))}<br><span class="role">vs ${esc(BASIS_LABELS[s.basis] ?? s.basis)}</span></th>
${stackCell(cols[0], `${formatNumber(s.n_quarters)} / ${formatNumber(s.n)}`)}
${stackCell(cols[1], formatNumber(s.b3_mae, 3))}${stackCell(cols[2], formatNumber(s.b0_mae, 3))}${stackCell(cols[3], formatNumber(s.b2_mae, 3))}
${stackCell(cols[4], diffCell(s, 'b2'))}${stackCell(cols[5], diffCell(s, 'b0'))}${stackCell(cols[6], formatShare(s.coverage80))}
${stackCell(cols[7], `${formatNumber(s.b3_prod_mae)} (${formatNumber(s.n_production)} rows)`)}</tr>`).join('\n');
  return `<section aria-labelledby="summary-title"><h2 id="summary-title">Primary metric so far</h2>
${tableBlockHTML(
    "Live yield MAE (t/ha). Δ = B3's MAE minus the baseline's; negative means B3 was more accurate.",
    stackHead(SUMMARY_COLS),
    body,
    { stack: true },
  )}
<p class="note">Production assumes the same harvested area as the same quarter last year.</p></section>`;
}

function actualCell(r) {
  if (!isNum(r.actual_first_yield_t_ha)) return stackCell(ROW_COLS[4], esc(r.status), 'awaiting');
  const rev = r.revised && isNum(r.actual_latest_yield_t_ha)
    ? `<br><span class="role">revised: ${formatYield(r.actual_latest_yield_t_ha)}</span>` : '';
  return stackCell(ROW_COLS[4], `${formatYield(r.actual_first_yield_t_ha)}${rev}`);
}

function errCell(r) {
  if (!isNum(r.b3_err_first)) return stackCell(ROW_COLS[5], DASH);
  const inside = r.b3_in80_first === true ? 'inside 80% range'
    : r.b3_in80_first === false ? 'outside 80% range' : '';
  return stackCell(ROW_COLS[5], `B3 ${formatSigned(r.b3_err_first)}<br><span class="role">B0 ${formatSigned(r.b0_err_first)}, B2 ${formatSigned(r.b2_err_first)}</span>${inside ? `<br><span class="role">${inside}</span>` : ''}`);
}

/**
 * History used by a logged forecast group: the row's `history_through` if exported,
 * else meta.forecast_history_through when the group is meta's latest forecast quarter,
 * else null (the sentence then names only the latest PSA quarter loaded).
 */
function groupHistoryThrough(g, meta) {
  const own = [...new Set(g.map((r) => r.history_through).filter(Boolean))];
  if (own.length === 1) return own[0];
  if (!own.length && g[0].target_quarter === meta?.latest_forecast_quarter) {
    return meta?.forecast_history_through ?? null;
  }
  return null;
}

export function accuracyRowsHTML(la, definitions = {}, meta = {}) {
  const rows = [...(la?.rows ?? [])].sort((a, b) => (quarterIndex(b.target_quarter) - quarterIndex(a.target_quarter))
    || CROPS.indexOf(a.crop) - CROPS.indexOf(b.crop)
    || String(a.reporting_unit).localeCompare(String(b.reporting_unit)));
  if (!rows.length) return '<section><h2>Logged forecasts</h2><p>No forecasts logged yet.</p></section>';
  const groups = new Map();
  for (const r of rows) {
    const k = `${r.target_quarter}|${r.crop}`;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(r);
  }
  const areaNote = definitions.area_note ?? 'assumes the same harvested area as the same quarter last year';
  const tables = [...groups.values()].map((g) => {
    const { target_quarter: q, crop } = g[0];
    const made = [...new Set(g.map((r) => r.made_at_utc))]
      .map((t) => `<time datetime="${esc(t)}">${esc(formatDate(t))}</time>`).join(', ');
    const history = historyVintageSentence({
      historyThrough: groupHistoryThrough(g, meta),
      dataVintage: g.map((r) => r.data_vintage),
      labels: meta?.labels,
    });
    const body = g.map((r) => `<tr role="row"><th scope="row" role="rowheader">${esc(r.reporting_unit)}${r.counted ? '' : (r.status === 'awaiting PSA release' ? '' : ' <span class="tag tag-muted">not counted</span>')}</th>
${stackCell(ROW_COLS[1], `${formatYield(r.b3_yield)}<br><span class="role">80% range ${formatRange(r.b3_lo80, r.b3_hi80)}</span>`)}
${stackCell(ROW_COLS[2], `${formatYield(r.b0_yield, { unit: false })} / ${formatYield(r.b2_yield, { unit: false })}`)}
${stackCell(ROW_COLS[3], isNum(r.pred_production_mt) ? `${formatNumber(r.pred_production_mt)} t` : 'no area forecast')}
${actualCell(r)}${errCell(r)}</tr>`).join('\n');
    return `<h3>${esc(quarterLabel(q))}, ${esc(cropLabel(crop))}</h3>
<p class="note">Forecast logged ${made}. ${esc(history)}</p>
${tableBlockHTML(
    `${esc(quarterLabel(q))} ${esc(cropLabel(crop))}: logged forecast vs PSA actual. Errors are forecast minus first PSA figure, t/ha.`,
    stackHead(ROW_COLS),
    body,
    { stack: true },
  )}`;
  }).join('\n');
  return `<section aria-labelledby="rows-title"><h2 id="rows-title">Logged forecasts</h2>
${tables}
<p class="note">* Predicted production ${esc(areaNote)}. Newly regrouped areas have no area forecast.</p>
${definitions.history_through ? `<p class="note">${inlineText(definitions.history_through)}</p>` : ''}</section>`;
}

export function renderAccuracy(la, meta = {}) {
  return [
    accuracyStatusHTML(la),
    accuracySummaryHTML(la),
    accuracyRowsHTML(la, meta?.definitions ?? {}, meta ?? {}),
  ].join('\n');
}

// ---------------------------------------------------------------- about

export function methodHTML(meta) {
  const d = meta?.definitions ?? {};
  const models = cropsIn(meta?.model).map((c) => `${cropLabel(c)}: ${esc(meta.model[c])}`).join('; ');
  return `<section aria-labelledby="method-title"><h2 id="method-title">How the forecast works</h2>
<p>Selected model per crop: ${models}. B3 is a blend of two baselines computed from PSA
history only: B0, "same quarter last year", and B2, "average + trend" for the same area and
quarter. The 80% range comes from the model's past errors on held-out years.</p>
<p>Rainfall (ERA5 via Open-Meteo) and satellite greenness (MODIS NDVI/EVI) are shown as
conditions vs normal: ${esc(d.conditions_note)}. In testing they did not improve the
forecast; see <a href="findings.html">Findings</a>.</p>
<p>Predicted production ${esc(d.area_note)}. Newly regrouped areas have no area forecast.</p>
<p>Each forecast is logged before PSA publishes the quarter and later scored on the
<a href="accuracy.html">Live accuracy</a> page.</p></section>`;
}

export function definitionsHTML(meta) {
  const d = meta?.definitions ?? {};
  const terms = Object.entries(d).filter(([, v]) => typeof v === 'string' && v);
  const flags = Object.entries(d.flags ?? {});
  return `<section aria-labelledby="defs-title"><h2 id="defs-title">Definitions</h2>
<dl class="defs">${terms.map(([k, v]) => `<dt><code>${esc(k)}</code></dt><dd>${esc(v)}</dd>`).join('')}</dl>
<h3>Flags</h3>
<dl class="defs">${flags.map(([k, v]) => `<dt><code>${esc(k)}</code></dt><dd>${esc(v)}</dd>`).join('')}</dl></section>`;
}

function safeUrl(u) {
  return /^https?:\/\//i.test(String(u ?? '')) ? String(u) : null;
}

/** Licence text, linked to `licence_url` when it is an http(s) URL. */
function licenceHTML(s) {
  const url = safeUrl(s?.licence_url);
  return url ? `<a href="${esc(url)}" rel="noopener">${esc(s.licence)}</a>` : esc(s?.licence);
}

/**
 * Compact attribution for the map's attribution control, all from one meta.json
 * source: "<attribution> (<licence>, source)". The attribution links to `url`, the
 * licence to `licence_url`, and "source" to `source_url` with the citation as its title.
 * Returns '' when the source is missing.
 */
export function mapAttributionHTML(s) {
  if (!s) return '';
  const url = safeUrl(s.url);
  const text = esc(s.attribution ?? s.name);
  const main = url ? `<a href="${esc(url)}" rel="noopener">${text}</a>` : text;
  const src = safeUrl(s.source_url);
  const cite = src
    ? `, <a href="${esc(src)}" rel="noopener"${s.citation ? ` title="${esc(s.citation)}"` : ''}>source</a>`
    : '';
  return s.licence ? `${main} (${licenceHTML(s)}${cite})` : main;
}

export function sourcesHTML(meta) {
  const items = (meta?.sources ?? []).map((s) => {
    const url = safeUrl(s.url);
    const name = url ? `<a href="${esc(url)}" rel="noopener">${esc(s.name)}</a>` : esc(s.name);
    const src = safeUrl(s.source_url);
    const terms = safeUrl(s.terms_url);
    const showNote = s.note && s.note !== s.disclaimer;
    return `<li class="source"><h3>${name}</h3>
<dl class="defs"><dt>Used for</dt><dd>${esc(s.use)}</dd>
<dt>Licence</dt><dd>${licenceHTML(s)}</dd>
<dt>Attribution</dt><dd>${esc(s.attribution)}</dd>
${s.disclaimer ? `<dt>Disclaimer</dt><dd>${esc(s.disclaimer)}</dd>` : ''}
${terms ? `<dt>Terms of use</dt><dd><a href="${esc(terms)}" rel="noopener">${esc(terms)}</a></dd>` : ''}
${src ? `<dt>Source</dt><dd><a href="${esc(src)}" rel="noopener">${esc(src)}</a></dd>` : ''}
${s.citation ? `<dt>Citation</dt><dd>${esc(s.citation)}</dd>` : ''}
${showNote ? `<dt>Note</dt><dd>${esc(s.note)}</dd>` : ''}</dl></li>`;
  }).join('\n');
  return `<section aria-labelledby="sources-title"><h2 id="sources-title">Data sources and licences</h2>
<ul class="sources">${items}</ul></section>`;
}

export function provenanceHTML(meta) {
  const rv = Array.isArray(meta?.recipe_version) ? meta.recipe_version.join(', ') : meta?.recipe_version;
  const lab = { ...DEFAULT_LABELS, ...(meta?.labels ?? {}) };
  return `<section aria-labelledby="prov-title"><h2 id="prov-title">This build</h2>
<dl class="defs">
<dt>Data generated</dt><dd>${esc(meta?.generated_at ?? DASH)}</dd>
<dt>${esc(sentenceCase(lab.data_vintage))}</dt><dd>${esc(quarterLabel(meta?.data_vintage))}</dd>
<dt>${esc(sentenceCase(lab.forecast_history_through))}</dt><dd>${esc(quarterLabel(meta?.forecast_history_through))} (same rule as the back-test)</dd>
<dt>Latest forecast quarter</dt><dd>${esc(quarterLabel(meta?.latest_forecast_quarter))}</dd>
<dt>Forecast recipe</dt><dd>${esc(rv ?? DASH)}</dd>
<dt>Code commit</dt><dd><code>${esc(meta?.git_commit ?? DASH)}</code></dd>
</dl></section>`;
}

export function renderAbout(meta) {
  return [methodHTML(meta), sourcesHTML(meta), definitionsHTML(meta), provenanceHTML(meta)].join('\n');
}
