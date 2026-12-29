// Home page bootstrap: load app/data/*.json, wire crop/quarter controls and the URL
// hash (#crop/quarter/unit), draw the map and the unit list.
// Task 5 hook: selecting a unit dispatches `anisight:select-unit` on document with
// detail {crop, quarter, unit, row, kind}; the province panel will listen for it.
import { createMap } from './map.js';
import { createPanel } from './panel.js';
import { rangeBar } from './rangebar.js';
import {
  CROPS, CROP_LABELS, availableQuarters, rowsForQuarter, parseHash, buildHash, resolveState,
  quarterLabel, formatYield, formatRange, isNum, vsLast5Short,
  historyVintageSentence, rangeScale,
} from './lib/format.js';
import { noNormalRegroupNote, psaUpdatedSentence, rangeReliability } from './lib/detail.js';

const DEFAULT_CROP = 'palay';

function modelSentence(models) {
  const names = [...new Set(Object.values(models ?? {}))];
  const which = names.length === 1
    ? `Model: ${names[0]} for both crops`
    : `Models: ${CROPS.map((c) => `${CROP_LABELS[c]} ${models[c]}`).join(', ')}`;
  const b3 = names.includes('B3')
    ? ', a blend of "same quarter last year" and "average + trend" from PSA history'
    : '';
  return `${which}${b3}.`;
}

async function getJSON(path) {
  const res = await fetch(path, { cache: 'no-cache' });
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
}

async function loadData() {
  const [meta, forecast, predictions, units, findings, ranges] = await Promise.all([
    getJSON('data/meta.json'),
    getJSON('data/forecast.json'),
    getJSON('data/predictions.json'),
    getJSON('data/units.geojson'),
    // Optional: only the production-range back-test coverage is used here; the panel
    // falls back to meta.definitions.production_range if this fails.
    getJSON('data/findings.json').catch(() => null),
    // Optional: how often the 80% ranges held (cropyield range-check).
    getJSON('data/ranges.json').catch(() => null),
  ]);
  return { meta, forecast, predictions, units, findings, ranges };
}

function main(data) {
  const { meta, forecast, predictions, units, findings, ranges } = data;
  const els = {
    crop: document.getElementById('crop'),
    quarter: document.getElementById('quarter'),
    prev: document.getElementById('quarter-prev'),
    next: document.getElementById('quarter-next'),
    kind: document.getElementById('map-kind'),
    list: document.getElementById('unit-list'),
    vintage: document.getElementById('vintage'),
    selected: document.getElementById('selected-unit'),
    rangeNote: document.getElementById('range-note'),
    rangeKey: document.getElementById('range-key'),
    rangeAxis: document.getElementById('range-axis'),
  };

  const quartersFor = (crop) => availableQuarters(predictions, forecast, crop);
  const rowsFor = (crop, quarter) => {
    const res = rowsForQuarter({ predictions, forecast, features: units.features, crop, quarter });
    for (const r of res.rows) {
      r.naNote = noNormalRegroupNote({ unit: r.unit, quarter, pct: r.pct, features: units.features });
    }
    return res;
  };
  const unitsFor = (crop, quarter) => rowsFor(crop, quarter).rows.map((r) => r.unit);

  els.vintage.textContent =
    `Forecast for ${quarterLabel(forecast.target_quarter)}. `
    + `${historyVintageSentence({
      historyThrough: forecast.history_through ?? meta.forecast_history_through,
      dataVintage: forecast.data_vintage ?? meta.data_vintage,
      labels: meta.labels,
    })} ${modelSentence(meta.model)}`;

  for (const c of CROPS) {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'radio';
    input.name = 'crop';
    input.value = c;
    const text = document.createElement('span');
    text.textContent = CROP_LABELS[c];
    label.append(input, text);
    els.crop.append(label);
  }

  let state = { crop: null, quarter: null, unit: null };
  let current = { rows: [] };

  const mapApi = createMap(document.getElementById('map'), {
    meta,
    legendEl: document.getElementById('legend'),
    onSelect: (unit) => go({ ...state, unit: unit === state.unit ? null : unit }, { user: true }),
  });

  createPanel(document.getElementById('panel'), {
    meta, forecast, predictions, units, findings, ranges,
    onClose: () => go({ ...state, unit: null }, { user: true }),
  });

  function fillQuarters(crop) {
    const qs = quartersFor(crop);
    els.quarter.replaceChildren(...qs.map((q) => new Option(
      q === forecast.target_quarter ? `${quarterLabel(q)} (forecast)` : quarterLabel(q), q,
    )));
  }

  function renderRangeNote() {
    const rel = rangeReliability(ranges, state.crop, null);
    els.rangeNote.hidden = !rel;
    if (!rel) return;
    els.rangeNote.textContent = [rel.crop, rel.limits[0],
      psaUpdatedSentence(ranges, forecast.data_vintage ?? meta.data_vintage)].filter(Boolean).join(' ');
  }

  /** Key and axis for the range bars; both are visual only (the numbers are in the list). */
  function renderRangeKey(kind, scale) {
    const items = [['dot', 'Estimate'], ['band', '80% range'], ['avg', "Last 5 years' average"]];
    if (kind === 'backtest') items.push(['actual', 'PSA figure']);
    els.rangeKey.replaceChildren(...items.map(([mark, text]) => {
      const item = document.createElement('span');
      item.className = `rk rb-${kind}`;
      const m = document.createElement('span');
      m.className = `rk-mark rb-${mark}`;
      item.append(m, text);
      return item;
    }));
    els.rangeAxis.replaceChildren(...(scale ? [scale.min, (scale.min + scale.max) / 2, scale.max] : []).map((v) => {
      const t = document.createElement('span');
      t.textContent = formatYield(v);
      return t;
    }));
  }

  function renderList(rows) {
    const scale = rangeScale(rows);
    renderRangeKey(rows[0]?.kind ?? 'forecast', scale);
    els.list.replaceChildren(...rows.map((r) => {
      const li = document.createElement('li');
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'unit-btn';
      b.setAttribute('aria-pressed', String(r.unit === state.unit));
      b.setAttribute('aria-controls', 'panel');
      b.dataset.unit = r.unit;
      const span = (cls, text) => {
        const el = document.createElement('span');
        el.className = cls;
        el.textContent = text;
        return el;
      };
      const facts = [];
      if (isNum(r.lo) && isNum(r.hi)) facts.push(`80% range ${formatRange(r.lo, r.hi, { unit: false })}`);
      facts.push(isNum(r.pct) ? vsLast5Short(r.pct) : 'no 5-year average for this area');
      if (r.kind === 'backtest') {
        facts.push(`PSA figure ${formatYield(r.actual)}${r.flags.includes('preliminary') ? ' (preliminary)' : ''}`);
      }
      b.append(
        span('unit-name', r.unit),
        span('unit-yield', formatYield(r.value)),
        scale ? rangeBar({ ...r, normal: r.normal5y }, scale, r.kind) : '',
        span('unit-val', facts.join(' · ')),
      );
      b.addEventListener('click', () => go({ ...state, unit: r.unit === state.unit ? null : r.unit }, { user: true }));
      li.append(b);
      return li;
    }));
  }

  // userAction: true when a click/key in this page caused the change (the panel then
  // manages focus); false for initial load and back/forward navigation.
  function emitSelection(userAction) {
    const r = current.rows.find((x) => x.unit === state.unit) ?? null;
    els.selected.textContent = r
      ? `Selected: ${r.unit}. Details are below.`
      : 'Select an area to see its history, conditions and limits.';
    document.dispatchEvent(new CustomEvent('anisight:select-unit', {
      detail: {
        crop: state.crop, quarter: state.quarter, unit: state.unit,
        row: r?.row ?? null, kind: r?.kind ?? null, userAction,
      },
    }));
  }

  function apply(next, { user = false } = {}) {
    const cropChanged = next.crop !== state.crop;
    const viewChanged = cropChanged || next.quarter !== state.quarter;
    state = next;
    if (cropChanged) fillQuarters(state.crop);
    els.crop.querySelector(`input[value="${state.crop}"]`).checked = true;
    els.quarter.value = state.quarter;
    const qs = quartersFor(state.crop);
    const i = qs.indexOf(state.quarter);
    els.prev.disabled = i >= qs.length - 1; // older
    els.next.disabled = i <= 0; // newer

    if (viewChanged) {
      current = rowsFor(state.crop, state.quarter);
      if (current.missingGeometry.length) {
        console.warn('No boundary for', current.missingGeometry, 'in', state.quarter);
      }
      const isForecast = state.quarter === forecast.target_quarter;
      els.kind.textContent = isForecast
        ? `Forecast for ${quarterLabel(state.quarter)}. PSA has not published this quarter yet.`
        : `Test on a past quarter: what AniSight would have said for ${quarterLabel(state.quarter)} without that year's data, next to PSA's figure.`;
      const title = document.getElementById('legend-title');
      if (title) title.textContent = `${isForecast ? 'Forecast' : 'Estimate'} vs the last 5 years' average`;
      mapApi.render(current.rows, { quarter: state.quarter, selectedUnit: state.unit });
    } else {
      mapApi.setSelected(state.unit);
    }
    // Keep keyboard focus on the same list button across re-renders.
    const focusedUnit = document.activeElement?.closest?.('.unit-btn')?.dataset.unit ?? null;
    renderList(current.rows);
    renderRangeNote();
    if (focusedUnit !== null) {
      els.list.querySelector(`.unit-btn[data-unit="${CSS.escape(focusedUnit)}"]`)?.focus();
    }
    emitSelection(user);
  }

  function go(requested, { replace = false, user = false } = {}) {
    const next = resolveState(requested, { defaultCrop: DEFAULT_CROP, quartersFor, unitsFor });
    const hash = buildHash(next);
    if (location.hash !== hash) {
      history[replace ? 'replaceState' : 'pushState'](null, '', hash);
    }
    apply(next, { user });
  }

  els.crop.addEventListener('change', () => go({ ...state, crop: els.crop.querySelector('input:checked').value }));
  els.quarter.addEventListener('change', () => go({ ...state, quarter: els.quarter.value }));
  els.prev.addEventListener('click', () => {
    const qs = quartersFor(state.crop);
    go({ ...state, quarter: qs[qs.indexOf(state.quarter) + 1] });
  });
  els.next.addEventListener('click', () => {
    const qs = quartersFor(state.crop);
    go({ ...state, quarter: qs[qs.indexOf(state.quarter) - 1] });
  });
  window.addEventListener('popstate', () => go(parseHash(location.hash), { replace: true }));
  window.addEventListener('hashchange', () => go(parseHash(location.hash), { replace: true }));

  go(parseHash(location.hash), { replace: true });
}

loadData().then(main).catch((err) => {
  console.error(err);
  const box = document.getElementById('load-error');
  box.hidden = false;
  box.textContent = location.protocol === 'file:'
    ? 'AniSight must be served over http (for example `python -m http.server -d app 8000`); browsers block data loading from file:// pages.'
    : `Could not load the data files (${err.message}).`;
});
