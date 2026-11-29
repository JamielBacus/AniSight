// WCAG contrast checks for the colour pairs used in css/style.css and on the map.
// Run with: node --test 'app/tests/*.test.mjs'
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  colorForPct, textColorOn, contrastRatio, NO_DATA_COLOR, PCT_CLAMP,
} from '../js/lib/format.js';

const css = readFileSync(new URL('../css/style.css', import.meta.url), 'utf8');

/** Custom properties from the :root block, e.g. { ink: '#1a1a1a', ... }. */
const vars = Object.fromEntries(
  [...css.match(/:root\s*{([^}]*)}/)[1].matchAll(/--([\w-]+):\s*(#[0-9a-fA-F]{6})/g)]
    .map((m) => [m[1], m[2].toLowerCase()]),
);

/** First hex colour of `prop` inside the rule whose selector is exactly `selector`. */
function ruleColor(selector, prop) {
  const esc = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const m = new RegExp(`(?:^|})\\s*${esc}\\s*{([^}]*)}`, 'm').exec(css);
  assert.ok(m, `rule ${selector} not found in style.css`);
  const v = new RegExp(`(?:^|[;\\s])${prop}:[^;]*?#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\\b`).exec(m[1]);
  assert.ok(v, `${prop} colour not found in ${selector}`);
  const h = v[1].toLowerCase();
  return `#${h.length === 3 ? [...h].map((c) => c + c).join('') : h}`;
}

const WHITE = '#ffffff';
const TEXT = 4.5; // normal text
const UI = 3; // large text, UI components, graphics, focus indicator

test('style.css custom properties are all present', () => {
  for (const k of ['ink', 'muted', 'bg', 'panel', 'line', 'control-line', 'accent', 'focus', 'map-bg']) {
    assert.match(vars[k] ?? '', /^#[0-9a-f]{6}$/, k);
  }
});

test('text colours meet 4.5:1 on every background they appear on', () => {
  const backgrounds = {
    page: vars.bg,
    panel: vars.panel,
    callout: ruleColor('.callout', 'background'),
    selectedRow: ruleColor('.data-table tr.is-selected', 'background'),
    loadError: ruleColor('.load-error', 'background'),
    mapBg: vars['map-bg'],
  };
  const texts = { ink: vars.ink, muted: vars.muted, accent: vars.accent };
  for (const [tn, t] of Object.entries(texts)) {
    for (const [bn, b] of Object.entries(backgrounds)) {
      const r = contrastRatio(t, b);
      assert.ok(r >= TEXT, `${tn} on ${bn}: ${r.toFixed(2)}`);
    }
  }
  // Skip link: white on ink.
  assert.ok(contrastRatio(WHITE, vars.ink) >= TEXT);
});

test('focus outline, control borders and legend outlines meet 3:1', () => {
  for (const b of [vars.bg, vars.panel, vars['map-bg'], ruleColor('.callout', 'background')]) {
    assert.ok(contrastRatio(vars.focus, b) >= UI, `focus on ${b}: ${contrastRatio(vars.focus, b).toFixed(2)}`);
    assert.ok(contrastRatio(vars['control-line'], b) >= UI, `control border on ${b}`);
  }
  assert.ok(contrastRatio(ruleColor('.legend-bar', 'border'), vars.bg) >= UI);
  assert.ok(contrastRatio(ruleColor('.legend .swatch', 'border'), NO_DATA_COLOR) >= UI);
});

test('map value labels keep 4.5:1 on every colour of the scale, including interpolated ones', () => {
  for (let pct = -PCT_CLAMP - 5; pct <= PCT_CLAMP + 5; pct += 0.25) {
    const bg = colorForPct(pct);
    const r = contrastRatio(bg, textColorOn(bg));
    assert.ok(r >= TEXT, `${pct}% -> ${bg}: ${r.toFixed(2)}`);
  }
  assert.ok(contrastRatio(NO_DATA_COLOR, textColorOn(NO_DATA_COLOR)) >= TEXT);
});

test('polygon outline (#333) stands out 3:1 from the plain map background', () => {
  assert.ok(contrastRatio('#333333', vars['map-bg']) >= UI);
});
