// Range bar: the 80% range as a band, the estimate as a dot, the last 5 years' average
// as a thin line and the PSA figure (past quarters) as a diamond, on a shared scale.
// Decorative (aria-hidden): the same numbers are always written next to it.
import { isNum, positionOnScale } from './lib/format.js';

/** `scale` is {min, max} from rangeScale(); `kind` is "forecast" or "backtest". */
export function rangeBar({ lo, hi, value, normal = null, actual = null }, scale, kind) {
  const bar = document.createElement('span');
  bar.className = `rb rb-${kind}`;
  bar.setAttribute('aria-hidden', 'true');
  const add = (cls, v, to = null) => {
    if (!isNum(v)) return;
    const el = document.createElement('span');
    el.className = cls;
    const left = positionOnScale(v, scale);
    el.style.left = `${left}%`;
    if (isNum(to)) el.style.width = `${positionOnScale(to, scale) - left}%`;
    bar.append(el);
  };
  if (isNum(lo) && isNum(hi)) add('rb-band', lo, hi);
  add('rb-avg', normal);
  add('rb-dot', value);
  add('rb-actual', actual);
  return bar;
}
