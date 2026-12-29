// "How I built AniSight" page (case-study.html). Pure: takes parsed app/data/*.json and
// returns HTML. Every figure is read from the JSON, so it follows the next data update.
import { CROPS, CROP_LABELS, isNum, formatNumber, quarterLabel } from './format.js';
import { esc, keyFiguresHTML, firstAwaitingQuarter, isScored } from './pages.js';

const REPO = 'https://github.com/JamielBacus/AniSight';
const AUTHOR = 'Jamiel Myles Bacus';
const LINKEDIN = 'https://www.linkedin.com/in/jamiel-myles-bacus-49380b37a/';

/** Plain name for a candidate in findings.selection. */
function candidateLabel(r) {
  const names = { B0: 'Same quarter last year', B2: "Area's average + trend", B3: 'AniSight: blend of the two' };
  return names[r.candidate] ?? 'Best satellite or rainfall model';
}

/** Average error per method as bars, best first; one figure per crop. */
export function errorBarsHTML(f) {
  return CROPS.filter((c) => f?.selection?.[c]?.rows?.length).map((c) => {
    const rows = [...f.selection[c].rows].filter((r) => isNum(r.mae)).sort((a, b) => a.mae - b.mae);
    const max = Math.max(...rows.map((r) => r.mae));
    return `<div class="error-bars"><h3>${esc(CROP_LABELS[c])}</h3>
<ul>${rows.map((r) => `<li${r.selected ? ' class="is-ours"' : ''}><span>${esc(candidateLabel(r))}</span>
<span class="eb-track" aria-hidden="true"><span style="width:${((r.mae / max) * 100).toFixed(1)}%"></span></span>
<strong>${formatNumber(r.mae, 3)} t/ha</strong></li>`).join('')}</ul></div>`;
  }).join('\n');
}

function liveTestHTML(la) {
  const q = firstAwaitingQuarter(la);
  const n = (la?.rows ?? []).filter((r) => r.kind === 'live' && r.target_quarter === q).length;
  const waiting = q
    ? `I logged ${formatNumber(n)} forecasts for ${esc(quarterLabel(q))} before PSA's release. They will be scored in public, good or bad.`
    : 'Each forecast is logged before PSA publishes, then scored in public.';
  return `${waiting}${isScored(la) ? ` ${formatNumber(la.n_scored_quarters)} earlier quarters are already scored.` : ''}
See <a href="accuracy.html">Live accuracy</a>.`;
}

export function renderCaseStudy(f, la) {
  const h = f?.headline ?? {};
  const c = f?.counts ?? {};
  const years = c.test_years ?? [];
  const prod = Object.fromEntries((f?.production_range_coverage?.rows ?? []).map((r) => [r.crop, r.coverage]));
  const pct = (v) => `${formatNumber(v * 100)}%`;
  return `<p class="byline">By ${AUTHOR} · <a href="${LINKEDIN}" rel="noopener">LinkedIn</a> ·
<a href="https://github.com/JamielBacus" rel="noopener">GitHub</a></p>
<p class="lead">I set out to forecast crop yields from satellite images. In my tests the
satellites didn't help, so I left them out and said so.</p>
${keyFiguresHTML(f)}
<section aria-labelledby="problem"><h2 id="problem">The problem</h2>
<p>The Philippine Statistics Authority (PSA) publishes each province's rice and corn yield only after
the quarter is over. I wanted an earlier estimate for the Davao Region, with an honest measure of how
wrong it could be.</p></section>

<section aria-labelledby="tried"><h2 id="tried">What I tried</h2>
<p>I ran ${formatNumber(h.n_satellite_runs)} models on satellite greenness and rainfall.
<strong>${h.n_better_than_b2 === 0 ? 'None' : formatNumber(h.n_better_than_b2)} clearly beat a simple average with a trend, and
${formatNumber(h.n_worse_than_b2)} were clearly worse.</strong> One likely reason is that the farmland map I used
mixes rice and corn with coconut and banana, so the greenness signal mostly isn't about rice or corn.</p>
<p>Average error on ${formatNumber(c.prediction_rows)} test forecasts, ${esc(years[0])} to ${esc(years[1])}. Shorter is better:</p>
<div class="error-pair">${errorBarsHTML(f)}</div></section>

<section aria-labelledby="shipped"><h2 id="shipped">What I shipped instead</h2>
<p>A blend of two simple estimates: the same quarter last year, and the area's average with a trend. It is
easy to explain, and it uses only PSA's own history.</p>
<p>It clearly beats last year's figure for rice. For corn the edge is small, and in a stricter test on
areas with enough recent history it is no longer clear. A plain 5-year average does about as well over
all test years. The <a href="${REPO}/blob/main/reports/baseline_check.md" rel="noopener">full comparison</a>
shows both.</p></section>

<section aria-labelledby="checked"><h2 id="checked">How I checked it</h2>
<ul>
<li><strong>No peeking.</strong> Each test year is predicted from earlier years only. I then scrambled all the
later data and ran it again: no prediction changed.</li>
<li><strong>Ranges, not single numbers.</strong> Every forecast has an 80% range, and I measured how often it held,
for each area as well as overall.</li>
<li><strong>Data checks.</strong> A pipeline tests each PSA release and stores nothing if a check fails.</li>
<li><strong>A live test.</strong> ${liveTestHTML(la)}</li>
</ul></section>

<section aria-labelledby="short"><h2 id="short">Where it falls short</h2>
<ul>
<li>It can't see this season's typhoons, drought or pests.</li>
${isNum(prod.palay) && isNum(prod.corn) ? `<li>The range for total production is too narrow: it held only ${pct(prod.palay)} of the time for rice and ${pct(prod.corn)} for corn.</li>` : ''}
<li>I chose the blend after seeing the test results, so the live test is the only fully clean one.</li>
</ul>
<p>Next I would map rice and corn fields separately, then give the satellites a fairer second try.</p></section>

<section aria-labelledby="tools"><h2 id="tools">Tools</h2>
<p>Python (pandas, scikit-learn), automated tests, a weekly GitHub Actions data check, and a plain
JavaScript site on Vercel. I used AI coding assistants (Kiro and Claude) to help write and test the code.</p></section>

<section aria-labelledby="contact"><h2 id="contact">See the work or get in touch</h2>
<ul class="contact-links">
<li><a href="${LINKEDIN}" rel="noopener">Message me on LinkedIn</a></li>
<li><a href="${REPO}" rel="noopener">Code and tests on GitHub</a></li>
<li><a href="https://github.com/JamielBacus" rel="noopener">My GitHub profile</a></li>
<li><a href="findings.html">Full results and limits</a></li>
</ul></section>`;
}
