// Bootstrap for findings.html, accuracy.html and about.html. The page is chosen by
// <body data-page="...">; rendering lives in js/lib/pages.js (pure, tested).
import { renderFindings, renderAccuracy, renderAbout, esc } from './lib/pages.js';
import { historyVintageSentence } from './lib/format.js';

async function getJSON(path) {
  const res = await fetch(path, { cache: 'no-cache' });
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
}

const PAGES = {
  findings: {
    files: ['data/findings.json'],
    optional: ['data/ranges.json'],
    render: ([f, ranges]) => renderFindings(f, ranges),
  },
  accuracy: {
    files: ['data/live_accuracy.json', 'data/meta.json'],
    render: ([la, meta]) => renderAccuracy(la, meta),
  },
  about: { files: ['data/meta.json'], render: ([meta]) => renderAbout(meta) },
};

async function main() {
  const page = PAGES[document.body.dataset.page];
  const out = document.getElementById('content');
  if (!page || !out) return;
  try {
    const data = await Promise.all([
      ...page.files.map(getJSON),
      ...(page.optional ?? []).map((p) => getJSON(p).catch(() => null)),
    ]);
    out.innerHTML = page.render(data);
    out.removeAttribute('aria-busy');
    const vintage = document.getElementById('vintage');
    if (vintage) {
      const meta = data.find((d) => d && d.generated_at) ?? await getJSON('data/meta.json');
      vintage.textContent = `Data generated ${meta.generated_at}. ${historyVintageSentence({
        historyThrough: meta.forecast_history_through,
        dataVintage: meta.data_vintage,
        labels: meta.labels,
      })}`;
    }
  } catch (err) {
    out.removeAttribute('aria-busy');
    out.innerHTML = `<p class="load-error" role="alert">Could not load the data (${esc(err.message)}). Try reloading the page.</p>`;
  }
}

main();
