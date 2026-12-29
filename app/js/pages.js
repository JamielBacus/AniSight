// Bootstrap for findings.html, accuracy.html, about.html and case-study.html. The page is chosen by
// <body data-page="...">; rendering lives in js/lib/pages.js (pure, tested).
import { renderFindings, renderAccuracy, renderAbout, esc } from './lib/pages.js';
import { renderCaseStudy } from './lib/case.js';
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
  case: {
    files: ['data/findings.json', 'data/live_accuracy.json'],
    render: ([f, la]) => renderCaseStudy(f, la),
  },
  about: { files: ['data/meta.json'], render: ([meta]) => renderAbout(meta) },
};

/** "On this page" links for long pages, built from the section headings. */
function addContents() {
  const heads = [...document.querySelectorAll('main h2[id]')];
  if (heads.length < 5) return;
  const nav = document.createElement('nav');
  nav.className = 'toc';
  nav.setAttribute('aria-label', 'On this page');
  const list = document.createElement('ul');
  for (const h of heads) {
    const a = document.createElement('a');
    a.href = `#${h.id}`;
    a.textContent = h.textContent;
    const li = document.createElement('li');
    li.append(a);
    list.append(li);
  }
  nav.append(list);
  document.querySelector('main').prepend(nav);
  document.querySelector('main').classList.add('has-toc');
}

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
    addContents();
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
