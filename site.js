'use strict';

// Rows follow the paper's policy order, followed by the 11-policy mean.
// Each metric has a no-gaze score, a gaze score, and a gain in percentage points.
const outcomes = [
  // All workspaces
  [["45.1", "63.9", "+18.7", "62.1", "73.3", "+11.1"], ["42.1", "52.7", "+10.6", "60.4", "63.3", "+2.9"], ["24.0", "31.6", "+7.6", "40.4", "44.3", "+3.9"], ["30.0", "41.9", "+11.9", "49.4", "58.4", "+9.0"], ["27.1", "44.3", "+17.1", "48.4", "57.4", "+9.0"], ["30.3", "44.9", "+14.6", "48.3", "56.3", "+8.0"], ["38.4", "50.6", "+12.1", "51.9", "63.3", "+11.4"], ["15.9", "30.0", "+14.1", "45.4", "49.0", "+3.6"], ["18.4", "26.4", "+8.0", "37.7", "41.3", "+3.6"], ["16.6", "27.0", "+10.4", "40.1", "40.3", "+0.1"], ["19.9", "29.3", "+9.4", "33.3", "43.0", "+9.7"], ["28.0", "40.2", "+12.2", "47.1", "53.6", "+6.6"]],
  // Cabinet Doors
  [["70", "92", "+22", "90", "95", "+5"], ["55", "74", "+19", "81", "81", "0"], ["62", "85", "+23", "77", "94", "+17"], ["63", "93", "+30", "82", "96", "+14"], ["62", "85", "+23", "83", "93", "+10"], ["67", "100", "+33", "87", "100", "+13"], ["64", "99", "+35", "88", "99", "+11"], ["62", "77", "+15", "86", "79", "−7"], ["38", "45", "+7", "45", "47", "+2"], ["37", "70", "+33", "43", "75", "+32"], ["26", "69", "+43", "66", "91", "+25"], ["55.1", "80.8", "+25.7", "75.3", "86.4", "+11.1"]],
  // Ceiling Panel
  [["36", "64", "+28", "68", "70", "+2"], ["40", "58", "+18", "71", "64", "−7"], ["29", "47", "+18", "55", "67", "+12"], ["38", "44", "+6", "80", "79", "−1"], ["31", "63", "+32", "64", "67", "+3"], ["54", "95", "+41", "94", "97", "+3"], ["35", "51", "+16", "69", "59", "−10"], ["13", "21", "+8", "81", "65", "−16"], ["24", "33", "+9", "86", "66", "−20"], ["37", "53", "+16", "82", "55", "−27"], ["33", "45", "+12", "33", "50", "+17"], ["33.6", "52.2", "+18.5", "71.2", "67.2", "−4.0"]],
  // Under-Car 1-Pin
  [["51", "80", "+29", "58", "82", "+24"], ["59", "86", "+27", "60", "87", "+27"], ["20", "29", "+9", "45", "48", "+3"], ["41", "53", "+12", "54", "57", "+3"], ["44", "67", "+23", "56", "70", "+14"], ["41", "39", "−2", "44", "40", "−4"], ["52", "70", "+18", "60", "74", "+14"], ["6", "40", "+34", "40", "62", "+22"], ["10", "28", "+18", "34", "37", "+3"], ["6", "24", "+18", "40", "42", "+2"], ["10", "29", "+19", "35", "45", "+10"], ["30.9", "49.5", "+18.6", "47.8", "58.5", "+10.7"]],
  // Glass Rack
  [["38", "71", "+33", "46", "71", "+25"], ["41", "44", "+3", "49", "44", "−5"], ["26", "33", "+7", "41", "33", "−8"], ["23", "33", "+10", "44", "51", "+7"], ["20", "38", "+18", "35", "38", "+3"], ["22", "26", "+4", "33", "34", "+1"], ["26", "37", "+11", "34", "38", "+4"], ["11", "33", "+22", "33", "54", "+21"], ["29", "36", "+7", "34", "36", "+2"], ["26", "19", "−7", "33", "32", "−1"], ["33", "25", "−8", "33", "34", "+1"], ["26.8", "35.9", "+9.1", "37.7", "42.3", "+4.5"]],
  // Under-Car Multi-Bolt
  [["14", "34", "+20", "54", "80", "+26"], ["13", "27", "+14", "60", "83", "+23"], ["11", "12", "+1", "29", "41", "+12"], ["3", "13", "+10", "26", "38", "+12"], ["1", "24", "+23", "47", "80", "+33"], ["15", "39", "+24", "56", "91", "+35"], ["14", "6", "−8", "29", "67", "+38"], ["3", "9", "+6", "41", "31", "−10"], ["9", "21", "+12", "39", "70", "+31"], ["0", "10", "+10", "43", "45", "+2"], ["15", "9", "−6", "24", "29", "+5"], ["8.9", "18.5", "+9.6", "40.7", "59.5", "+18.8"]],
  // Wide Shield (3-Arm)
  [["37", "33", "−4", "46", "35", "−11"], ["36", "17", "−19", "38", "21", "−17"], ["3", "3", "0", "6", "4", "−2"], ["15", "32", "+17", "22", "51", "+29"], ["22", "22", "0", "31", "32", "+1"], ["0", "0", "0", "2", "8", "+6"], ["35", "49", "+14", "35", "49", "+14"], ["4", "10", "+6", "14", "26", "+12"], ["14", "15", "+1", "17", "23", "+6"], ["0", "0", "0", "18", "8", "−10"], ["5", "11", "+6", "18", "27", "+9"], ["15.5", "17.5", "+1.9", "22.5", "25.8", "+3.4"]],
  // Under-Car (4-Arm)
  [["70", "73", "+3", "73", "80", "+7"], ["51", "63", "+12", "64", "63", "−1"], ["17", "12", "−5", "30", "23", "−7"], ["27", "25", "−2", "38", "37", "−1"], ["10", "11", "+1", "23", "22", "−1"], ["13", "15", "+2", "22", "24", "+2"], ["43", "42", "−1", "48", "57", "+9"], ["12", "20", "+8", "23", "26", "+3"], ["5", "7", "+2", "9", "10", "+1"], ["10", "13", "+3", "22", "25", "+3"], ["17", "17", "0", "24", "25", "+1"], ["25.0", "27.1", "+2.1", "34.2", "35.6", "+1.5"]]
];
const workspace = document.querySelector('#workspace');
const scores = document.querySelector('#scores');
const scopeText = document.querySelector('#scope');
const meanLabel = scopeText.textContent;
function showResults() {
  const index = Number(workspace.value);
  const table = outcomes[index];
  const name = workspace.selectedOptions[0].textContent;
  const policyRows = [...scores.querySelectorAll('tr.policy'), scores.tFoot.rows[0]];
  const best = table[0].map((_, j) =>
    j % 3 === 2 ? null : Math.max(...table.slice(0, -1).map(row => Number(row[j]))));
  scores.setAttribute('aria-label', 'Policy scores for ' + name);
  policyRows.forEach((row, i) => {
    row.querySelectorAll('td').forEach((cell, j) => {
      const value = table[i][j];
      cell.textContent = value;
      cell.classList.toggle('negative', value.startsWith('−'));
      cell.classList.toggle('best', i < table.length - 1 && Number(value) === best[j]);
    });
  });
  scopeText.textContent = index === 0 ? meanLabel :
    name + ' · 100 trials per policy in each gaze condition.';
}
workspace.addEventListener('change', showResults);
window.addEventListener('pageshow', showResults);

const root = document.documentElement;
const themeButton = document.querySelector('#theme');
themeButton.addEventListener('click', () => {
  const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
  root.dataset.theme = next;
  try { localStorage.setItem('gazesafe-theme', next); } catch { /* Session only. */ }
});

const nav = document.querySelector('nav');
const progress = document.querySelector('#progress');
const links = [...nav.querySelectorAll('.menu a')];
const sections = links.map(link => document.querySelector(link.hash));
let pending = false;
function updatePosition() {
  pending = false;
  nav.classList.toggle('show', window.scrollY > 340);
  const height = Math.max(1, root.scrollHeight - window.innerHeight);
  const ratio = Math.min(1, Math.max(0, window.scrollY / height));
  progress.style.transform = 'scaleX(' + ratio + ')';
  const current = ratio > .99 ? sections.length - 1 :
    sections.reduce((last, el, i) => el.getBoundingClientRect().top < innerHeight * .43 ? i : last, -1);
  links.forEach((a,i) => {
    if (i === current) a.setAttribute('aria-current', 'location');
    else a.removeAttribute('aria-current');
  });
}
function queuePosition() {
  if (!pending) requestAnimationFrame(updatePosition);
  pending = true;
}
window.addEventListener('scroll', queuePosition, {passive:true});
window.addEventListener('resize', queuePosition);
updatePosition();

if ('IntersectionObserver' in window && matchMedia('(prefers-reduced-motion:no-preference)').matches) {
  const reveal = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (!isIntersecting) continue;
      target.classList.add('enter');
      target.classList.remove('waiting');
      reveal.unobserve(target);
    }
  }, {rootMargin: '0px 0px 30px'});
  document.querySelectorAll('section').forEach(section => {
    if (section.getBoundingClientRect().top >= innerHeight) {
      section.classList.add('waiting');
      reveal.observe(section);
    }
  });
}

const zoom = document.querySelector('#zoom');
if (typeof zoom.showModal === 'function') {
  const target = zoom.querySelector('img');
  document.querySelectorAll('.frame').forEach(link => {
    link.addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      target.src = link.href;
      target.alt = link.querySelector('img').alt;
      zoom.showModal();
    });
  });
  zoom.addEventListener('click', () => zoom.close());
}

const copy = document.querySelector('#copy');
const bib = document.querySelector('#bib');
let statusTimer;
copy.addEventListener('click', async () => {
  clearTimeout(statusTimer);
  try {
    await navigator.clipboard.writeText(bib.textContent);
    copy.textContent = 'Copied ✓';
    copy.classList.add('ok');
  } catch {
    const selected = window.getSelection();
    selected.selectAllChildren(bib);
    copy.textContent = 'Selected · copy manually';
  }
  statusTimer = setTimeout(() => {
    copy.textContent = 'Copy';
    copy.classList.remove('ok');
  }, 2400);
});
