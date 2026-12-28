// The page: photo, divider, controls and figures. The model runs in worker.js.
const SAMPLES = { coffee: 'Coffee cup', camera: 'Photographer', chelsea: 'Cat', rocket: 'Rocket launch', grass: 'Grass' };
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const $ = id => document.getElementById(id);
const worker = new Worker('worker.js', { type: 'module' });

let size = 256, ready = false, picture, clean, out, job = 0;

function draw(id, x, n) {
  const c = $(id); c.width = c.height = n;
  const im = new ImageData(n, n), px = new Uint32Array(im.data.buffer);
  for (let i = 0; i < px.length; i++) { const v = Math.min(1, Math.max(0, x[i])) * 255 + .5 | 0; px[i] = 0xff000000 | v << 16 | v << 8 | v; }
  c.getContext('2d').putImageData(im, 0, 0);
}

function say(text, bad = false) { $('msg').textContent = text; $('msg').className = bad ? 'bad' : ''; }

function split(p) {
  p = Math.max(0, Math.min(100, p));
  $('stage').style.setProperty('--x', p + '%'); $('bar').setAttribute('aria-valuenow', Math.round(p));
}

// Wipe the restored photo in from the right edge to the middle.
let wipe;
function reveal() {
  cancelAnimationFrame(wipe);
  if (calm) return split(50);
  const t0 = performance.now(), step = t => {
    const k = Math.min(1, Math.max(0, (t - t0) / 900)); split(100 - 50 * (1 - (1 - k) ** 3));
    if (k < 1) wipe = requestAnimationFrame(step);
  };
  split(100); wipe = requestAnimationFrame(step);
}

function showRight() {
  const truth = $('truth').checked;
  draw('after', truth ? clean : out, size); $('tr').textContent = `${truth ? 'Original' : 'Restored'}, ${size} × ${size}`;
}

// Ask the worker to damage the current photo and restore it.
function update() {
  out = null;
  for (const e of ['after', 'bar', 'tr']) $(e).hidden = true;
  for (const e of ['bp', 'bs', 'op', 'os']) $(e).textContent = '–';
  $('truth').checked = false; $('truth').disabled = true;
  say(ready ? 'Restoring' : '');
  worker.postMessage({ id: ++job, clean, size, noise: +$('noise').value });
}

// Crop the picture to a square, shrink it to the working size and turn it grey.
function prepare() {
  const c = document.createElement('canvas'); c.width = c.height = size;
  const g = c.getContext('2d', { willReadFrequently: true }), s = Math.min(picture.width, picture.height);
  g.imageSmoothingQuality = 'high'; g.fillStyle = '#fff'; g.fillRect(0, 0, size, size);
  g.drawImage(picture, (picture.width - s) / 2, (picture.height - s) / 2, s, s, 0, 0, size, size);
  const d = g.getImageData(0, 0, size, size).data;
  clean = new Float32Array(size * size);
  for (let i = 0; i < clean.length; i++) clean[i] = (.299 * d[4 * i] + .587 * d[4 * i + 1] + .114 * d[4 * i + 2]) / 255;
  update();
}

let pick = 0;
async function load(blob, button) {
  const mine = ++pick, chosen = document.querySelector('#strip [aria-pressed=true]'); let p;
  const mark = on => document.querySelectorAll('#strip button').forEach(b => b.setAttribute('aria-pressed', b === on));
  mark(button); if (ready) say('Opening the photo');   // answer the click at once
  try { p = await createImageBitmap(await blob); } catch {
    if (mine !== pick) return;
    mark(chosen); say('That file could not be read as an image. Try a JPG or PNG.', true);
    return;
  }
  if (mine !== pick) return;
  picture?.close(); picture = p;
  $('noise').value = 1; $('nv').textContent = '1.0x';
  prepare();
}

worker.onmessage = ({ data: d }) => {
  if (d.progress != null) $('load').textContent = d.progress < 100 ? `Loading the model, ${d.progress}%` : 'Starting the model, a few seconds the first time';
  else if (d.broken) $('load').textContent = 'The model did not load. Check your connection and reload the page.';
  else if (d.ready) {
    ready = true; document.body.dataset.ready = d.ready;
    if (picture) prepare();
  } else if (d.size) { size = d.size; prepare(); } else if (d.id !== job) return;
  else if (d.failed) { $('load').hidden = true; say('The model could not run in this browser. Try a recent Chrome or Edge.', true); }
  else if (d.noisy) { draw('before', d.noisy, size / 2); $('tl').textContent = `Noisy, ${size / 2} × ${size / 2}`; }
  else {
    out = d.out; $('load').hidden = true;
    for (const [k, v] of [['b', d.base], ['o', d.ours]]) { $(k + 'p').textContent = v[0].toFixed(2) + ' dB'; $(k + 's').textContent = v[1].toFixed(3); }
    showRight(); $('truth').disabled = false;
    for (const e of ['after', 'bar', 'tr']) $(e).hidden = false;
    say(`Restored in ${d.seconds.toFixed(1)} s on this device`); reveal();
  }
};

// ---- figures, drawn from docs/data.json ----------------------------------
const el = (svg, tag, a, text) => {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in a) e.setAttribute(k, a[k]);
  if (text != null) e.textContent = text;
  svg.append(e); return e;
};

function drawResults(rows) {
  const s = $('chart'), W = s.clientWidth, H = s.clientHeight, base = H - 6, top = 18, left = 44, max = 18;
  s.replaceChildren(); s.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const y = v => base - v / max * (base - top), w = (W - left) / rows.length, gain = r => r[2] - r[1];
  for (const v of [0, 5, 10, 15]) {
    el(s, 'line', { x1: left, x2: W, y1: y(v), y2: y(v), stroke: '#000', 'stroke-opacity': v ? .28 : 1 });
    el(s, 'text', { x: 0, y: y(v) + 5 }, v ? v : '0 dB');
  }
  const bars = rows.map((r, i) => el(s, 'rect', { x: left + i * w, y: y(gain(r)), width: Math.max(.6, w - (w > 3 ? 1 : .3)), height: Math.max(1, base - y(gain(r))) }));
  const mid = left + 128 * w, my = y(2.9);
  el(s, 'line', { x1: mid, x2: mid, y1: my - 4, y2: my - 58, stroke: '#000' });
  el(s, 'text', { x: mid, y: my - 66, 'text-anchor': 'middle' }, 'Half gained more than 2.9 dB');
  const pick = e => {
    const i = Math.max(0, Math.min(255, Math.floor((e.clientX - s.getBoundingClientRect().left - left) / w))), r = rows[i];
    bars.forEach((b, k) => b.setAttribute('fill', k === i ? '#fff' : '#000'));
    $('pick').textContent = `Photo ${r[0]}: ${r[1].toFixed(2)} dB enlarged, ${r[2].toFixed(2)} dB restored, a gain of ${gain(r).toFixed(2)} dB`;
  };
  s.onpointermove = s.onpointerdown = pick;
}

function drawKernel(K) {
  const s = $('kernel'), W = s.clientWidth, H = s.clientHeight, c = H / 6;
  s.replaceChildren(); s.setAttribute('viewBox', `0 0 ${W} ${H}`);
  K.forEach((row, i) => row.forEach((k, j) => {
    const g = Math.round(255 * (1 - Math.max(0, k) / .36));
    el(s, 'rect', { x: j * c, y: i * c, width: c - 2, height: c - 2, fill: k < -.02 ? '#ffc800' : k < .02 ? '#e4e4e4' : `rgb(${g},${g},${g})` });
    if (k > .2) el(s, 'text', { x: j * c + c / 2 - 1, y: i * c + c / 2 + 4, 'text-anchor': 'middle', fill: '#fff' }, k.toFixed(2));
  }));
  const x = H + 14;
  if (W - x > 130) [['Adds most', '#000', 0], ['Subtracts slightly', '#ffc800', 1], ['Almost no effect', '#e4e4e4', 2]].forEach(([t, f, i]) => {
    el(s, 'rect', { x, y: 4 + i * 30, width: 18, height: 18, fill: f }); el(s, 'text', { x: x + 27, y: 18 + i * 30 }, t);
  });
}

function drawLaw(points, c) {
  const s = $('law'), W = s.clientWidth, H = s.clientHeight, b = H - 30, l = 4, max = .028;
  s.replaceChildren(); s.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const X = v => l + v * (W - l - 10), Y = v => b - v / max * (b - 10);
  el(s, 'path', { d: `M${l} 10V${b}H${W}`, fill: 'none', stroke: '#000' });
  let d = '';
  for (let i = 0; i <= 50; i++) d += (i ? 'L' : 'M') + X(i / 50).toFixed(1) + ' ' + Y(c.sigma_g ** 2 + (c.sigma_s * i / 50) ** 2).toFixed(1);
  el(s, 'path', { d, fill: 'none', stroke: '#ffc800', 'stroke-width': 7 });
  for (const [m, v] of points) el(s, 'circle', { cx: X(m), cy: Y(v), r: 3.5 });
  el(s, 'text', { x: l + 12, y: 24 }, 'More noise'); el(s, 'text', { x: l, y: H - 8 }, 'Dark'); el(s, 'text', { x: W, y: H - 8, 'text-anchor': 'end' }, 'Bright');
}

async function start() {
  const data = await (await fetch('data.json')).json(), cal = data.calibration;
  worker.postMessage({ calibration: cal, wasm: new URLSearchParams(location.search).get('backend') === 'wasm' });
  const own = $('strip').firstElementChild, get = src => fetch(src).then(r => r.blob());
  for (const [name, label] of Object.entries(SAMPLES)) {
    const b = document.createElement('button'), i = new Image();
    i.src = `photos/${name}.png`; i.alt = label; b.type = 'button'; b.append(i); b.onclick = () => load(get(i.src), b);
    $('strip').insertBefore(b, own);
  }
  const first = $('strip').firstElementChild;
  load(get(first.firstChild.src), first);

  await document.fonts.ready;
  let width = 0;                                // redraw the figures only when the page width changes
  new ResizeObserver(() => {
    const w = $('results').clientWidth;
    if (w !== width) { width = w; drawResults(data.validation); drawKernel(cal.K); drawLaw(data.noise, cal); }
  }).observe($('results'));
}

$('truth').onchange = showRight;
$('noise').oninput = e => { $('nv').textContent = (+e.target.value).toFixed(1) + 'x'; };
$('noise').onchange = update;
$('file').onchange = e => { const f = e.target.files[0]; if (f) load(f); e.target.value = ''; };
const stage = $('stage'), move = e => { cancelAnimationFrame(wipe); const r = stage.getBoundingClientRect(); split((e.clientX - r.left) / r.width * 100); };
stage.onpointerdown = e => { if (!out) return; stage.setPointerCapture(e.pointerId); move(e); stage.onpointermove = move; };
stage.onpointerup = stage.onpointercancel = () => { stage.onpointermove = null; };
$('bar').onkeydown = e => { const d = { ArrowLeft: -5, ArrowRight: 5 }[e.key]; if (d) { e.preventDefault(); cancelAnimationFrame(wipe); split(+$('bar').getAttribute('aria-valuenow') + d); } };
start().catch(e => { console.error(e); $('load').textContent = 'The model did not load. Check your connection and reload the page.'; });
