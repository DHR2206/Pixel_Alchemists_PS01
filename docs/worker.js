// Background worker: damages the photo, runs the network and scores the result, so the page itself never blocks.
// The maths mirrors src/kla_core.py.
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const reflect = (i, n) => { if (i < 0) i = -i; return i >= n ? 2 * n - 2 - i : i; };

let ort, session, cal, next, working = false, onGpu = false, sized = false;

function gauss() {
  return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
}

// Degrader.__call__: part of the noise goes in before the blur-and-shrink step, the rest after.
function degrade(x, n, mult, c, noise = gauss) {
  const flat = c.K.flat(), sumK2 = flat.reduce((s, k) => s + k * k, 0);
  const hr = Math.sqrt(c.beta / sumK2), lr = Math.sqrt(1 - c.beta), sg = c.sigma_g * mult, ss = c.sigma_s * mult;
  const h = x.map(v => v * (1 + noise() * ss * hr) + noise() * sg * hr);
  const m = n / 2, y = new Float32Array(m * m);
  for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) {
    let s = 0;
    for (let a = 0; a < 6; a++) for (let b = 0; b < 6; b++)
      s += c.K[a][b] * h[reflect(2 * i + a - 2, n) * n + reflect(2 * j + b - 2, n)];
    y[i * m + j] = s * (1 + noise() * ss * lr) + noise() * sg * lr;
  }
  return y;
}

function bilinear(x, m) {
  const n = 2 * m, y = new Float32Array(n * n), cl = v => Math.min(m - 1, Math.max(0, v));
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const u = cl((i + .5) / 2 - .5), v = cl((j + .5) / 2 - .5), a = Math.floor(u), b = Math.floor(v), p = u - a, q = v - b;
    const c = cl(a + 1), d = cl(b + 1);
    y[i * n + j] = (1 - p) * ((1 - q) * x[a * m + b] + q * x[a * m + d]) + p * ((1 - q) * x[c * m + b] + q * x[c * m + d]);
  }
  return y;
}

const clamp = x => x.map(v => Math.min(1, Math.max(0, v)));

function psnr(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return -10 * Math.log10(s / a.length);
}

// 11x11 Gaussian SSIM with zero padding, as in kla_core.ssim
function ssim(x, y, n) {
  let g = Array.from({ length: 11 }, (_, i) => Math.exp(-((i - 5) ** 2) / 4.5));
  const t = g.reduce((a, b) => a + b); g = g.map(v => v / t);
  const blur = f => {
    const h = new Float64Array(n * n), o = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) for (let k = -5; k <= 5; k++) if (j + k >= 0 && j + k < n) h[i * n + j] += g[k + 5] * f(i * n + j + k);
    for (let i = 0; i < n; i++) for (let k = -5; k <= 5; k++) if (i + k >= 0 && i + k < n) for (let j = 0; j < n; j++) o[i * n + j] += g[k + 5] * h[(i + k) * n + j];
    return o;
  };
  const mx = blur(i => x[i]), my = blur(i => y[i]), xx = blur(i => x[i] * x[i]), yy = blur(i => y[i] * y[i]), xy = blur(i => x[i] * y[i]);
  let s = 0;
  for (let i = 0; i < n * n; i++) {
    const a = mx[i], b = my[i];
    s += ((2 * a * b + 1e-4) * (2 * (xy[i] - a * b) + 9e-4)) / ((a * a + b * b + 1e-4) * (xx[i] - a * a + yy[i] - b * b + 9e-4));
  }
  return s / (n * n);
}

async function run(x, m) {
  const r = await session.run({ degraded: new ort.Tensor('float32', x, [1, 1, m, m]) });
  return clamp(r.restored.data);
}

async function fetchModel(file) {
  const r = await fetch(file);
  if (!r.ok) throw Error(file + ' ' + r.status);
  const total = +file.split('?bytes=')[1], parts = [], rd = r.body.getReader();
  for (let got = 0, shown = -1; ;) {
    const { value, done } = await rd.read();
    if (done) break;
    parts.push(value); got += value.length;
    const p = Math.min(99, Math.round(got / total * 100));
    if (p > shown) postMessage({ progress: shown = p });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function init({ calibration, wasm }) {
  cal = calibration;
  let gpu = false, half = false;
  try {
    const a = wasm ? null : await navigator.gpu?.requestAdapter();
    gpu = !!a; half = !!a?.features.has('shader-f16');
  } catch { /* no WebGPU */ }
  // Half precision is what inference.py uses on a GPU too. It is quicker and half the download.
  const model = fetchModel(half ? 'model-fp16.onnx?bytes=7.6e6' : 'model.onnx?bytes=15e6');
  fetch(`${ORT}ort-wasm-simd-threaded${gpu ? '.asyncify' : ''}.wasm`).catch(() => {});  // fetch the runtime early; ORT then finds it in the cache
  ort = await import(ORT + (gpu ? 'ort.webgpu.min.mjs' : 'ort.wasm.min.mjs'));
  ort.env.logLevel = 'error'; ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = 1;
  const bytes = await model;
  postMessage({ progress: 100 });
  session = await ort.InferenceSession.create(bytes, {
    executionProviders: [gpu ? 'webgpu' : 'wasm'],
    graphOptimizationLevel: gpu ? 'disabled' : 'all',       // on a GPU it only slows the start
  });
  onGpu = gpu;
  postMessage({ ready: gpu ? 'webgpu' : 'wasm' });
}

// Photos start at 256 pixels. Once the first one is done, time a second run: only a
// quick graphics card moves up to 512, so a slow one never ties up the whole screen.
async function chooseSize() {
  sized = true;
  if (!onGpu) return;
  const t = performance.now();
  await run(new Float32Array(128 * 128), 128);
  if (performance.now() - t < 120) postMessage({ size: 512 });
}

const breathe = () => new Promise(r => setTimeout(r));

async function work() {
  if (working) return;
  working = true;
  while (next) {
    const { id, clean, size, noise } = next, m = size / 2;
    next = null;
    try {
      const noisy = degrade(clean, size, noise, cal);
      postMessage({ id, noisy });
      if (!session) continue;
      await breathe(); if (next) continue;                  // a newer photo was picked: skip this one
      const t = performance.now(), out = await run(noisy.slice(), m), seconds = (performance.now() - t) / 1000;
      await breathe(); if (next) continue;
      const base = clamp(bilinear(noisy, m)), score = x => [psnr(x, clean), ssim(x, clean, size)];
      postMessage({ id, out, seconds, base: score(base), ours: score(out) }, [out.buffer]);
      if (!sized) await chooseSize();
    } catch (e) { console.error(e); postMessage({ id, failed: true }); }
  }
  working = false;
}

onmessage = e => {
  if (e.data.calibration) init(e.data).catch(x => { console.error(x); postMessage({ broken: true }); });
  else { next = e.data; work(); }
};
