// Map tab: the UMAP of the clustering as a WebGL scatter. Hover a dot for its cell (crop, cell only, slide context,
// cluster, scores); click pins the card, double-click opens the cell in its slide.
let MAP = null, MV = null, MAPLAB = { cells: {}, clusters: {} };
const MAP_BG = [11, 16, 32];
const FOV3 = 0.7, CAM0 = { tx: 0, ty: 0, tz: 0, yaw: -0.55, pitch: 0.38, dist: 3.3 };   // 3-D camera: vertical field of view (rad), start pose
const SRC_NAME = { bundle: 'cell shown elsewhere in review', random: 'random cell (slide-balanced)', floor: 'extra cell of a small cluster' };
const BY = { l1: 'Broad cluster (L1)', l2: 'Fine cluster (L2)', label: 'Review labels', atypia: 'Atypia score', rare: 'Outlier score',
  area: 'Cell size', slide: 'Slide', scanner: 'Scanner', profile: 'Scan profile (stain)', batch: 'Scan batch (scanner + profile)',
  date: 'Scan date', src: 'Why the cell is on the map' };
const META = { scanner: 'scanner_id', profile: 'scan_profile', batch: 'scan_batch', date: 'scan_date' };   // slide manifest fields
const metaOf = (k, s) => { const v = MAP.smeta && MAP.smeta[k]; return v ? v[s] : null; };
const dateKey = d => String(d).replace(/^(\d+)\/(\d+)\/(\d+)$/, (_, m, dd, y) => `${y.padStart(4, '20')}${m.padStart(2, '0')}${dd.padStart(2, '0')}`);
const hasBy = k => CONT[k] ? !!MAP.pct[k] : META[k] ? !!(MAP.smeta && MAP.smeta[META[k]] && MAP.smeta[META[k]].some(v => v != null)) : k !== 'src' || MAP.srcs.length > 0;
const CONT = { atypia: 'atypia', rare: 'rare', area: 'area' };
const BUCKETS = [['top 1%', 0.99], ['95–99th percentile', 0.95], ['80–95th percentile', 0.8], ['50–80th percentile', 0.5], ['bottom half', 0]];
const GRAD = [[0, '#283a73'], [0.5, '#2f7fb5'], [0.8, '#45c4a0'], [0.95, '#f2d14b'], [0.99, '#ff7a3d'], [1, '#ff2e63']];
const CLASSCOL = { squamous_superficial: '#7dd3fc', squamous_intermediate: '#60a5fa', squamous_parabasal: '#818cf8', squamous_metaplastic: '#a78bfa',
  endocervical: '#34d399', endometrial: '#10b981', asc_us_lsil: '#fbbf24', asc_h_hsil: '#f97316', dyskeratotic_scc: '#ef4444', agc: '#f43f5e',
  neutrophil: '#c084fc', lymphocyte_histiocyte: '#e879f9', organism: '#a3e635', rbc: '#b45353', debris_artifact: '#8a817c', benign_unspecified: '#94a3b8' };

const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const toHex = c => '#' + c.map(v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('');
function rgb2hsl([r, g, b]) {
  r /= 255; g /= 255; b /= 255; const mx = Math.max(r, g, b), mn = Math.min(r, g, b), l = (mx + mn) / 2; let h = 0, s = 0;
  if (mx !== mn) { const d = mx - mn; s = l > 0.5 ? d / (2 - mx - mn) : d / (mx + mn);
    h = mx === r ? (g - b) / d + (g < b ? 6 : 0) : mx === g ? (b - r) / d + 2 : (r - g) / d + 4; h *= 60; }
  return [h, s, l];
}
function hsl2rgb(h, s, l) {
  h = ((h % 360) + 360) % 360; const c = (1 - Math.abs(2 * l - 1)) * s, x = c * (1 - Math.abs((h / 60) % 2 - 1)), m = l - c / 2;
  const [r, g, b] = h < 60 ? [c, x, 0] : h < 120 ? [x, c, 0] : h < 180 ? [0, c, x] : h < 240 ? [0, x, c] : h < 300 ? [x, 0, c] : [c, 0, x];
  return [(r + m) * 255, (g + m) * 255, (b + m) * 255];
}
const gradAt = t => { for (let i = 1; i < GRAD.length; i++) if (t <= GRAD[i][0]) { const [a, ca] = GRAD[i - 1], [b, cb] = GRAD[i], f = (t - a) / (b - a || 1);
  const A = hex(ca), B = hex(cb); return A.map((v, k) => v + (B[k] - v) * f); } return hex(GRAD[GRAD.length - 1][1]); };
const numId = s => s.split('.').map(Number);
const cmpId = (a, b) => { const x = numId(a), y = numId(b); for (let i = 0; i < Math.max(x.length, y.length); i++) { const d = (x[i] ?? -1) - (y[i] ?? -1); if (d) return isNaN(d) ? String(a).localeCompare(b) : d; } return 0; };

function ranks(a) {
  const n = a.length, idx = []; for (let i = 0; i < n; i++) if (a[i] != null) idx.push(i);
  idx.sort((i, j) => a[i] - a[j]); const r = new Float32Array(n).fill(NaN), m = idx.length;
  idx.forEach((i, k) => { r[i] = m > 1 ? k / (m - 1) : 0.5; }); return r;
}

function prepMap(d) {
  const n = d.n, G = 256, x = Float32Array.from(d.x), y = Float32Array.from(d.y);
  setL1Order(d.l1s);
  const m = { ...d, x, y, l1c: Int32Array.from(d.l1), l2c: Int32Array.from(d.l2), sc: Int32Array.from(d.s), pct: {}, G };
  for (const k of ['atypia', 'rare', 'area']) if (d[k]) m.pct[k] = ranks(d[k]);
  let seed = 12345; const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
  m.perm = new Uint32Array(n); for (let i = 0; i < n; i++) m.perm[i] = i;
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); const t = m.perm[i]; m.perm[i] = m.perm[j]; m.perm[j] = t; }
  const cell = new Int32Array(n), cnt = new Int32Array(G * G + 1), gi = v => Math.max(0, Math.min(G - 1, Math.floor((v + 1.1) / 2.2 * G)));
  for (let i = 0; i < n; i++) { cell[i] = gi(y[i]) * G + gi(x[i]); cnt[cell[i] + 1]++; }
  for (let i = 0; i < G * G; i++) cnt[i + 1] += cnt[i];
  const fill = cnt.slice(), items = new Int32Array(n); for (let i = 0; i < n; i++) items[fill[cell[i]]++] = i;
  m.gstart = cnt; m.gitems = items; m.gi = gi;
  m.index = new Map(d.ids.map((id, i) => [id, i]));
  m.srcs = d.src ? [...new Set(d.src)] : [];
  m.has3 = !!(d.x3 && d.y3 && d.z3 && d.x3.length === n);
  if (m.has3) { m.x3 = Float32Array.from(d.x3); m.y3 = Float32Array.from(d.y3); m.z3 = Float32Array.from(d.z3);
    let lo = Infinity; for (let i = 0; i < n; i++) if (m.y3[i] < lo) lo = m.y3[i]; m.floor3 = (isFinite(lo) ? lo : -1) - 0.08; }
  return m;
}

async function mapLoadLabels() { MAPLAB = await api('/api/map/labels').catch(() => ({ cells: {}, clusters: {} })); }

function mapClusterClass(l2, l1) {
  for (const k of [l2, l1]) { const c = MAPLAB.clusters[k]; if (c && c.label && !['skip', 'mixed'].includes(c.label) && c.status !== 'skip')
    return c.label === 'junk' ? 'debris_artifact' : c.label; }
  return null;
}

// colours, legend keys and draw order for the current "colour by"
function mapColour(by) {
  const M = MAP, n = M.n, col = new Uint8Array(n * 4), key = new Int32Array(n).fill(-1), legend = [];
  let order = M.perm;
  const set = (i, c, a = 0.8) => { col[i * 4] = c[0]; col[i * 4 + 1] = c[1]; col[i * 4 + 2] = c[2]; col[i * 4 + 3] = a * 255; };
  if (by === 'l1' || by === 'l2') {
    const names = by === 'l1' ? M.l1s : M.l2s, codes = by === 'l1' ? M.l1c : M.l2c, cc = names.map(() => null);
    if (by === 'l1') names.forEach((id, k) => { cc[k] = hex(l1Color(id)); });
    else {
      const sib = {}; names.forEach(id => (sib[id.split('.')[0]] ||= []).push(id));
      const dl = [0, 0.13, -0.12, 0.23, -0.2, 0.07, -0.06], dh = [0, 9, -9, 16, -16, 4, -4];
      names.forEach((id, k) => { const p = id.split('.')[0], j = sib[p].sort(cmpId).indexOf(id), [h, s, l] = rgb2hsl(hex(l1Color(p)));
        cc[k] = hsl2rgb(h + dh[j % 7], Math.min(1, s * 1.05), Math.max(0.28, Math.min(0.8, l + dl[j % 7]))); });
    }
    const cnt = new Int32Array(names.length); for (let i = 0; i < n; i++) { const k = codes[i]; key[i] = k; cnt[k]++; set(i, cc[k]); }
    names.forEach((id, k) => legend.push({ k, id, name: id, sub: clusterName(id), color: toHex(cc[k]), n: cnt[k] }));
    legend.sort((a, b) => cmpId(a.id, b.id));
  } else if (CONT[by]) {
    const p = M.pct[by]; if (!p) return mapColour('l1');
    const cnt = new Int32Array(BUCKETS.length + 1);
    for (let i = 0; i < n; i++) { const t = p[i];
      if (t !== t) { key[i] = BUCKETS.length; set(i, [75, 85, 99], 0.5); } else { const b = BUCKETS.findIndex(([, lo]) => t >= lo); key[i] = b; set(i, gradAt(t), 0.55 + 0.4 * t); }
      cnt[key[i]]++; }
    BUCKETS.forEach(([nm_, lo], k) => legend.push({ k, id: nm_, name: nm_, color: toHex(gradAt(Math.min(1, lo + 0.005))), n: cnt[k] }));
    if (cnt[BUCKETS.length]) legend.push({ k: BUCKETS.length, id: 'none', name: 'no score', color: '#4b5563', n: cnt[BUCKETS.length] });
    order = Uint32Array.from(M.perm).sort((a, b) => (p[a] || 0) - (p[b] || 0));
  } else if (by === 'label') {
    const cls = [], ci = {}, cnt = [], cntc = [], get = c => { if (!(c in ci)) { ci[c] = cls.length; cls.push(c); cnt.push(0); cntc.push(0); } return ci[c]; };
    const colOf = c => hex(CLASSCOL[c] || L1PAL[[...c].reduce((a, ch) => a + ch.charCodeAt(0), 0) % L1PAL.length]);
    const none = [70, 78, 98], lo = [], hi = [];
    for (let i = 0; i < n; i++) {
      const own = MAPLAB.cells[M.ids[i]];
      if (own) { const k = get(own); key[i] = k; cnt[k]++; set(i, colOf(own), 0.95); hi.push(i); continue; }
      const c = mapClusterClass(M.l2s[M.l2c[i]], M.l1s[M.l1c[i]]);
      if (c) { const k = get(c); key[i] = k; cntc[k]++; set(i, colOf(c), 0.4); } else set(i, none, 0.4);
      lo.push(i);
    }
    cls.forEach((c, k) => legend.push({ k, id: c, name: nm(c), color: toHex(colOf(c)), n: cnt[k] + cntc[k],
      sub: `${fmtN(cnt[k])} labelled · ${fmtN(cntc[k])} via cluster` }));
    legend.sort((a, b) => b.n - a.n);
    const pos = new Uint32Array(n); M.perm.forEach((v, j) => { pos[v] = j; });
    lo.sort((a, b) => pos[a] - pos[b]); order = Uint32Array.from([...lo, ...hi]);   // labelled cells on top
  } else if (by === 'slide') {
    const cnt = new Int32Array(M.slides.length), cc = M.slides.map((_, k) => hsl2rgb(k * 137.508, 0.62, 0.58 + 0.08 * ((k % 3) - 1)));
    for (let i = 0; i < n; i++) { const k = M.sc[i]; key[i] = k; cnt[k]++; set(i, cc[k], 0.75); }
    M.slides.forEach((id, k) => legend.push({ k, id, name: id, sub: metaOf('slide_name', k) || '', color: toHex(cc[k]), n: cnt[k] }));
    legend.sort((a, b) => b.n - a.n);
  } else if (META[by]) {
    const vals = M.smeta && M.smeta[META[by]]; if (!vals) return mapColour('l1');
    const cats = [...new Set(vals.map(v => v ?? 'unknown'))].sort((a, b) => a === 'unknown' ? 1 : b === 'unknown' ? -1 :
      by === 'date' ? dateKey(a).localeCompare(dateKey(b)) : String(a).localeCompare(String(b), undefined, { numeric: true }));
    const ci = new Map(cats.map((c, k) => [c, k])), sk = vals.map(v => ci.get(v ?? 'unknown')), nk = cats.filter(c => c !== 'unknown').length;
    const cc = cats.map((c, k) => c === 'unknown' ? [107, 114, 128] : by === 'date' ? gradAt(nk > 1 ? 0.05 + 0.95 * k / (nk - 1) : 0.5) : hex(L1PAL[k % L1PAL.length]));
    const cnt = new Int32Array(cats.length), ns = new Int32Array(cats.length); sk.forEach(k => ns[k]++);
    for (let i = 0; i < n; i++) { const k = sk[M.sc[i]]; key[i] = k; cnt[k]++; set(i, cc[k], 0.75); }
    cats.forEach((c, k) => legend.push({ k, id: c, name: c, sub: `${ns[k]} slide${ns[k] === 1 ? '' : 's'}`, color: toHex(cc[k]), n: cnt[k] }));
    if (by !== 'date') legend.sort((a, b) => b.n - a.n);
  } else if (by === 'src') {
    const S = M.srcs, cc = [[96, 165, 250], [52, 211, 153], [251, 191, 36]], cnt = new Int32Array(S.length);
    for (let i = 0; i < n; i++) { const k = S.indexOf(M.src[i]); key[i] = k; cnt[k]++; set(i, cc[k % 3], 0.75); }
    S.forEach((id, k) => legend.push({ k, id, name: SRC_NAME[id] || id, color: toHex(cc[k % 3]), n: cnt[k] }));
  }
  return { by, col, key, legend, order };
}

function mapCentroids(C) {   // label position of each legend key: the densest 64x64 cell (3-D: 20^3 voxel) of its points
  if (!['l1', 'l2', 'slide'].includes(C.by) && !META[C.by]) return [];
  const M = MAP, n = M.n, d3 = MV.d3, G = d3 ? 20 : 64, GG = d3 ? G * G * G : G * G;
  const nk = C.legend.length ? Math.max(...C.legend.map(l => l.k)) + 1 : 0, cnt = new Int32Array(nk * GG);
  const gi = v => Math.max(0, Math.min(G - 1, Math.floor((v + 1.1) / 2.2 * G)));
  const cellOf = d3 ? i => (gi(M.z3[i]) * G + gi(M.y3[i])) * G + gi(M.x3[i]) : i => gi(M.y[i]) * G + gi(M.x[i]);
  for (let i = 0; i < n; i++) cnt[C.key[i] * GG + cellOf(i)]++;
  const best = new Int32Array(nk).fill(-1);
  for (let k = 0; k < nk; k++) { let b = -1, bv = 0; for (let c = 0; c < GG; c++) { const v = cnt[k * GG + c]; if (v > bv) { bv = v; b = c; } } best[k] = b; }
  const sx = new Float64Array(nk), sy = new Float64Array(nk), sz = new Float64Array(nk), sn = new Int32Array(nk);
  for (let i = 0; i < n; i++) { const k = C.key[i]; if (cellOf(i) === best[k]) {
    if (d3) { sx[k] += M.x3[i]; sy[k] += M.y3[i]; sz[k] += M.z3[i]; } else { sx[k] += M.x[i]; sy[k] += M.y[i]; } sn[k]++; } }
  return C.legend.filter(l => sn[l.k]).map(l => ({ ...l, x: sx[l.k] / sn[l.k], y: sy[l.k] / sn[l.k], z: sz[l.k] / sn[l.k] }));
}

async function showMap(opts = {}) {
  level = 'map'; setTab('map'); if (MV) MV.alive = false;
  $('#list').innerHTML = '<div class="lh">loading the map…</div>';
  $('#main').innerHTML = `<div id="mapwrap"><canvas id="mgl"></canvas><canvas id="mov"></canvas>
    <div class="mhead"><h2>Map of the clustering</h2><div class="sub" id="msub">loading…</div></div>
    <div class="mtools"></div><div class="mhint"></div>
    <div id="mcard"></div></div>`;
  try {
    const [d] = await Promise.all([MAP ? null : api('/api/map'), loadClusterInfo(), mapLoadLabels()]);
    if (d) MAP = prepMap(d);
  } catch (e) {
    if (level !== 'map') return;
    $('#list').innerHTML = '';
    $('#main').innerHTML = `<div class="empty"><h2>No map yet</h2><p>${esc(e.message.slice(0, 200))}</p><p class="small">Build it on the cluster with <code>bash slurm/submit_pipeline.sh map</code>, then restart the app.</p></div>`;
    return;
  }
  if (level !== 'map' || !$('#mapwrap')) return;
  const prev = MV;
  MV = { cx: 0, cy: 0, z: 1, by: opts.by || (prev && prev.by) || localStorage.getItem('mapBy') || 'l1', hl: new Set(), preview: null,
    pt: (prev && prev.pt) || 1, hover: -1, pin: -1, alive: true, filter: '', cam: { ...CAM0 }, spin: false,
    d3: MAP.has3 && (opts.d3 != null ? !!opts.d3 : prev ? !!prev.d3 : localStorage.getItem('map3d') === '1') };
  if (prev && !opts.by && !opts.cell) Object.assign(MV, { cx: prev.cx, cy: prev.cy, z: prev.z, cam: { ...prev.cam } });
  if (!BY[MV.by] || !hasBy(MV.by)) MV.by = 'l1';
  mapGL(); mapTools(); mapRecolour();
  if (opts.key != null) {
    const l = MV.C.legend.find(x => x.id === String(opts.key));
    if (l) { MV.hl.add(l.k); mapBuffers(); mapLegend(); mapZoomTo(l.k); } else toast(`${opts.key} has no cells on the map`);
  }
  if (opts.cell) {
    const i = MAP.index.get(opts.cell);
    if (i == null) toast('this cell is not on the map — the map shows a sample of cells');
    else { MV.cx = MAP.x[i]; MV.cy = MAP.y[i]; MV.z = 8; MV.pin = i;
      if (MV.d3) Object.assign(MV.cam, { tx: MAP.x3[i], ty: MAP.y3[i], tz: MAP.z3[i], dist: 0.45 });
      mapDirty(); setTimeout(() => mapCard(i, ...mapPtScreen(i), true), 50); }
  }
}

function mapTools() {   // top-right buttons and the hint line for the current mode
  const d3 = MV.d3, src = (MAP.meta && MAP.meta.sources) || {};
  $('.mtools').innerHTML = `${MAP.has3 ? `<div class="seg" title="2-D or 3-D UMAP of the same cells"><button class="${d3 ? '' : 'on'}" onclick="mapSet3D(false)">2D</button><button class="${d3 ? 'on' : ''}" onclick="mapSet3D(true)">3D</button></div>` : ''}
    ${d3 ? `<button class="${MV.spin ? 'on' : ''}" onclick="mapSpin(!MV.spin)" title="slowly turn the map (pauses while you hover a cell)">Spin</button>` : ''}
    <button onclick="mapFit()" title="show everything">Reset view</button><button onclick="mapPt(0.8)" title="smaller dots">−</button><button onclick="mapPt(1.25)" title="larger dots">+</button>`;
  $('.mhint').textContent = d3 ? 'drag to rotate · right-drag or shift-drag to pan · scroll to zoom · hover a dot to see the cell · click to pin · double-click to open it in its slide'
    : 'scroll to zoom · drag to pan · hover a dot to see the cell · click to pin · double-click to open it in its slide';
  $('#msub').textContent = `${fmtN(MAP.n)} cells · ${d3 ? '3-D ' : ''}UMAP of the batch-corrected UNI2-h embeddings · ${fmtN(src.bundle || 0)} cells from the review pages + ${fmtN((src.random || 0) + (src.floor || 0))} random cells`;
  MV.wrap.classList.toggle('d3', d3);
}
function mapSet3D(on) {
  if (!MAP.has3 || MV.d3 === on) return;
  MV.d3 = on; MV.spin = false; MV.hover = -1; MV.pj = null; localStorage.setItem('map3d', on ? '1' : '0');
  MV.cent = mapCentroids(MV.C); mapBuffers(); mapTools();
  if (MV.pin >= 0) mapCardMove(); else mapCardHide();
  if (on && MV.pin < 0) { MV.cam = { ...CAM0, yaw: CAM0.yaw - 1.1, pitch: 0.05, dist: CAM0.dist * 1.6 }; mapAnimate3({ ...CAM0 }, 1100); }
  mapDirty();
}
function mapSpin(on) {
  MV.spin = on && MV.d3; mapTools(); if (!MV.spin) return;
  let t0 = performance.now(); const me = MV;
  const step = t => { if (MV !== me || !MV.spin || !MV.alive || !MV.d3) return; const dt = Math.min(50, t - t0); t0 = t;
    if (MV.hover < 0 && !MV.down) { MV.cam.yaw += dt * 0.00016; if (MV.pin >= 0) mapCardMove(); mapDirty(); }
    requestAnimationFrame(step); };
  requestAnimationFrame(step);
}

function mapGL() {
  const wrap = $('#mapwrap'), cv = $('#mgl'), ov = $('#mov');
  const gl = cv.getContext('webgl', { antialias: true, alpha: false, depth: true, premultipliedAlpha: true, preserveDrawingBuffer: false });
  if (!gl) { $('#main').innerHTML = '<div class="empty"><p>This browser has no WebGL; the map needs it.</p></div>'; return; }
  const sh = (t, src) => { const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s); return s; };
  const prog = (vs, fs, names) => { const pr = gl.createProgram(); gl.attachShader(pr, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, fs));
    gl.bindAttribLocation(pr, 0, 'p'); gl.bindAttribLocation(pr, 1, 'c'); gl.linkProgram(pr);
    return { pr, u: Object.fromEntries(names.map(k => [k, gl.getUniformLocation(pr, k)])) }; };
  const P2 = prog(`attribute vec2 p; attribute vec4 c; uniform vec2 sc, of; uniform float sz; varying vec4 vc;
    void main(){ gl_Position = vec4(p * sc + of, 0., 1.); gl_PointSize = sz; vc = c; }`,
    `precision mediump float; varying vec4 vc;
    void main(){ float r = length(gl_PointCoord - .5) * 2.; if (r > 1.) discard; float a = vc.a * (1. - smoothstep(.5, 1., r)); gl_FragColor = vec4(vc.rgb * a, a); }`,
    ['sc', 'of', 'sz']);
  // 3-D: perspective points shaded as small spheres, fading into the background with depth
  const P3 = prog(`attribute vec3 p; attribute vec4 c; uniform mat4 mvp; uniform float sz, f0, f1; varying vec4 vc; varying float vf;
    void main(){ vec4 q = mvp * vec4(p, 1.); gl_Position = q; float w = max(q.w, .01);
      gl_PointSize = clamp(sz / w * (c.a < .5 ? .62 : 1.), 1.6, 42.); vc = c; vf = clamp((w - f0) / (f1 - f0), 0., 1.); }`,
    `precision mediump float; varying vec4 vc; varying float vf; uniform vec3 bg;
    void main(){ vec2 q = gl_PointCoord * 2. - 1.; float r2 = dot(q, q); if (r2 > 1.) discard;
      vec3 n = vec3(q.x, -q.y, sqrt(1. - r2)); float d = max(dot(n, normalize(vec3(-.45, .55, .7))), 0.);
      float s = pow(max(dot(n, normalize(vec3(-.18, .3, 1.))), 0.), 30.);
      vec3 col = vc.rgb * (.36 + .74 * d) + s * .3; col = mix(col, bg, vf * .8); gl_FragColor = vec4(col, 1.); }`,
    ['mvp', 'sz', 'f0', 'f1', 'bg']);
  const PL = prog(`attribute vec3 p; uniform mat4 mvp; uniform float f0, f1; varying float vf;
    void main(){ vec4 q = mvp * vec4(p, 1.); gl_Position = q; vf = clamp((q.w - f0) / (f1 - f0), 0., 1.); }`,
    `precision mediump float; uniform vec4 lc; varying float vf; void main(){ float a = lc.a * (1. - vf * .9); gl_FragColor = vec4(lc.rgb * a, a); }`,
    ['mvp', 'f0', 'f1', 'lc']);
  const grid = [], R = 1.3, st = 0.13, fy = MAP.has3 ? MAP.floor3 : -1;   // floor grid under the 3-D cloud
  for (let v = -R; v <= R + 1e-6; v += st) grid.push(v, fy, -R, v, fy, R, -R, fy, v, R, fy, v);
  const bg = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bg); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(grid), gl.STATIC_DRAW);
  Object.assign(MV, { gl, P2, P3, PL, cv, ov, wrap, bp: gl.createBuffer(), bc: gl.createBuffer(), bg, nGrid: grid.length / 3 });
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  const ro = new ResizeObserver(() => { if (!wrap.isConnected) return ro.disconnect(); mapSize(); }); ro.observe(wrap); mapSize();
  let down = null;
  wrap.addEventListener('contextmenu', e => { if (MV.d3) e.preventDefault(); });
  wrap.addEventListener('wheel', e => { e.preventDefault(); const r = wrap.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    const f = Math.exp(e.deltaY * (e.deltaMode ? 0.05 : 0.0016));
    if (MV.d3) {   // dolly towards the point under the cursor
      const c = MV.cam, { rt, up, f: fp } = mapCam(), d2 = Math.max(0.12, Math.min(12, c.dist * f)), k = (1 - d2 / c.dist) * c.dist / fp;
      const ox = (mx - MV.W / 2) * k, oy = -(my - MV.H / 2) * k;
      c.tx += rt[0] * ox + up[0] * oy; c.ty += rt[1] * ox + up[1] * oy; c.tz += rt[2] * ox + up[2] * oy; c.dist = d2;
    } else {
      const [ax, ay] = mapToData(mx, my); MV.z = Math.max(0.5, Math.min(600, MV.z / f));
      const [bx, by] = mapToData(mx, my); MV.cx += ax - bx; MV.cy += ay - by;
    }
    if (MV.pin >= 0) mapCardMove(); mapDirty(); }, { passive: false });
  wrap.addEventListener('pointerdown', e => { if (e.target.closest('#mcard, .mtools')) return;
    down = MV.down = { x: e.clientX, y: e.clientY, cx: MV.cx, cy: MV.cy, cam: { ...MV.cam }, pan: e.button === 2 || e.shiftKey, moved: false };
    wrap.setPointerCapture(e.pointerId); });
  wrap.addEventListener('pointermove', e => {
    if (e.target.closest && e.target.closest('#mcard')) return;
    const r = wrap.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    if (down) { const dx = e.clientX - down.x, dy = e.clientY - down.y;
      if (down.moved || Math.abs(dx) + Math.abs(dy) > 4) { down.moved = true; wrap.classList.add('drag');
        if (MV.d3) { const c = MV.cam, c0 = down.cam;
          if (down.pan) { const { rt, up, f } = mapCam(), k = c.dist / f;
            for (const [j, t] of [[0, 'tx'], [1, 'ty'], [2, 'tz']]) c[t] = c0[t] - rt[j] * dx * k + up[j] * dy * k; }
          else { c.yaw = c0.yaw - dx * 0.0065; c.pitch = Math.max(-1.45, Math.min(1.45, c0.pitch + dy * 0.0065)); }
          if (MV.hover >= 0) { MV.hover = -1; if (MV.pin < 0) mapCardHide(); }
        } else { const k = mapK(); MV.cx = down.cx - dx / k; MV.cy = down.cy + dy / k; }
        if (MV.pin >= 0) mapCardMove(); mapDirty(); return; } }
    const i = mapNearest(mx, my);
    if (i !== MV.hover) { MV.hover = i; mapDirty(); }
    if (MV.pin < 0) i >= 0 ? mapCard(i, mx, my, false) : mapCardHide();
  });
  wrap.addEventListener('pointerup', e => { if (!down) return; const was = down.moved; down = MV.down = null; wrap.classList.remove('drag');
    if (was || e.button === 2 || e.target.closest('#mcard, .mtools')) return;
    if (MV.hover >= 0 && MV.hover !== MV.pin) { MV.pin = MV.hover; mapCard(MV.pin, ...mapPtScreen(MV.pin), true); }
    else { MV.pin = -1; mapCardHide(); }
    mapDirty(); });
  wrap.addEventListener('dblclick', e => { if (e.target.closest('#mcard, .mtools')) return; const i = MV.hover >= 0 ? MV.hover : MV.pin; if (i >= 0) openCtx(MAP.ids[i]); });
  wrap.addEventListener('pointerleave', () => { MV.hover = -1; if (MV.pin < 0) mapCardHide(); mapDirty(); });
}
document.addEventListener('keydown', e => { if (e.key === 'Escape' && level === 'map' && MV && MV.pin >= 0 && $('#ctx').style.display !== 'block') { MV.pin = -1; mapCardHide(); mapDirty(); } });

function mapSize() {
  const r = MV.wrap.getBoundingClientRect(), dpr = window.devicePixelRatio || 1; MV.W = r.width; MV.H = r.height; MV.dpr = dpr;
  for (const c of [MV.cv, MV.ov]) { c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr); c.style.width = r.width + 'px'; c.style.height = r.height + 'px'; }
  mapDirty();
}
const mapK = () => 0.46 * Math.min(MV.W, MV.H) * MV.z;
const mapToScreen = (x, y) => { const k = mapK(); return [MV.W / 2 + (x - MV.cx) * k, MV.H / 2 - (y - MV.cy) * k]; };
const mapToData = (sx, sy) => { const k = mapK(); return [MV.cx + (sx - MV.W / 2) / k, MV.cy - (sy - MV.H / 2) / k]; };
const mapPtPx = () => Math.max(1.4, Math.min(16, 1.7 * MV.pt * Math.pow(MV.z, 0.45)));
function mapPt(f) { MV.pt = Math.max(0.3, Math.min(5, MV.pt * f)); mapDirty(); }
function mapFit() { if (MV.d3) { const y = MV.cam.yaw, t = CAM0.yaw + 2 * Math.PI * Math.round((y - CAM0.yaw) / (2 * Math.PI)); mapAnimate3({ ...CAM0, yaw: t }); } else mapAnimate(0, 0, 1); }

// ---- 3-D camera: orbit around (tx, ty, tz) at distance dist; yaw about the vertical axis, pitch up/down
function mapCam() {
  const c = MV.cam, cp = Math.cos(c.pitch), sp = Math.sin(c.pitch), fw = [-cp * Math.sin(c.yaw), -sp, -cp * Math.cos(c.yaw)];
  const eye = [c.tx - fw[0] * c.dist, c.ty - fw[1] * c.dist, c.tz - fw[2] * c.dist], rl = Math.hypot(fw[0], fw[2]) || 1e-9;
  const rt = [-fw[2] / rl, 0, fw[0] / rl], up = [rt[1] * fw[2] - rt[2] * fw[1], rt[2] * fw[0] - rt[0] * fw[2], rt[0] * fw[1] - rt[1] * fw[0]];
  return { eye, fw, rt, up, f: (MV.H / 2) / Math.tan(FOV3 / 2) };
}
function mapMVP() {   // column-major; clip.w is the depth along the view direction
  const { eye, fw, rt, up, f } = mapCam(), a = 2 * f / MV.W, b = 2 * f / MV.H, n = 0.02, fr = 40, A = (fr + n) / (fr - n), B = -2 * fr * n / (fr - n);
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2], r3 = [...fw, -dot(fw, eye)];
  const r0 = [a * rt[0], a * rt[1], a * rt[2], -a * dot(rt, eye)], r1 = [b * up[0], b * up[1], b * up[2], -b * dot(up, eye)], r2 = r3.map((v, j) => A * v + (j === 3 ? B : 0));
  const m = new Float32Array(16); for (let c = 0; c < 4; c++) { m[c * 4] = r0[c]; m[c * 4 + 1] = r1[c]; m[c * 4 + 2] = r2[c]; m[c * 4 + 3] = r3[c]; }
  return m;
}
const mapSz3 = () => 2.3 * MV.pt * Math.pow(CAM0.dist / MV.cam.dist, 0.45) * MV.cam.dist;   // px at depth 1 (size ∝ 1/depth)
const mapPx3 = w => Math.max(1.6, Math.min(42, mapSz3() * MV.dpr / Math.max(w, 0.01))) / MV.dpr;
function mapPtScreen(i) {   // screen position (and depth in 3-D) of point i
  if (!MV.d3) return mapToScreen(MAP.x[i], MAP.y[i]);
  const { eye, fw, rt, up, f } = mapCam(), d = [MAP.x3[i] - eye[0], MAP.y3[i] - eye[1], MAP.z3[i] - eye[2]];
  const w = d[0] * fw[0] + d[1] * fw[1] + d[2] * fw[2];
  if (w < 0.02) return [-1e4, -1e4, w];
  return [MV.W / 2 + (d[0] * rt[0] + d[1] * rt[1] + d[2] * rt[2]) / w * f, MV.H / 2 - (d[0] * up[0] + d[1] * up[1] + d[2] * up[2]) / w * f, w];
}
function mapProjectPt(x, y, z) { const { eye, fw, rt, up, f } = mapCam(), d = [x - eye[0], y - eye[1], z - eye[2]], w = d[0] * fw[0] + d[1] * fw[1] + d[2] * fw[2];
  return w < 0.02 ? null : [MV.W / 2 + (d[0] * rt[0] + d[1] * rt[1] + d[2] * rt[2]) / w * f, MV.H / 2 - (d[0] * up[0] + d[1] * up[1] + d[2] * up[2]) / w * f, w]; }
function mapProject() {   // every point on screen, binned in 24 px cells for hover lookups; cached per camera pose
  const c = MV.cam, key = [c.tx, c.ty, c.tz, c.yaw, c.pitch, c.dist, MV.W, MV.H].join();
  if (MV.pj && MV.pj.key === key) return MV.pj;
  const M = MAP, n = M.n, { eye, fw, rt, up, f } = mapCam(), B = 24, nx = Math.ceil(MV.W / B) + 1, ny = Math.ceil(MV.H / B) + 1;
  const sx = new Float32Array(n), sy = new Float32Array(n), sw = new Float32Array(n), bin = new Int32Array(n).fill(-1), cnt = new Int32Array(nx * ny + 1);
  for (let i = 0; i < n; i++) {
    const dx = M.x3[i] - eye[0], dy = M.y3[i] - eye[1], dz = M.z3[i] - eye[2], w = dx * fw[0] + dy * fw[1] + dz * fw[2];
    if (w < 0.02) continue;
    const x = MV.W / 2 + (dx * rt[0] + dy * rt[1] + dz * rt[2]) / w * f, y = MV.H / 2 - (dx * up[0] + dy * up[1] + dz * up[2]) / w * f;
    if (x < 0 || y < 0 || x >= MV.W || y >= MV.H) continue;
    sx[i] = x; sy[i] = y; sw[i] = w; bin[i] = Math.floor(y / B) * nx + Math.floor(x / B); cnt[bin[i] + 1]++;
  }
  for (let b = 0; b < nx * ny; b++) cnt[b + 1] += cnt[b];
  const fill = cnt.slice(), items = new Int32Array(cnt[nx * ny]); for (let i = 0; i < n; i++) if (bin[i] >= 0) items[fill[bin[i]]++] = i;
  return (MV.pj = { key, sx, sy, sw, start: cnt, items, B, nx, ny });
}
function mapAnimate3(to, T = 650) {
  const a = { ...MV.cam }, t0 = performance.now(), me = MV; MV.anim3 = t0;
  const step = t => { if (MV !== me || MV.anim3 !== t0) return; const f = Math.min(1, (t - t0) / T), e = f < 0.5 ? 4 * f * f * f : 1 - Math.pow(-2 * f + 2, 3) / 2;
    for (const k of ['tx', 'ty', 'tz', 'yaw', 'pitch']) if (to[k] != null) MV.cam[k] = a[k] + (to[k] - a[k]) * e;
    if (to.dist != null) MV.cam.dist = Math.exp(Math.log(a.dist) + (Math.log(to.dist) - Math.log(a.dist)) * e);
    if (MV.pin >= 0) mapCardMove(); mapDirty(); if (f < 1 && MV.alive) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}
function mapAnimate(cx, cy, z) {
  const a = { cx: MV.cx, cy: MV.cy, z: MV.z }, t0 = performance.now(), T = 450;
  const step = t => { const f = Math.min(1, (t - t0) / T), e = f < 0.5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
    MV.cx = a.cx + (cx - a.cx) * e; MV.cy = a.cy + (cy - a.cy) * e; MV.z = Math.exp(Math.log(a.z) + (Math.log(z) - Math.log(a.z)) * e);
    if (MV.pin >= 0) mapCardMove(); mapDirty(); if (f < 1 && MV.alive) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}
function mapZoomTo(k) {
  const q = (a, f) => a[Math.floor(f * (a.length - 1))];
  if (MV.d3) {
    const P = [[], [], []]; for (let i = 0; i < MAP.n; i++) if (MV.C.key[i] === k) { P[0].push(MAP.x3[i]); P[1].push(MAP.y3[i]); P[2].push(MAP.z3[i]); }
    if (!P[0].length) return; P.forEach(a => a.sort((u, v) => u - v));
    const lo = P.map(a => q(a, 0.03)), hi = P.map(a => q(a, 0.97)), ext = Math.max(0.05, ...hi.map((h, j) => h - lo[j]));
    mapAnimate3({ tx: (lo[0] + hi[0]) / 2, ty: (lo[1] + hi[1]) / 2, tz: (lo[2] + hi[2]) / 2, dist: Math.max(0.3, Math.min(6, 0.8 * ext / Math.tan(FOV3 / 2) + 0.15)) });
    return;
  }
  const xs = [], ys = []; for (let i = 0; i < MAP.n; i++) if (MV.C.key[i] === k) { xs.push(MAP.x[i]); ys.push(MAP.y[i]); }
  if (!xs.length) return; xs.sort((a, b) => a - b); ys.sort((a, b) => a - b);
  const x0 = q(xs, 0.02), x1 = q(xs, 0.98), y0 = q(ys, 0.02), y1 = q(ys, 0.98);
  const w = Math.max(0.02, x1 - x0), h = Math.max(0.02, y1 - y0), base = 0.46 * Math.min(MV.W, MV.H);
  mapAnimate((x0 + x1) / 2, (y0 + y1) / 2, Math.max(0.6, Math.min(60, Math.min(0.75 * MV.W / (w * base), 0.75 * MV.H / (h * base)))));
}

function mapRecolour() {
  localStorage.setItem('mapBy', MV.by); MV.C = mapColour(MV.by); MV.by = MV.C.by; MV.cent = mapCentroids(MV.C); MV.hl = new Set(); MV.preview = null;
  mapBuffers(); mapLegend();
}
function mapBuffers() {   // highlighted points are drawn last, larger; the rest are dimmed
  const { gl } = MV, C = MV.C, n = MAP.n, hl = new Set(MV.hl); if (MV.preview != null) hl.add(MV.preview);
  const d3 = MV.d3, D = d3 ? 3 : 2, on = hl.size > 0, pos = new Float32Array(n * D), col = new Uint8Array(n * 4); let j = 0;
  const put = (i, dim) => { if (d3) { pos[j * 3] = MAP.x3[i]; pos[j * 3 + 1] = MAP.y3[i]; pos[j * 3 + 2] = MAP.z3[i]; } else { pos[j * 2] = MAP.x[i]; pos[j * 2 + 1] = MAP.y[i]; }
    if (dim) { for (let c = 0; c < 3; c++) col[j * 4 + c] = C.col[i * 4 + c] * 0.3 + MAP_BG[c] * 0.7; col[j * 4 + 3] = 90; }
    else { for (let c = 0; c < 4; c++) col[j * 4 + c] = C.col[i * 4 + c]; if (on) col[j * 4 + 3] = 240; }
    j++; };
  for (const i of C.order) if (!on || !hl.has(C.key[i])) put(i, on);
  MV.nDim = j;
  if (on) for (const i of C.order) if (hl.has(C.key[i])) put(i, false);
  MV.hlSet = hl;
  gl.bindBuffer(gl.ARRAY_BUFFER, MV.bp); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, MV.bc); gl.bufferData(gl.ARRAY_BUFFER, col, gl.STATIC_DRAW);
  mapDirty();
}

function mapLegend() {
  const C = MV.C, cont = !!CONT[MV.by];
  const total = C.legend.reduce((a, l) => a + l.n, 0);
  $('#list').innerHTML = `<div class="lh"><div class="row"><b style="color:var(--fg)">${fmtN(MAP.n)}</b> cells on the map<span class="sp"></span><button id="mclr" class="ghost small" style="${MV.hl.size ? '' : 'display:none'}" onclick="MV.hl.clear(); mapBuffers(); mapLegend()">clear highlight</button></div>
    <div class="row" style="margin-top:6px">Colour by <select id="mby" onchange="MV.by=this.value; mapRecolour()">${Object.entries(BY).filter(([k]) => hasBy(k))
      .map(([k, v]) => `<option value="${k}" ${k === MV.by ? 'selected' : ''}>${v}</option>`).join('')}</select></div>
    ${cont ? `<div class="grad" style="background:linear-gradient(90deg, ${GRAD.map(([t, c]) => `${c} ${t * 100}%`).join(', ')})"></div><div class="row small" style="padding:0 14px"><span>low</span><span class="sp"></span><span>high (rank among map cells)</span></div>` : ''}
    ${C.legend.length > 14 ? `<input id="mflt" placeholder="filter…" style="width:100%; margin-top:8px" value="${esc(MV.filter)}" oninput="MV.filter=this.value; mapLegendItems()">` : ''}
    <div class="small" style="margin-top:6px">click to highlight · double-click to zoom to it</div></div><div id="mleg"></div>`;
  mapLegendItems(total);
}
function mapLegendItems() {
  const C = MV.C, f = (MV.filter || '').toLowerCase();
  const items = C.legend.filter(l => !f || `${l.name} ${l.sub || ''}`.toLowerCase().includes(f));
  $('#mleg').innerHTML = items.map(l => `<div class="lg ${MV.hl.has(l.k) ? 'on' : ''}" data-k="${l.k}" title="${esc(l.sub || '')}"><span class="sw" style="background:${l.color}"></span>
    <span class="nm"><b>${esc(l.name)}</b>${l.sub && C.by !== 'label' ? ` <span class="mut">${esc(l.sub)}</span>` : ''}</span><span class="sp"></span><span class="mut">${fmtS(l.n)}</span></div>`).join('')
    || `<div class="lh">${C.by === 'label' && !f ? 'No labels yet. Labelled cells and accepted clusters appear here as you review.' : 'nothing matches'}</div>`;
  $('#mleg').querySelectorAll('.lg').forEach(e => {
    const k = +e.dataset.k;
    e.onclick = () => { MV.hl.has(k) ? MV.hl.delete(k) : MV.hl.add(k); MV.preview = null; e.classList.toggle('on', MV.hl.has(k)); mapBuffers();
      $('#mclr').style.display = MV.hl.size ? '' : 'none'; };
    e.ondblclick = () => { MV.hl = new Set([k]); MV.preview = null; mapBuffers(); mapLegend(); mapZoomTo(k); };
    e.onmouseenter = () => { if (!MV.hl.has(k)) { MV.preview = k; mapBuffers(); } };
    e.onmouseleave = () => { if (MV.preview === k) { MV.preview = null; mapBuffers(); } };
  });
}

function mapNearest(mx, my) {
  if (!MAP || !MV.W) return -1;
  if (MV.d3) {   // the front-most point whose dot is under the cursor
    const P = mapProject(), hl = MV.hlSet && MV.hlSet.size ? MV.hlSet : null, B = P.B, R = 16;
    const bx0 = Math.max(0, Math.floor((mx - R) / B)), bx1 = Math.min(P.nx - 1, Math.floor((mx + R) / B));
    const by0 = Math.max(0, Math.floor((my - R) / B)), by1 = Math.min(P.ny - 1, Math.floor((my + R) / B));
    let best = -1, bw = Infinity;
    for (let by = by0; by <= by1; by++) for (let bx = bx0; bx <= bx1; bx++) { const c = by * P.nx + bx;
      for (let t = P.start[c]; t < P.start[c + 1]; t++) { const i = P.items[t]; if (hl && !hl.has(MV.C.key[i])) continue;
        const dx = P.sx[i] - mx, dy = P.sy[i] - my, rr = Math.max(5, mapPx3(P.sw[i]) / 2 + 2);
        if (dx * dx + dy * dy <= rr * rr && P.sw[i] < bw) { bw = P.sw[i]; best = i; } } }
    return best;
  }
  const [x, y] = mapToData(mx, my), k = mapK(), r = Math.max(6, mapPtPx()) / k, M = MAP, G = M.G, hl = MV.hlSet && MV.hlSet.size ? MV.hlSet : null;
  const gx0 = M.gi(x - r), gx1 = M.gi(x + r), gy0 = M.gi(y - r), gy1 = M.gi(y + r);
  let best = -1, bd = r * r;
  for (let gy = gy0; gy <= gy1; gy++) for (let gx = gx0; gx <= gx1; gx++) {
    const c = gy * G + gx;
    for (let t = M.gstart[c]; t < M.gstart[c + 1]; t++) { const i = M.gitems[t]; if (hl && !hl.has(MV.C.key[i])) continue;
      const dx = M.x[i] - x, dy = M.y[i] - y, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
  }
  return best;
}

let mapDirtyF = 0;
function mapDirty() { if (!mapDirtyF) mapDirtyF = requestAnimationFrame(() => { mapDirtyF = 0; if (MV && MV.alive && MV.wrap && MV.wrap.isConnected) mapDraw(); }); }
function mapDraw() {
  const { gl, dpr, W, H } = MV, d3 = MV.d3, bgc = MAP_BG.map(v => v / 255);
  gl.viewport(0, 0, MV.cv.width, MV.cv.height); gl.clearColor(bgc[0], bgc[1], bgc[2], 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.bindBuffer(gl.ARRAY_BUFFER, MV.bp); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, d3 ? 3 : 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, MV.bc); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, 0, 0);
  let ptPx = mapPtPx();
  if (d3) {
    const P = MV.P3, mvp = mapMVP(), f0 = MV.cam.dist - 0.9, f1 = MV.cam.dist + 1.7, sz = mapSz3() * dpr;
    gl.useProgram(P.pr); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.disable(gl.BLEND);
    gl.uniformMatrix4fv(P.u.mvp, false, mvp); gl.uniform1f(P.u.f0, f0); gl.uniform1f(P.u.f1, f1); gl.uniform3f(P.u.bg, ...bgc);
    gl.uniform1f(P.u.sz, sz); gl.drawArrays(gl.POINTS, 0, MV.nDim);
    if (MAP.n > MV.nDim) { gl.uniform1f(P.u.sz, sz * 1.35); gl.drawArrays(gl.POINTS, MV.nDim, MAP.n - MV.nDim); }
    const L = MV.PL; gl.useProgram(L.pr); gl.disableVertexAttribArray(1); gl.vertexAttrib4f(1, 0, 0, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, MV.bg); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.uniformMatrix4fv(L.u.mvp, false, mvp); gl.uniform1f(L.u.f0, f0); gl.uniform1f(L.u.f1, f1 + 0.8); gl.uniform4f(L.u.lc, 0.45, 0.62, 0.95, 0.16);
    gl.enable(gl.BLEND); gl.depthMask(false); gl.drawArrays(gl.LINES, 0, MV.nGrid); gl.depthMask(true); gl.disable(gl.DEPTH_TEST);
  } else {
    const P = MV.P2, k = mapK();
    gl.useProgram(P.pr); gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND);
    gl.uniform2f(P.u.sc, 2 * k / W, 2 * k / H); gl.uniform2f(P.u.of, -MV.cx * 2 * k / W, -MV.cy * 2 * k / H);
    const sz = ptPx * dpr;
    gl.uniform1f(P.u.sz, sz); gl.drawArrays(gl.POINTS, 0, MV.nDim);
    if (MAP.n > MV.nDim) { gl.uniform1f(P.u.sz, sz * 1.35); gl.drawArrays(gl.POINTS, MV.nDim, MAP.n - MV.nDim); }
  }
  const g = MV.ov.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const zoomed = d3 ? MV.cam.dist <= CAM0.dist / 1.7 : MV.z >= 1.7;
  const showL2 = MV.C.by === 'l2' && (zoomed || MV.hlSet.size);
  const big = MV.C.by === 'l1' || !!META[MV.C.by];
  if (big || showL2 || (MV.C.by === 'slide' && MV.hlSet.size)) {   // names at their densest spot
    g.textAlign = 'center'; g.lineJoin = 'round';
    for (const c of MV.cent) {
      if (MV.hlSet.size && !MV.hlSet.has(c.k)) continue;
      const p = d3 ? mapProjectPt(c.x, c.y, c.z) : mapToScreen(c.x, c.y); if (!p) continue;
      const [sx, sy] = p; if (sx < -80 || sy < -20 || sx > W + 80 || sy > H + 20) continue;
      g.font = `650 ${big ? 14 : 12}px -apple-system, sans-serif`; g.lineWidth = 4; g.strokeStyle = 'rgba(0,0,0,.75)'; g.fillStyle = '#fff';
      g.strokeText(c.id, sx, sy); g.fillText(c.id, sx, sy);
      if (c.sub && (big || (d3 ? MV.cam.dist <= CAM0.dist / 3 : MV.z >= 3) || MV.hlSet.size)) { g.font = '11px -apple-system, sans-serif'; g.fillStyle = '#d1d5db'; g.strokeText(c.sub, sx, sy + 14); g.fillText(c.sub, sx, sy + 14); }
    }
  }
  for (const [i, colr] of [[MV.hover, '#fff'], [MV.pin, '#22d3ee']]) {
    if (i < 0) continue; const [sx, sy, w] = mapPtScreen(i); if (d3 && !(w > 0.02)) continue;
    const rad = (d3 ? mapPx3(w) : ptPx) / 2 + 5;
    g.lineWidth = 2.5; g.strokeStyle = 'rgba(0,0,0,.6)'; g.beginPath(); g.arc(sx, sy, rad, 0, 7); g.stroke();
    g.lineWidth = 1.8; g.strokeStyle = colr; g.beginPath(); g.arc(sx, sy, rad, 0, 7); g.stroke();
  }
}

// ---- the card for one cell
let mapCtxT = null;
function mapCard(i, sx, sy, pinned) {
  const M = MAP, el = $('#mcard'); if (!el) return;
  const id = M.ids[i], l1 = M.l1s[M.l1c[i]], l2 = M.l2s[M.l2c[i]], c2 = (clusterInfo || {})[l2] || {}, c1 = (clusterInfo || {})[l1] || {};
  const e = encodeURIComponent(id), lab = MAPLAB.cells[id];
  const scan = ['scanner_id', 'scan_profile', 'scan_date'].map(k => metaOf(k, M.sc[i])).filter(Boolean).join(' · ');
  const score = (k, label) => { const v = M[k] && M[k][i]; if (v == null) return ''; const p = M.pct[k][i];
    return `<span>${label}</span><span>${k === 'area' ? `${fmtN(v)} µm²` : (+v).toFixed(2)}<span class="bar2"><i style="width:${(p * 100).toFixed(0)}%; background:${toHex(gradAt(p))}"></i></span> <span class="mut">${(p * 100).toFixed(p > 0.99 ? 1 : 0)}th pct</span></span>`; };
  const clab = c => c.label ? pill(c.status || 'flag', c.label) : c.name1 ? `<span class="mut" title="CONCH text-prompt suggestion, not validated">suggests ${esc(nm(c.name1))} ${pct(c.p1)}</span>` : '';
  if (MV.cardId !== id || MV.cardPin !== pinned) {
    MV.cardId = id; MV.cardPin = pinned;
    el.innerHTML = `<div class="ims"><figure><img src="/img/${e}.jpg"><figcaption>crop (96 µm)</figcaption></figure>
      <figure><img src="/img/${e}.jpg?view=fit"><figcaption>cell only, zoomed</figcaption></figure>
      <figure><img id="mctx" src="data:image/gif;base64,R0lGODlhAQABAAAAACw="><figcaption>150 µm around it</figcaption></figure></div>
      <div style="font-size:14px"><span class="sw" style="display:inline-block; width:10px; height:10px; border-radius:50%; background:${l1Color(l1)}; margin-right:6px"></span><b>${esc(l1)}</b> › <b>${esc(l2)}</b> ${clab(c2) || clab(c1)}</div>
      <div class="mut">${c2.size ? `fine cluster: ${fmtS(c2.size)} cells · ${c2.n_slides} slides` : ''}${c1.label || c1.name1 ? ` · broad ${esc(l1)}: ${esc(clusterName(l1))}` : ''}</div>
      ${c2.signature ? `<div class="mut small">${esc(sig(c2.signature, 3))}</div>` : ''}
      <div class="kv"><span>slide</span><span>${esc(M.slides[M.sc[i]])}${metaOf('slide_name', M.sc[i]) ? ` <span class="mut">${esc(metaOf('slide_name', M.sc[i]))}</span>` : ''}</span>
        ${scan ? `<span>scan</span><span class="mut">${esc(scan)}</span>` : ''}${score('atypia', 'atypia')}${score('rare', 'outlier')}${score('area', 'size')}
        ${lab ? `<span>your label</span><span><b>${esc(nm(lab))}</b></span>` : ''}${M.src ? `<span>on the map as</span><span class="mut">${esc(SRC_NAME[M.src[i]] || M.src[i])}</span>` : ''}</div>
      ${pinned ? `<div class="row" style="margin-top:10px"><button class="primary" onclick="openCtx('${esc(id)}')">Open in slide</button><button onclick="openCluster('${esc(l2)}')">Cluster ${esc(l2)}</button><button onclick="openSlide('${esc(M.slides[M.sc[i]])}')">Slide</button><span class="sp"></span><button class="ghost" onclick="MV.pin=-1; mapCardHide(); mapDirty()">✕</button></div>` : ''}`;
    clearTimeout(mapCtxT);
    mapCtxT = setTimeout(() => { const im = $('#mctx'); if (im && MV.cardId === id) im.src = `/api/cell/${e}/context.jpg?fov=150&px=264&o=poly`; }, pinned ? 0 : 280);
  }
  el.classList.toggle('pin', pinned); el.style.display = 'block'; MV.cardAt = i; mapCardPlace(sx, sy);
}
function mapCardPlace(sx, sy) {
  const el = $('#mcard'), w = el.offsetWidth, h = el.offsetHeight;
  let x = sx + 22, y = sy + 18; if (x + w > MV.W - 8) x = sx - w - 22; if (x < 8) x = 8; if (y + h > MV.H - 8) y = Math.max(8, MV.H - h - 8);
  el.style.left = x + 'px'; el.style.top = y + 'px';
}
function mapCardMove() { if (MV.pin >= 0 && $('#mcard')) mapCardPlace(...mapPtScreen(MV.pin)); }
function mapCardHide() { const el = $('#mcard'); if (el) { el.style.display = 'none'; el.classList.remove('pin'); } MV.cardId = null; clearTimeout(mapCtxT); }
