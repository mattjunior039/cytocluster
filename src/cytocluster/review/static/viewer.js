// Pan/zoom whole-slide viewer (OpenSeadragon over the app's Deep Zoom tiles) with the detection outlines of the
// cells in view. `blind` (held-out) hides cluster information: outlines are neutral and there is no hover/click.
const L1PAL = ['#4e9be6','#f28e2b','#e15759','#76c7c0','#59a14f','#edc948','#b07aa1','#ff9da7','#c08a3e','#8cd17d','#d37295','#17becf','#bcbd22','#9467bd','#c49c94','#7f7fff'];
const L1IDX = {};   // L1 id -> palette slot, in sorted order, so the 13 clusters get 13 distinct colours
function setL1Order(ids) {
  const cmp = (a, b) => String(a).localeCompare(String(b), undefined, {numeric: true});
  [...new Set([...Object.keys(L1IDX), ...ids.map(String)])].sort(cmp).forEach((id, k) => { L1IDX[id] = k; });
}
const l1Color = l1 => {
  const k = L1IDX[String(l1)];
  if (k !== undefined) return L1PAL[k % L1PAL.length];
  const n = parseInt(l1, 10);
  return L1PAL[(isNaN(n) ? [...String(l1)].reduce((a, c) => a + c.charCodeAt(0), 0) : n) % L1PAL.length];
};
const NICE_UM = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000];

class CellViewer {
  // info: {slide_uid, cx, cy, slide_w, slide_h, mpp, max_level}; opts: {blind, fovUm, onPick(id), describe(poly)}
  constructor(el, info, opts = {}) {
    this.el = el; this.info = info; this.opts = opts; this.focus = opts.focus || null;
    this.mode = opts.blind ? (localStorage.getItem('outlineBlind') || 'cell') : (localStorage.getItem('outline') || 'all');
    this.polys = new Map(); this.hover = null; this.abort = null; this.lastKey = '';
    const uid = encodeURIComponent(info.slide_uid);
    this.v = OpenSeadragon({
      element: el, showNavigationControl: false, showNavigator: true, navigatorPosition: 'BOTTOM_RIGHT', navigatorSizeRatio: 0.17,
      navigatorBackground: '#1f2430', animationTime: 0.5, blendTime: 0.15, maxZoomPixelRatio: 3, minZoomImageRatio: 0.6,
      visibilityRatio: 0.1, imageLoaderLimit: 8, timeout: 120000, preserveImageSizeOnResize: true,
      gestureSettingsMouse: { clickToZoom: false, dblClickToZoom: true },
      tileSources: { width: info.slide_w, height: info.slide_h, tileSize: 512, tileOverlap: 0, minLevel: 0, maxLevel: info.max_level,
        getTileUrl: (l, x, y) => `/api/slide/${uid}/tiles/${l}/${x}_${y}.jpg` },
    });
    this.ov = document.createElement('canvas'); this.ov.className = 'ovl';
    this.tip = document.createElement('div'); this.tip.className = 'tip';
    this.v.canvas.appendChild(this.ov); el.appendChild(this.tip);
    this.v.addHandler('open', () => { this.recentre(true); this.fetchFocus(); });
    this.v.addHandler('update-viewport', () => this.draw());
    this.v.addHandler('animation-finish', () => { this.fetchView(); this.onChange && this.onChange(); });
    this.v.addHandler('resize', () => this.draw());
    if (!opts.blind) {
      this.v.addHandler('canvas-click', e => { if (!e.quick) return; const p = this.pick(e.position); if (p && opts.onPick) { e.preventDefaultAction = true; opts.onPick(p.id); } });
      this.v.canvas.addEventListener('pointermove', e => this.onMove(e));
      this.v.canvas.addEventListener('pointerleave', () => { this.hover = null; this.tip.style.display = 'none'; this.draw(); });
    }
  }
  destroy() { if (this.abort) this.abort.abort(); this.v.destroy(); }
  get mpp() { return this.info.mpp || 0.25; }
  imgRect(um, cx = this.info.cx, cy = this.info.cy) { const w = um / this.mpp; return this.v.viewport.imageToViewportRectangle(cx - w / 2, cy - w / 2, w, w); }
  recentre(now = false) { this.v.viewport.fitBounds(this.imgRect(this.opts.fovUm || 150), now); }
  zoomBy(f) { this.v.viewport.zoomBy(f); this.v.viewport.applyConstraints(); }
  setMode(m) { this.mode = m; localStorage.setItem(this.opts.blind ? 'outlineBlind' : 'outline', m); this.lastKey = ''; this.fetchView(); this.draw(); }
  setFocus(info) {   // another cell on the same slide: keep the view
    this.focus = info.id; this.info = { ...this.info, cx: info.cx, cy: info.cy }; this.fetchFocus(); this.draw();
  }
  viewUm() { const b = this.v.viewport.viewportToImageRectangle(this.v.viewport.getBounds(true)); return b.width * this.mpp; }
  scale() {  // element px per image px, and the image origin in element px
    const vp = this.v.viewport, o = vp.imageToViewerElementCoordinates(new OpenSeadragon.Point(0, 0)),
      p = vp.imageToViewerElementCoordinates(new OpenSeadragon.Point(1000, 0));
    return { s: (p.x - o.x) / 1000, o };
  }
  add(cells) {
    for (const c of cells) {
      if (this.polys.has(c.id) || c.p.length < 6) continue;
      const path = new Path2D(); let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (let i = 0; i < c.p.length; i += 2) { const x = c.p[i], y = c.p[i + 1]; i ? path.lineTo(x, y) : path.moveTo(x, y);
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
      path.closePath(); this.polys.set(c.id, { ...c, path, box: [x0, y0, x1, y1] });
    }
    if (this.polys.size > 15000) { const keep = [...this.polys.entries()].slice(-8000); this.polys = new Map(keep); }
  }
  async fetchFocus() {
    if (!this.focus || this.polys.has(this.focus)) return;
    const u = `/api/slide/${encodeURIComponent(this.info.slide_uid)}/polygons?cell=${encodeURIComponent(this.focus)}&tol=0.5${this.opts.blind ? '&blind=1' : ''}`;
    try { const r = await (await fetch(u)).json(); this.add(r.cells || []); this.draw(); } catch (e) { /* outlines are optional */ }
  }
  async fetchView() {
    if (this.mode !== 'all' || this.viewUm() > 700) return;
    const vp = this.v.viewport, b = vp.viewportToImageRectangle(vp.getBounds(true)), m = 0.3;
    const x0 = b.x - b.width * m, y0 = b.y - b.height * m, x1 = b.x + b.width * (1 + m), y1 = b.y + b.height * (1 + m);
    const tol = Math.max(0.5, 0.6 / this.scale().s);
    const key = [x0, y0, x1, y1].map(v => Math.round(v / 200)).join(',') + ':' + Math.round(Math.log2(tol));
    if (key === this.lastKey) return; this.lastKey = key;
    if (this.abort) this.abort.abort(); this.abort = new AbortController();
    const u = `/api/slide/${encodeURIComponent(this.info.slide_uid)}/polygons?x0=${x0 | 0}&y0=${y0 | 0}&x1=${x1 | 0}&y1=${y1 | 0}&tol=${tol.toFixed(2)}${this.opts.blind ? '&blind=1' : ''}`;
    try { const r = await (await fetch(u, { signal: this.abort.signal })).json(); this.available = r.available !== false; this.add(r.cells || []); this.draw(); }
    catch (e) { /* aborted or unavailable */ }
  }
  toImage(px, py) { return this.v.viewport.viewerElementToImageCoordinates(new OpenSeadragon.Point(px, py)); }
  pick(pos) {
    const q = this.toImage(pos.x, pos.y), g = this.ov.getContext('2d'); let best = null, ba = Infinity;
    if (this.mode === 'off') return null;
    g.setTransform(1, 0, 0, 1, 0, 0);   // paths are in image px; test them untransformed
    for (const p of this.polys.values()) {
      const [x0, y0, x1, y1] = p.box;
      if (q.x < x0 || q.x > x1 || q.y < y0 || q.y > y1) continue;
      if (this.mode === 'cell' && p.id !== this.focus) continue;
      if (g.isPointInPath(p.path, q.x, q.y)) { const a = (x1 - x0) * (y1 - y0); if (a < ba) { ba = a; best = p; } }
    }
    return best;
  }
  onMove(e) {
    const r = this.el.getBoundingClientRect(), pos = { x: e.clientX - r.left, y: e.clientY - r.top };
    const p = this.pick(pos);
    if ((p && p.id) !== (this.hover && this.hover.id)) { this.hover = p; this.draw(); }
    if (p && this.opts.describe) {
      this.tip.innerHTML = this.opts.describe(p); this.tip.style.display = 'block';
      const tw = this.tip.offsetWidth; this.tip.style.left = Math.min(pos.x + 14, r.width - tw - 6) + 'px'; this.tip.style.top = (pos.y + 16) + 'px';
    } else this.tip.style.display = 'none';
    this.v.canvas.style.cursor = p ? 'pointer' : '';
  }
  draw() {
    const W = this.el.clientWidth, H = this.el.clientHeight, dpr = window.devicePixelRatio || 1, c = this.ov;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); c.style.width = W + 'px'; c.style.height = H + 'px'; }
    const g = c.getContext('2d'); g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, c.width, c.height);
    if (!this.v.world.getItemCount()) return;
    const { s, o } = this.scale(); g.setTransform(dpr * s, 0, 0, dpr * s, dpr * o.x, dpr * o.y);
    g.lineJoin = 'round';
    if (this.mode === 'all' && this.viewUm() <= 900) {
      g.lineWidth = 1.4 / s;
      for (const p of this.polys.values()) {
        if (p.id === this.focus) continue;
        g.strokeStyle = this.opts.blind || !p.l1 ? 'rgba(255,255,255,.75)' : l1Color(p.l1); g.globalAlpha = 0.9; g.stroke(p.path);
      }
      g.globalAlpha = 1;
    }
    if (this.hover && this.hover.id !== this.focus) { g.lineWidth = 3 / s; g.strokeStyle = '#fff'; g.stroke(this.hover.path); }
    const f = this.focus && this.polys.get(this.focus);
    if (f && this.mode !== 'off') { g.lineWidth = 6 / s; g.strokeStyle = 'rgba(0,0,0,.55)'; g.stroke(f.path); g.lineWidth = 2.6 / s; g.strokeStyle = '#22d3ee'; g.stroke(f.path); }
    else if (this.mode !== 'off' && this.info.cx != null) {   // no outline (yet): ring the cell centre
      g.lineWidth = 2.5 / s; g.strokeStyle = '#22d3ee'; g.beginPath(); g.arc(this.info.cx, this.info.cy, 14 / this.mpp, 0, 7); g.stroke();
    }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);   // scale bar
    const umPerPx = this.mpp / s, um = NICE_UM.find(u => u / umPerPx >= 70) || NICE_UM[NICE_UM.length - 1], w = um / umPerPx;
    g.fillStyle = 'rgba(17,24,39,.72)'; g.fillRect(10, H - 34, w + 16, 24);
    g.fillStyle = '#fff'; g.fillRect(18, H - 18, w, 3);
    g.font = '11px -apple-system, sans-serif'; g.fillText(um >= 1000 ? `${um / 1000} mm` : `${um} µm`, 18, H - 22);
  }
}
