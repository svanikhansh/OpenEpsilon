/* OpenEpsilon site: one script for all pages. Each block runs only if its element is on the page. */
{
const { P, D } = window.OE_DATA;
const own = D.own, pub = D.pub, tilt = D.tilt, N = own.length;
const q = id => document.getElementById(id);
const FX = window.Motion && !matchMedia('(prefers-reduced-motion: reduce)').matches ? window.Motion : null;
const EASE = [0.22, 1, 0.36, 1];
const T = Math.PI / 4, fold = t => Math.abs(((t + T) % (2 * T) + 2 * T) % (2 * T) - T);
const sc = (L, n) => L / Math.sqrt(n) - 1, grid = n => Math.ceil(Math.sqrt(n)), fx = (v, d) => v.toFixed(d);
const STOPS = [[34, 49, 74], [65, 90, 119], [119, 141, 169], [224, 225, 221]];
const ramp = v => { v = Math.max(0, Math.min(1, v)) * (STOPS.length - 1); const i = Math.min(STOPS.length - 2, Math.floor(v)), f = v - i, a = STOPS[i], b = STOPS[i + 1]; return `rgb(${a.map((x, k) => Math.round(x + (b[k] - x) * f)).join(',')})`; };
const tipAt = (tip, host, x, y, html) => { tip.innerHTML = html; tip.style.opacity = 1; const w = tip.offsetWidth; tip.style.left = Math.max(4, Math.min(host.clientWidth - w - 4, x + 14)) + 'px'; tip.style.top = Math.max(4, y - tip.offsetHeight - 12) + 'px'; };
const tipOff = tip => { tip.style.opacity = 0; };
const rel = (el, host) => { const a = el.getBoundingClientRect(), b = host.getBoundingClientRect(); return [a.left - b.left + a.width / 2, a.top - b.top]; };

/* totals */
let tOwn = 0, tPub = 0, tGrid = 0, match = 0, ntilt = 0;
for (let n = 1; n <= N; n++) { tOwn += sc(own[n - 1], n); tPub += sc(pub[n - 1], n); tGrid += sc(grid(n), n); if (Math.abs(own[n - 1] - pub[n - 1]) < 1e-6) match++; if (tilt[n - 1]) ntilt++; }
document.querySelectorAll('[data-stat]').forEach(e => {
  const k = e.dataset.stat, first = (window.OE_STAGES || [])[1], v = { total: tOwn, below: tGrid - tOwn, gap: tOwn - tPub, match, tilted: ntilt, best: tPub, drop: first ? first[1] - tOwn : 0 }[k];
  const d = +(e.dataset.d || 0); e.dataset.v = v; e.dataset.dd = d; e.textContent = fx(v, d);
});

/* packings drawn as SVG */
const sizes = Object.keys(P).map(Number);
const shapes = (n, pad, W) => P[n].map(([x, y, t]) => {
  const c = Math.cos(t) / 2, s = Math.sin(t) / 2, a = fold(t);
  const pts = [[c - s, s + c], [-c - s, -s + c], [-c + s, -s - c], [c + s, s - c]].map(([u, v]) => fx(x + u + pad, 3) + ',' + fx(W - pad - (y + v), 3)).join(' ');
  return a > 1e-3 ? `<polygon class="t" fill="${ramp(0.55 + 0.45 * a / T)}" points="${pts}"/>` : `<polygon class="u" points="${pts}"/>`;
}).join('');
const Wof = (n, pad) => Math.max(own[n - 1], grid(n)) + 2 * pad;

/* viewer (overview and packings page) */
const plate = q('plate');
let cur = +(plate?.dataset.start || 128);
const show = (n, anim = true) => {
  if (!plate) return;
  cur = n;
  const L = own[n - 1], g = grid(n), pad = 0.35, W = Wof(n, pad);
  plate.setAttribute('viewBox', `0 0 ${fx(W, 3)} ${fx(W, 3)}`);
  plate.innerHTML = `<rect class="gbox" x="${pad}" y="${fx(W - pad - g, 3)}" width="${g}" height="${g}"/><rect class="obox" x="${pad}" y="${fx(W - pad - L, 3)}" width="${fx(L, 4)}" height="${fx(L, 4)}"/>` + shapes(n, pad, W);
  const r = q('readout');
  if (r) r.innerHTML = `<span>n <b>${n}</b></span><span>side <b>${fx(L, 4)}</b></span><span>grid <b>${g}</b></span><span>tilted <b>${tilt[n - 1]}</b></span><span>score <b>${fx(sc(L, n), 4)}</b></span>`;
  const f = q('facts');
  if (f) f.innerHTML = [[fx(L, 4), 'our side'], [g, 'grid side it beats'], [`${tilt[n - 1]} of ${n}`, 'squares tilted'], [fx(sc(L, n), 4), 'score for this size'], [Math.abs(L - pub[n - 1]) < 1e-6 ? 'matched' : '+' + fx(L - pub[n - 1], 4), 'against the best published side']]
    .map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join('');
  for (const id of ['chips', 'gal']) { const h = q(id); if (h) for (const b of h.children) b.setAttribute('aria-pressed', String(+b.dataset.n === n)); }
  if (FX && anim) FX.animate(plate.querySelectorAll('polygon'), { opacity: [0, 1], scale: [0.4, 1] }, { delay: FX.stagger(Math.min(0.012, 0.7 / n)), type: 'spring', stiffness: 320, damping: 22 });
};
if (q('chips')) {
  q('chips').innerHTML = sizes.map(n => `<button type="button" data-n="${n}" aria-pressed="false">${n}</button>`).join('');
  q('chips').addEventListener('click', e => { const b = e.target.closest('button'); if (b) show(+b.dataset.n); });
  q('chips').addEventListener('keydown', e => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    const i = sizes.indexOf(cur) + (e.key === 'ArrowRight' ? 1 : -1);
    if (i < 0 || i >= sizes.length) return;
    e.preventDefault(); show(sizes[i]); q('chips').children[i].focus();
  });
}
if (plate) { const h = location.hash.match(/^#n(\d+)$/); show(h && P[+h[1]] ? +h[1] : cur, false); }

/* gallery */
if (q('gal')) {
  q('gal').innerHTML = sizes.map(n => `<button type="button" data-n="${n}" aria-pressed="false" aria-label="Open n = ${n} in the viewer"><svg viewBox="0 0 ${fx(Wof(n, 0.25), 3)} ${fx(Wof(n, 0.25), 3)}">${shapes(n, 0.25, Wof(n, 0.25))}</svg><span><b>${n}</b> side ${fx(own[n - 1], 3)}</span></button>`).join('');
  q('gal').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; show(+b.dataset.n); q('viewer').scrollIntoView({ behavior: FX ? 'smooth' : 'auto' }); });
}

/* score map heatmap */
const METRICS = [
  ['score', 'Our score', n => sc(own[n - 1], n), 0, 0.2, 2],
  ['gap', 'Gap to best', n => sc(own[n - 1], n) - sc(pub[n - 1], n), 0, 0.012, 3],
  ['save', 'Saving over grid', n => (grid(n) - own[n - 1]) / Math.sqrt(n), 0, 0.12, 2],
  ['tilt', 'Tilted share', n => tilt[n - 1] / n, 0, 1, 0],
];
const heat = q('heat');
if (heat) {
  let metric = METRICS[0];
  const K = Math.floor(Math.sqrt(N)), C = 2 * K + 1, htip = q('htip');
  const col = n => { const [, , f, lo, hi] = metric; return ramp(Math.sqrt(Math.max(0, (f(n) - lo) / (hi - lo)))); };
  const label = () => { const [k, , , lo, hi, d] = metric; q('smin').textContent = k === 'tilt' ? '0%' : fx(lo, d); q('smax').textContent = k === 'tilt' ? '100%' : '≥ ' + fx(hi, d); };
  const draw = () => {
    const w = heat.clientWidth, lab = 34, cw = (w - lab) / C, ch = Math.max(5, Math.min(cw, 18)), h = K * ch + 22, g = Math.max(0.6, Math.min(1.5, cw * 0.08));
    heat.setAttribute('viewBox', `0 0 ${w} ${h}`); heat.style.height = h + 'px';
    let s = '';
    for (let n = 1; n <= N; n++) { const k = Math.floor(Math.sqrt(n)), j = n - k * k; s += `<rect class="cell" data-n="${n}" x="${fx(lab + j * cw + g / 2, 2)}" y="${fx((k - 1) * ch + g / 2, 2)}" width="${fx(cw - g, 2)}" height="${fx(ch - g, 2)}" rx="${fx(Math.min(3, cw / 5), 1)}" fill="${col(n)}"/>`; }
    for (const k of [1, 5, 10, 15, 20, 25, 30]) s += `<text x="${lab - 8}" y="${fx((k - 0.5) * ch + 4, 1)}" text-anchor="end" font-size="11" fill="var(--dim)">${k * k}</text>`;
    s += `<text x="${lab}" y="${h - 4}" font-size="11" fill="var(--dim)">offset from k² →</text>`;
    heat.innerHTML = s; label();
  };
  q('metric').innerHTML = METRICS.map((m, i) => `<button type="button" data-i="${i}" aria-pressed="${i === 0}">${m[1]}</button>`).join('');
  q('metric').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    metric = METRICS[+b.dataset.i];
    for (const x of q('metric').children) x.setAttribute('aria-pressed', String(x === b));
    heat.querySelectorAll('rect').forEach(r => r.setAttribute('fill', col(+r.dataset.n))); label();
    if (FX) FX.animate(heat.querySelectorAll('rect'), { opacity: [0.25, 1] }, { duration: 0.5, delay: FX.stagger(0.0008) });
  });
  const heatRO = new ResizeObserver(draw); heatRO.observe(heat);
  const hov = e => { const r = e.target.closest('rect'); if (!r) return tipOff(htip); const n = +r.dataset.n, [x, y] = rel(r, heat.parentElement);
    tipAt(htip, heat.parentElement, x, y, `<b>n = ${n}</b><br>ours ${fx(own[n - 1], 4)}, best ${fx(pub[n - 1], 4)}, grid ${grid(n)}<br>score ${fx(sc(own[n - 1], n), 4)}, tilted ${tilt[n - 1]}`); };
  heat.addEventListener('pointermove', hov); heat.addEventListener('pointerdown', hov); heat.addEventListener('pointerleave', () => tipOff(htip));
}

/* angle heatmap */
const ang = q('ang');
if (ang) {
  const A = D.ang, atip = q('atip');
  let peak = 1, pv = 0; for (let b = 1; b <= 45; b++) { const v = A.reduce((s, r) => s + r[b], 0); if (v > pv) { pv = v; peak = b; } }
  const share = 1 - A.reduce((s, r) => s + r[0], 0) / A.length;
  if (q('angsub')) q('angsub').textContent = `${fx(share * 100, 0)}% of all squares are tilted. The brightest column, near ${peak}°, is the most common tilt.`;
  const amax = Math.max(...A.flatMap(r => r.slice(1)));
  const draw = () => {
    const w = ang.clientWidth, lab = 70, bar = Math.min(120, w * 0.16), gap = 14, cw = (w - lab - bar - gap) / 45, ch = Math.max(12, Math.min(22, cw * 1.1)), h = 20 * ch + 26;
    ang.setAttribute('viewBox', `0 0 ${w} ${h}`); ang.style.height = h + 'px';
    let s = '';
    A.forEach((r, i) => {
      for (let b = 1; b <= 45; b++) s += `<rect class="cell" data-i="${i}" data-b="${b}" x="${fx(lab + (b - 1) * cw + 0.6, 2)}" y="${fx(i * ch + 0.6, 2)}" width="${fx(cw - 1.2, 2)}" height="${fx(ch - 1.2, 2)}" rx="2" fill="${ramp(Math.sqrt(r[b] / amax))}"/>`;
      s += `<rect data-i="${i}" data-b="0" x="${fx(w - bar, 2)}" y="${fx(i * ch + 2, 2)}" width="${fx(bar * r[0], 2)}" height="${fx(ch - 4, 2)}" rx="3" fill="var(--fill)"/>`;
      if (i % 2 === 0) s += `<text x="${lab - 8}" y="${fx(i * ch + ch / 2 + 4, 1)}" text-anchor="end" font-size="11" fill="var(--dim)">n ${i * 50 + 1}</text>`;
    });
    for (const b of [1, 10, 20, 30, 45]) s += `<text x="${fx(lab + (b - 0.5) * cw, 1)}" y="${h - 6}" text-anchor="middle" font-size="11" fill="var(--dim)">${b}°</text>`;
    s += `<text x="${w - bar}" y="${h - 6}" font-size="11" fill="var(--dim)">upright</text>`;
    ang.innerHTML = s;
  };
  const angRO = new ResizeObserver(draw); angRO.observe(ang);
  const hov = e => { const r = e.target.closest('rect'); if (!r) return tipOff(atip); const i = +r.dataset.i, b = +r.dataset.b, [x, y] = rel(r, ang.parentElement);
    tipAt(atip, ang.parentElement, x, y, b ? `<b>${b - 1}° to ${b}°</b><br>n ${i * 50 + 1} to ${i * 50 + 50}<br>${fx(A[i][b] * 100, 2)}% of squares` : `<b>Upright</b><br>n ${i * 50 + 1} to ${i * 50 + 50}<br>${fx(A[i][0] * 100, 1)}% of squares`); };
  ang.addEventListener('pointermove', hov); ang.addEventListener('pointerdown', hov); ang.addEventListener('pointerleave', () => tipOff(atip));
}

/* sawtooth */
const saw = q('saw');
if (saw) {
  const tip = q('stip'), YMAX = 0.25; let geo = null;
  const draw = () => {
    const w = saw.clientWidth, h = saw.clientHeight, l = 40, r = 22, t = 10, b = 26;
    const X = n => l + (n - 1) / (N - 1) * (w - l - r), Y = v => t + (1 - Math.min(v, YMAX * 1.04) / YMAX) * (h - t - b);
    geo = { X, l, r, w };
    const line = f => { let d = ''; for (let n = 1; n <= N; n++) d += (n === 1 ? 'M' : 'L') + fx(X(n), 1) + ' ' + fx(Y(f(n)), 1); return d; };
    const area = line(n => sc(own[n - 1], n)) + `L${fx(X(N), 1)} ${fx(Y(0), 1)}L${fx(X(1), 1)} ${fx(Y(0), 1)}Z`;
    const ticks = [0, 0.05, 0.1, 0.15, 0.2, 0.25].map(v => `<line x1="${l}" x2="${w - r}" y1="${fx(Y(v), 1)}" y2="${fx(Y(v), 1)}" stroke="var(--rule)"/><text x="${l - 6}" y="${fx(Y(v) + 4, 1)}" text-anchor="end" font-size="11" fill="var(--dim)">${v}</text>`).join('');
    const xt = [1, 200, 400, 600, 800, 1000].map(n => `<text x="${fx(X(n), 1)}" y="${h - 6}" text-anchor="middle" font-size="11" fill="var(--dim)">${n}</text>`).join('');
    saw.setAttribute('viewBox', `0 0 ${w} ${h}`);
    saw.innerHTML = `<defs><linearGradient id="ag" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#778da9" stop-opacity=".45"/><stop offset="1" stop-color="#778da9" stop-opacity="0"/></linearGradient></defs>` + ticks + xt +
      `<path d="${area}" fill="url(#ag)" class="area"/><path d="${line(n => sc(grid(n), n))}" fill="none" stroke="var(--grid)" stroke-width="1"/>` +
      `<path d="${line(n => sc(pub[n - 1], n))}" fill="none" stroke="var(--pub)" stroke-width="1" opacity=".7"/><path d="${line(n => sc(own[n - 1], n))}" fill="none" stroke="var(--own)" stroke-width="1.8"/>` +
      `<line id="cur" y1="${t}" y2="${h - b}" stroke="var(--ink)" stroke-width="1" opacity="0"/>`;
  };
  const sawRO = new ResizeObserver(draw); sawRO.observe(saw);
  const hov = e => { if (!geo) return; const rc = saw.getBoundingClientRect(), n = Math.min(N, Math.max(1, Math.round(1 + (e.clientX - rc.left - geo.l) / (geo.w - geo.l - geo.r) * (N - 1))));
    const c = saw.querySelector('#cur'); c.setAttribute('x1', geo.X(n)); c.setAttribute('x2', geo.X(n)); c.setAttribute('opacity', '.5');
    tipAt(tip, saw.parentElement, geo.X(n) + saw.offsetLeft, 70, `<b>n = ${n}</b><br>ours ${fx(sc(own[n - 1], n), 4)}<br>best ${fx(sc(pub[n - 1], n), 4)}<br>grid ${fx(sc(grid(n), n), 4)}`); };
  saw.addEventListener('pointermove', hov); saw.addEventListener('pointerdown', hov);
  saw.addEventListener('pointerleave', () => { tipOff(tip); const c = saw.querySelector('#cur'); if (c) c.setAttribute('opacity', '0'); });
}

/* descent curve: stages, last one is live */
const STAGES = window.OE_STAGES || [];
const curve = q('curve');
if (curve) {
  const S = STAGES.map(s => s.slice()).concat([['Today', tOwn, 'live'], ['Best published', tPub, 'ref']]);
  const ctip = q('ctip');
  const draw = () => {
    const w = curve.clientWidth, h = curve.clientHeight, l = 16, r = 16, t = 40, b = 40, lo = 21.6, hi = 29.4;
    const X = i => l + 34 + i / (S.length - 1) * (w - l - r - 68), Y = v => t + (1 - (Math.log(v - lo + 0.3) - Math.log(0.3)) / (Math.log(hi - lo + 0.3) - Math.log(0.3))) * (h - t - b);
    const pts = S.map(([, v], i) => [X(i), Y(v)]), k = S.length - 2;
    const d = pts.slice(0, k + 1).map((p, i) => (i ? 'L' : 'M') + fx(p[0], 1) + ' ' + fx(p[1], 1)).join('');
    curve.setAttribute('viewBox', `0 0 ${w} ${h}`);
    let s = `<defs><linearGradient id="cg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#e0e1dd" stop-opacity=".22"/><stop offset="1" stop-color="#e0e1dd" stop-opacity="0"/></linearGradient></defs>`;
    s += `<line x1="${l}" x2="${w - r}" y1="${h - b}" y2="${h - b}" stroke="var(--rule)"/><path d="${d}L${fx(pts[k][0], 1)} ${h - b}L${fx(pts[0][0], 1)} ${h - b}Z" fill="url(#cg)"/>`;
    s += `<path class="cl" d="${d}" fill="none" stroke="var(--own)" stroke-width="2.5" stroke-linejoin="round"/><path d="M${fx(pts[k][0], 1)} ${fx(pts[k][1], 1)}L${fx(pts[k + 1][0], 1)} ${fx(pts[k + 1][1], 1)}" stroke="var(--dim)" stroke-width="1.5" stroke-dasharray="5 5" fill="none"/>`;
    const small = w < 760;
    pts.forEach(([x, y], i) => {
      const ref = i === k + 1, now = i === k;
      s += `<circle class="dot" data-i="${i}" cx="${fx(x, 1)}" cy="${fx(y, 1)}" r="${now ? 9 : 6}" fill="${ref ? '#1b263b' : now ? '#e0e1dd' : '#778da9'}" stroke="${ref ? 'var(--dim)' : '#1b263b'}" stroke-width="2"/><circle data-i="${i}" cx="${fx(x, 1)}" cy="${fx(y, 1)}" r="22" fill="transparent"/>`;
      if (!small || now || i === 0 || ref) s += `<text x="${fx(x, 1)}" y="${fx(y - 18, 1)}" text-anchor="middle" font-size="${small ? 11 : 13}" font-weight="500" fill="var(--ink)">${fx(S[i][1], small ? 2 : 3)}</text>`;
      const tiny = w < 520; if (tiny ? (i === 0 || now || ref) : (!small || i % 2 === 0 || now)) s += `<text x="${fx(x, 1)}" y="${h - b + 24}" text-anchor="${tiny && i === 0 ? 'start' : 'middle'}" font-size="12" fill="var(--dim)">${tiny && ref ? 'Best' : tiny && i === 0 ? 'Grid' : S[i][0]}</text>`;
    });
    curve.innerHTML = s;
  };
  const curveRO = new ResizeObserver(draw); curveRO.observe(curve);
  curve.addEventListener('pointermove', e => { const c = e.target.closest('circle'); if (!c) return tipOff(ctip); const i = +c.dataset.i, [x, y] = rel(c, curve.parentElement);
    tipAt(ctip, curve.parentElement, x, y, `<b>${S[i][0]}</b><br>total ${fx(S[i][1], 4)}${S[i][2] && S[i][2] !== 'live' && S[i][2] !== 'ref' ? `<br>${S[i][2]}` : ''}${i && S[i][2] !== 'ref' ? `<br>${fx(S[i - 1][1] - S[i][1], 4)} lower than before` : ''}`); });
  curve.addEventListener('pointerleave', () => tipOff(ctip));
}

/* overview cards: live mini previews */
const mini = q('mini-heat');
if (mini) {
  let s = ''; const K = 31, cw = 160 / 63, ch = 100 / 31;
  for (let n = 1; n <= N; n++) { const k = Math.floor(Math.sqrt(n)), j = n - k * k; s += `<rect x="${fx(j * cw, 2)}" y="${fx((k - 1) * ch, 2)}" width="${fx(cw * 0.86, 2)}" height="${fx(ch * 0.86, 2)}" fill="${ramp(Math.sqrt(Math.min(1, sc(own[n - 1], n) / 0.2)))}"/>`; }
  mini.innerHTML = `<g transform="translate(20 0) scale(1)">${s}</g>`;
}
const miniP = q('mini-pack');
if (miniP) { const n = 85, W = Wof(n, 0.3); miniP.setAttribute('viewBox', `${-W * 0.3} 0 ${W * 1.6} ${W}`); miniP.innerHTML = shapes(n, 0.3, W); }

/* mechanisms: impact bubbles and tiles */
const MECH = window.OE_MECH || [];
const bub = q('bubbles');
if (bub) {
  const btip = q('btip'), pts = MECH.filter(m => m.sizes > 0 && m.gain > 0);
  const draw = () => {
    const w = bub.clientWidth, h = bub.clientHeight, l = 54, r = 24, t = 20, b = 44;
    const X = v => l + Math.log10(v / 0.8) / Math.log10(800 / 0.8) * (w - l - r), Y = v => t + (1 - Math.log10(v / 1e-4) / Math.log10(1 / 1e-4)) * (h - t - b);
    let s = '';
    for (const v of [1, 10, 100]) s += `<line x1="${fx(X(v), 1)}" x2="${fx(X(v), 1)}" y1="${t}" y2="${h - b}" stroke="var(--rule)"/><text x="${fx(X(v), 1)}" y="${h - b + 18}" text-anchor="middle" font-size="11" fill="var(--dim)">${v}</text>`;
    for (const v of [1e-4, 1e-3, 1e-2, 1e-1, 1]) s += `<line x1="${l}" x2="${w - r}" y1="${fx(Y(v), 1)}" y2="${fx(Y(v), 1)}" stroke="var(--rule)"/><text x="${l - 8}" y="${fx(Y(v) + 4, 1)}" text-anchor="end" font-size="11" fill="var(--dim)">${v >= 0.01 ? v : v.toExponential(0)}</text>`;
    s += `<text x="${w - r}" y="${h - 6}" text-anchor="end" font-size="11" fill="var(--dim)">sizes improved →</text><text x="${l}" y="${t - 6}" font-size="11" fill="var(--dim)">score gained ↑</text>`;
    const boxes = [];
    pts.map((m, i) => [m, i]).sort((a, b) => Y(a[0].gain) - Y(b[0].gain)).forEach(([m, i]) => {
      const x = X(m.sizes), y = Y(m.gain), rr = 7 + 6 * Math.sqrt(Math.log10(1 + m.sizes)), tw = m.name.length * 6.6;
      s += `<circle class="dot" data-i="${i}" cx="${fx(x, 1)}" cy="${fx(y, 1)}" r="${fx(rr, 1)}" fill="${m.status === 'win' ? '#e0e1dd' : '#778da9'}" stroke="#1b263b" stroke-width="2"/>`;
      const left = x + rr + 8 + tw > w - r, x0 = left ? x - rr - 8 - tw : x + rr + 8;
      let ly = y + 4;
      for (const dy of [0, 15, -15, 30, -30]) { const yy = y + 4 + dy; if (!boxes.some(b => x0 < b[2] && x0 + tw > b[0] && Math.abs(yy - b[1]) < 14)) { ly = yy; break; } }
      boxes.push([x0, ly, x0 + tw]);
      s += `<text x="${fx(left ? x - rr - 8 : x + rr + 8, 1)}" y="${fx(ly, 1)}" text-anchor="${left ? 'end' : 'start'}" font-size="12" fill="var(--ink)">${m.name}</text>`;
    });
    bub.setAttribute('viewBox', `0 0 ${w} ${h}`); bub.innerHTML = s;
  };
  const bubRO = new ResizeObserver(draw); bubRO.observe(bub);
  bub.addEventListener('pointermove', e => { const c = e.target.closest('circle'); if (!c) return tipOff(btip); const m = pts[+c.dataset.i], [x, y] = rel(c, bub.parentElement);
    tipAt(btip, bub.parentElement, x, y, `<b>${m.name}</b><br>${m.sizes} sizes, ${m.gain >= 0.01 ? fx(m.gain, 3) : m.gain.toExponential(1)} score<br>${m.note}`); });
  bub.addEventListener('pointerleave', () => tipOff(btip));
}
const fg = v => v >= 0.01 ? fx(v, 3) : v > 0 ? v.toExponential(1) : '–';
const mt = q('mechtable');
if (mt) {
  const lab = { win: 'Worked', part: 'Small gains', build: 'Building', dry: 'Dry' }, gmax = Math.max(...MECH.map(m => m.gain));
  mt.tBodies[0].innerHTML = MECH.map(m => `<tr><td><b>${m.name}</b></td><td class="wrap">${m.credit}</td><td><span class="pill ${m.status}">${lab[m.status]}</span></td><td class="r">${m.sizes || '–'}</td><td class="r">${fg(m.gain)}</td><td class="barcell">${m.gain ? `<span class="bar ${m.status === 'win' ? '' : 'part'}" style="width:${fx(100 * Math.sqrt(m.gain / gmax), 1)}%"></span>` : ''}</td></tr>`).join('');
}
const gt = q('gaptable');
if (gt) {
  const R = [[1, 50], [51, 100], [101, 200], [201, 400], [401, 700], [701, 1000]].map(([a, b]) => {
    let g = 0, o = 0; for (let n = a; n <= b; n++) { const d = sc(own[n - 1], n) - sc(pub[n - 1], n); if (d > 1e-6) { g += d; o++; } } return [a, b, o, g]; });
  const gm = Math.max(...R.map(r => r[3]));
  gt.tBodies[0].innerHTML = R.map(([a, b, o, g]) => `<tr><td>${a} to ${b}</td><td class="r">${o}</td><td class="r">${fx(g, 3)}</td><td class="barcell"><span class="bar" style="width:${fx(100 * g / gm, 1)}%"></span></td></tr>`).join('');
}
const rt = q('runtable');
if (rt) {
  const lab = { done: 'Done', live: 'Running', queued: 'Queued' };
  rt.tBodies[0].innerHTML = (window.OE_RUNS || []).map(r => `<tr><td><b>${r.name}</b></td><td>${r.where}</td><td class="wrap">${r.work}${r.note ? `<br><small>${r.note}</small>` : ''}</td><td><span class="pill ${r.status === 'live' ? 'live' : r.status === 'done' ? 'win' : ''}">${lab[r.status]}</span></td></tr>`).join('');
}

/* sidebar: mark the section in view */
const links = [...document.querySelectorAll('.menu a')];
if (links.length) {
  const secs = links.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  const mark = () => { let cur = secs[0]; for (const s of secs) if (s.getBoundingClientRect().top < innerHeight * 0.35) cur = s;
    if (innerHeight + scrollY >= document.body.scrollHeight - 4) cur = secs[secs.length - 1];
    links.forEach(a => a.setAttribute('aria-current', String(a.getAttribute('href') === '#' + cur.id))); };
  addEventListener('scroll', mark, { passive: true }); mark();
}

/* motion: one load sequence, then reveals that answer scrolling to a chart */
if (FX) {
  const { animate, inView, stagger } = FX;
  animate('.kpi, .grid:first-of-type .card', { opacity: [0, 1], y: [12, 0] }, { delay: stagger(0.06), duration: 0.6, ease: EASE });
  if (plate) animate(plate.querySelectorAll('polygon'), { opacity: [0, 1], scale: [0.4, 1] }, { delay: stagger(0.005, { startDelay: 0.3 }), type: 'spring', stiffness: 320, damping: 22 });
  document.querySelectorAll('[data-stat]').forEach((b, i) => { const v = +b.dataset.v, d = +b.dataset.dd; animate(0, v, { duration: 1.2, delay: 0.1 + i * 0.05, ease: EASE, onUpdate: x => { b.textContent = x.toFixed(d); } }); });
  if (curve) { const p = curve.querySelector('.cl'); if (p) { p.setAttribute('pathLength', '1'); p.style.strokeDasharray = '1'; animate(p, { strokeDashoffset: [1, 0] }, { duration: 1.4, delay: 0.3, ease: EASE }); } }
  if (heat) inView(heat, () => { animate(heat.querySelectorAll('rect'), { opacity: [0, 1] }, { delay: stagger(0.0006), duration: 0.35 }); }, { amount: 0.15 });
  if (saw) inView(saw, () => { saw.querySelectorAll('path:not(.area)').forEach((p, i) => { p.setAttribute('pathLength', '1'); p.style.strokeDasharray = '1'; animate(p, { strokeDashoffset: [1, 0] }, { duration: 1.4, delay: i * 0.2, ease: EASE }); }); }, { amount: 0.3 });
}
}
