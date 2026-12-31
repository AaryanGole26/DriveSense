/* The windscreen. What the driver looks at is lit; as their look-away budget runs out the light
   closes in, and when their eyes shut the lids close over the road. You see what they see. */
const Road = (() => {
  const cv = document.getElementById('road'), g = cv.getContext('2d');
  const mask = document.createElement('canvas'), m = mask.getContext('2d');
  let W = 0, H = 0, dpr = 1, dist = 0, view = { x: 0, y: 0, lids: 1, light: 1 };
  const still = matchMedia('(prefers-reduced-motion:reduce)');

  new ResizeObserver(() => {
    dpr = Math.min(2, devicePixelRatio || 1);
    W = cv.clientWidth; H = cv.clientHeight;
    cv.width = mask.width = W * dpr; cv.height = mask.height = H * dpr;
  }).observe(cv);

  // sky by hour: top, horizon, hills, ground, tarmac
  const SKY = [
    [0, '#070d1c', '#16233a', '#0b1420', '#0d1614', '#161b1d'], [5, '#0d1830', '#3a3f5c', '#141d2c', '#131c18', '#1c2123'],
    [6.6, '#3d5f8f', '#f2b48a', '#4a5570', '#3a4a35', '#3b4043'], [9, '#4f94c9', '#cfe3e6', '#6f8f94', '#6b8351', '#54595b'],
    [16, '#4b8fc4', '#d9e2d6', '#738f8d', '#788250', '#565a5b'], [18, '#41578c', '#f3a067', '#5a5570', '#4d5236', '#404346'],
    [19.3, '#1a2648', '#b0605a', '#2b2f48', '#262f25', '#282c2f'], [20.6, '#0a1226', '#222b45', '#101828', '#101917', '#1a1f21'], [24, '#070d1c', '#16233a', '#0b1420', '#0d1614', '#161b1d']];
  const rgb = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16));
  const mix = (a, b, k) => { a = rgb(a); b = rgb(b); return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * k))})`; };
  function sky(h) {
    let i = 0; while (i < SKY.length - 2 && h >= SKY[i + 1][0]) i++;
    const a = SKY[i], b = SKY[i + 1], k = (h - a[0]) / (b[0] - a[0]);
    return a.slice(1).map((c, j) => mix(c, b[j + 1], k));
  }
  const stars = Array.from({ length: 90 }, (_, i) => { const r = k => { const v = Math.sin(i * 12.9898 + k * 78.233) * 43758.5453; return v - Math.floor(v); }; return [r(1), r(2), r(3) * .8 + .4]; });

  function draw(s, dt) {
    if (!W) return;
    const night = s.hour > 19.4 || s.hour < 5.6, c = sky(s.hour);
    // ease the view so 10 Hz data moves like a head, not a slideshow
    const k = 1 - Math.exp(-dt * 11), open = s.reading ? .9 : s.open == null ? 1 : s.open;   // reading a lap is not falling asleep
    view.x += ((s.face ? s.yaw + s.gx * 12 : 0) - view.x) * k;
    view.y += ((s.face ? s.pitch + s.gy * 8 : 0) - view.y) * k;
    view.lids += ((s.shut > .02 && s.open == null ? 0 : open) - view.lids) * (1 - Math.exp(-dt * 26));
    view.light += (s.budget / 2 - view.light) * (1 - Math.exp(-dt * 6));
    dist += dt * s.speed / 3.6 * (still.matches ? 0 : 1);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const pan = -view.x * W / 260, hz = H * .56 + view.y * H / 240, cx = W / 2 + pan;

    let q = g.createLinearGradient(0, 0, 0, hz); q.addColorStop(0, c[0]); q.addColorStop(1, c[1]);
    g.fillStyle = q; g.fillRect(0, 0, W, hz + 1);
    if (night) { g.fillStyle = '#fff'; for (const [x, y, r] of stars) { g.globalAlpha = r * .8; g.fillRect(x * W + pan * .15, y * hz * .85, r * 1.7, r * 1.7); } g.globalAlpha = 1; }
    // two ridges of the Western Ghats
    for (const [amp, base, sh, col] of [[.15, .02, .25, c[2]], [.07, 0, .45, mixTo(c[2], c[3])]]) {
      g.fillStyle = col; g.beginPath(); g.moveTo(0, hz + 2);
      for (let x = 0; x <= W; x += 12) {
        const u = (x - pan * sh) / W * 9 + sh * 40;
        g.lineTo(x, hz - H * (base + amp * (.45 + .3 * Math.sin(u) + .16 * Math.sin(u * 2.3 + 1) + .09 * Math.sin(u * 5.1))));
      }
      g.lineTo(W, hz + 2); g.fill();
    }
    g.fillStyle = c[3]; g.fillRect(0, hz, W, H - hz);

    // road: depth z in metres, camera 1.3 m up
    const F = H * .95, at = (x, z) => [cx + x * F / z, hz + 1.35 * F / z];
    const quad = (x0, x1, z0, z1, col) => { g.fillStyle = col; g.beginPath(); g.moveTo(...at(x0, z0)); g.lineTo(...at(x1, z0)); g.lineTo(...at(x1, z1)); g.lineTo(...at(x0, z1)); g.fill(); };
    quad(-5.6, 9.2, 1.5, 900, c[4]);
    const paint = night ? '#dfe3d6' : '#f3f5ec';
    quad(-5.2, -5.02, 1.5, 700, '#ffc91a'); quad(8.7, 8.88, 1.5, 700, paint);
    for (const x of [-1.8, 5.2 - 1.9]) for (let n = 0; n < 26; n++) {
      const z = n * 9 - dist % 9 + 1.6; if (z > 1.5) quad(x - .08, x + .08, z, z + 3.4, paint);
    }
    // reflector posts and a truck to follow
    for (let n = 14; n >= 0; n--) for (const x of [-6.6, 10]) {
      const z = n * 24 - dist % 24 + 4; if (z < 3) continue;
      const [px, py] = at(x, z), u = F / z;
      g.fillStyle = night ? '#4a5654' : '#e9ece2'; g.fillRect(px - .06 * u, py - 1.05 * u, .14 * u, 1.05 * u);
      g.fillStyle = x < 0 ? '#ff4b3e' : '#ffc91a'; g.fillRect(px - .08 * u, py - .95 * u, .18 * u, .2 * u);
    }
    if (s.speed > 0 || !s.parked) truck(at, F, 38 + 5 * Math.sin(dist / 160), night);
    if (s.car && s.car.hazards && performance.now() % 800 < 400) { g.fillStyle = '#ff8a1f2e'; g.fillRect(0, H * .72, W, H * .28); }

    attention(s, night, hz);
    if (s.phone) phone();
    lids(night);
    dashboard(night);
  }
  const mixTo = (a, b) => { const p = x => x.match(/\d+/g).map(Number), A = p(a), B = p(b); return `rgb(${A.map((v, i) => Math.round((v + B[i]) / 2))})`; };

  function truck(at, F, z, night) {
    const [x, y] = at(1.6, z), u = F / z, w = 2.6 * u, h = 3.1 * u;
    const X = x - w / 2, Y = y - h;
    g.fillStyle = '#0005'; g.fillRect(X - u * .1, y - u * .12, w + u * .2, u * .22);
    g.fillStyle = night ? '#5b3a1e' : '#c8662a'; g.fillRect(X, Y, w, h * .8);
    g.fillStyle = night ? '#7d6a1e' : '#ffc91a'; g.fillRect(X, Y + h * .6, w, h * .2);
    g.fillStyle = night ? '#1d4a6d' : '#0b5cad'; g.fillRect(X + w * .1, Y + h * .09, w * .8, h * .4);
    g.fillStyle = '#14181a'; g.fillRect(X + w * .04, Y + h * .8, w * .92, h * .1); g.fillRect(X + w * .08, Y + h * .88, w * .18, h * .12); g.fillRect(X + w * .74, Y + h * .88, w * .18, h * .12);
    for (const k of [.05, .85]) {
      if (night) { const r = g.createRadialGradient(X + w * (k + .05), Y + h * .84, 0, X + w * (k + .05), Y + h * .84, w * .5); r.addColorStop(0, '#ff3b2faa'); r.addColorStop(1, '#ff3b2f00'); g.fillStyle = r; g.fillRect(X - w * .4, Y + h * .4, w * 1.8, h); }
      g.fillStyle = '#ff3b2f'; g.fillRect(X + w * k, Y + h * .81, w * .1, h * .07);
    }
  }

  function attention(s, night, hz) {
    // darkness everywhere the driver is not looking, deeper as the budget drains
    const lost = 1 - Math.max(0, Math.min(1, view.light)), dark = s.face ? (night ? .34 : .2) + .52 * lost : .72;
    const x = W / 2 + view.x / 62 * W / 2, y = H * .6 - view.y / 40 * H * .5, r = Math.max(W * .3, 210) * (1 - .45 * lost);
    m.setTransform(dpr, 0, 0, dpr, 0, 0); m.globalCompositeOperation = 'source-over'; m.clearRect(0, 0, W, H);
    m.fillStyle = `rgba(4,10,12,${dark})`; m.fillRect(0, 0, W, H);
    if (s.face) {
      m.globalCompositeOperation = 'destination-out';
      m.save(); m.translate(x, y); m.scale(1, .62);
      const q = m.createRadialGradient(0, 0, 0, 0, 0, r); q.addColorStop(0, '#000'); q.addColorStop(.55, '#000c'); q.addColorStop(1, '#0000');
      m.fillStyle = q; m.fillRect(-r, -r, 2 * r, 2 * r); m.restore();
    }
    g.drawImage(mask, 0, 0, W, H);
    if (night && s.face) {
      g.save(); g.globalCompositeOperation = 'lighter'; g.translate(x, y); g.scale(1, .5);
      const q = g.createRadialGradient(0, 0, 0, 0, 0, r); q.addColorStop(0, 'rgba(255,236,190,.2)'); q.addColorStop(1, 'rgba(255,236,190,0)');
      g.fillStyle = q; g.fillRect(-r, -r, 2 * r, 2 * r); g.restore();
    }
  }

  function phone() {
    const w = Math.min(120, W * .2), h = w * 1.7, x = W / 2 + view.x * 5 - w / 2, y = H * .955 - h * .82;
    const q = g.createRadialGradient(x + w / 2, y + h * .4, 0, x + w / 2, y + h * .4, w * 2.6); q.addColorStop(0, 'rgba(190,220,255,.34)'); q.addColorStop(1, 'rgba(190,220,255,0)');
    g.fillStyle = q; g.fillRect(x - w * 3, y - w * 3, w * 7, h + w * 5);
    g.fillStyle = '#0a0d0f'; g.beginPath(); g.roundRect(x, y, w, h, w * .12); g.fill();
    g.fillStyle = '#e9eef2'; g.beginPath(); g.roundRect(x + w * .06, y + w * .07, w * .88, h - w * .14, w * .07); g.fill();
    for (const [d, u, v, c] of [[.12, .2, .55, '#c9d3da'], [.34, .42, .54, '#0b5cad'], [.12, .64, .6, '#c9d3da'], [.12, .86, .42, '#c9d3da']]) { g.fillStyle = c; g.beginPath(); g.roundRect(x + w * d, y + w * u, w * v, w * .15, w * .06); g.fill(); }
  }

  function lids(night) {
    const shut = 1 - Math.max(0, Math.min(1, (view.lids - .08) / .8)); if (shut < .02) return;
    g.fillStyle = '#080605';
    const top = H * (.02 + .62 * shut), bot = H * (1 - .37 * shut), bow = H * .16 * (1 - shut * .75);
    g.beginPath(); g.moveTo(0, 0); g.lineTo(W, 0); g.lineTo(W, top + bow); g.quadraticCurveTo(W / 2, top - bow, 0, top + bow); g.fill();
    g.beginPath(); g.moveTo(0, H); g.lineTo(W, H); g.lineTo(W, bot - bow); g.quadraticCurveTo(W / 2, bot + bow, 0, bot - bow); g.fill();
  }

  function dashboard(night) {
    g.fillStyle = '#13211f'; g.beginPath(); g.moveTo(0, H); g.lineTo(0, H * .965); g.quadraticCurveTo(W / 2, H * .925, W, H * .965); g.lineTo(W, H); g.fill();
  }
  return { draw };
})();

/* The rear-view mirror: the driver's face from its measurements, never from an image. */
const Face = (() => {
  const cv = document.getElementById('face'), g = cv.getContext('2d'), S = 2;
  let e = { open: 1, yaw: 0, pitch: 0, roll: 0, mouth: 0, tension: .2 };
  function draw(s, dt) {
    const W = cv.clientWidth, H = cv.clientHeight; if (!W) return;
    if (cv.width !== W * S) { cv.width = W * S; cv.height = H * S; }
    g.setTransform(S, 0, 0, S, 0, 0); g.clearRect(0, 0, W, H);
    g.fillStyle = '#0c1816'; g.fillRect(0, 0, W, H);
    if (!s.face) { g.fillStyle = '#adc2bb'; g.font = '600 15px Overpass,sans-serif'; g.textAlign = 'center'; g.fillText('No face', W / 2, H / 2 + 5); return; }
    g.lineCap = g.lineJoin = 'round';
    if (s.sketch) return points(s, W, H);
    const k = 1 - Math.exp(-dt * 14);
    for (const p of ['yaw', 'pitch', 'roll', 'mouth']) e[p] += (s[p] - e[p]) * k;
    e.open += ((s.reading ? .4 : s.open == null ? 1 : s.open) - e.open) * (1 - Math.exp(-dt * 30));
    e.tension += ((s.tension ?? .2) - e.tension) * k;
    const tx = -e.yaw * .55, ty = -e.pitch * .75;      // mirrored, as a mirror is
    g.save(); g.translate(W / 2 + tx * .5, H * .52 + ty * .45); g.rotate(-e.roll * Math.PI / 180); g.scale(H / 92, H / 92);
    g.fillStyle = '#c98d63'; g.beginPath(); g.ellipse(0, 4, 31, 41, 0, 0, 7); g.fill();
    g.fillStyle = '#20150f'; g.beginPath(); g.ellipse(0, -22, 34, 20, 0, Math.PI, 0); g.quadraticCurveTo(30, -24, 27, -12); g.quadraticCurveTo(0, -24, -27, -12); g.quadraticCurveTo(-30, -24, -34, -22); g.fill();
    const fx = tx * .9, fy = ty * .5;
    for (const d of [-1, 1]) {
      const x = d * 13 + fx, y = -2 + fy, o = Math.max(0, Math.min(1, e.open));
      if (s.state === 'eyes_hidden' || s.open == null) { g.fillStyle = '#0a0f10'; g.beginPath(); g.roundRect(x - 11, y - 7, 22, 15, 5); g.fill(); g.fillRect(-4 + fx, y - 4, 8, 2.5); continue; }
      g.fillStyle = '#fff'; g.beginPath(); g.ellipse(x, y, 7.5, .6 + 4.2 * o, 0, 0, 7); g.fill();
      if (o > .12) { g.save(); g.clip(); g.fillStyle = '#2a1a10'; g.beginPath(); g.arc(x - e.yaw * .08 - s.gx * 3, y - s.gy * 2 - e.pitch * .05, 3.6, 0, 7); g.fill(); g.restore(); }
      g.strokeStyle = '#20150f'; g.lineWidth = 1.8; g.beginPath(); g.ellipse(x, y, 8, .6 + 4.6 * o, 0, o > .12 ? Math.PI : 0, o > .12 ? 0 : Math.PI); g.stroke();
      const t = Math.max(0, e.tension - .3) * 7; g.lineWidth = 2.6; g.beginPath(); g.moveTo(x - 8 * d * -1, y - 9 - t * .3); g.lineTo(x - 7 * d, y - 9 + t); g.stroke();
    }
    g.strokeStyle = '#8f5c3b'; g.lineWidth = 2; g.beginPath(); g.moveTo(fx * 1.25, 2 + fy); g.lineTo(fx * 1.35 - 2.5, 11 + fy); g.lineTo(fx * 1.35 + 2, 12 + fy); g.stroke();
    const mo = Math.max(0, Math.min(1, e.mouth)); g.fillStyle = '#5a1f1c'; g.beginPath(); g.ellipse(fx, 25 + fy, 9 - mo * 2, 1.3 + mo * 11, 0, 0, 7); g.fill();
    if (s.phone) { g.fillStyle = '#e8ece4'; g.beginPath(); g.roundRect(24, 18, 15, 26, 3); g.fill(); g.fillStyle = '#0b5cad'; g.fillRect(26, 21, 11, 18); }
    g.restore();
  }
  function points(s, W, H) {
    const all = s.sketch.face, xs = all.map(p => p[0]), ys = all.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), ar = 16 / 9;
    const sc = Math.min(W * .8 / ((x1 - x0) * ar), H * .92 / (y1 - y0));
    const P = p => [W / 2 - (p[0] - (x0 + x1) / 2) * ar * sc, H / 2 + (p[1] - (y0 + y1) / 2) * sc];
    for (const [name, pts] of Object.entries(s.sketch)) {
      g.beginPath(); pts.forEach((p, i) => g[i ? 'lineTo' : 'moveTo'](...P(p)));
      if (!/brow|nose/.test(name)) g.closePath();
      g.strokeStyle = /eye/.test(name) ? '#ffc91a' : '#f3f5ec'; g.lineWidth = /eye/.test(name) ? 2 : 1.4; g.stroke();
    }
  }
  return { draw };
})();
