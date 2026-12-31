/* The trained eye-state network, run by hand: no library needed for 17,000 weights. */
export function makeEyeModel(spec) {
  const bytes = Uint8Array.from(atob(spec.data), c => c.charCodeAt(0)), W = new Float32Array(bytes.buffer);
  let at = 0;
  const layers = spec.layers.map(l => {
    if (l.kind === 'pool') return l;
    const w = W.subarray(at, at += l.weights), b = W.subarray(at, at += l.out);
    return { ...l, w, b };
  });
  // scaling to 0..1 is folded into the first layer and relu into the ordinary convolutions
  function conv(x, n, ch, l) {
    const { size: k, stride: s, out, w, b } = l, m = Math.ceil(n / s), pad = Math.max(0, (m - 1) * s + k - n) >> 1, y = new Float32Array(m * m * out), deep = l.kind === 'depthwise';
    for (let r = 0; r < m; r++) for (let c = 0; c < m; c++) for (let o = 0; o < out; o++) {
      let v = b[o];
      for (let i = 0; i < k; i++) { const yy = r * s + i - pad; if (yy < 0 || yy >= n) continue;
        for (let j = 0; j < k; j++) { const xx = c * s + j - pad; if (xx < 0 || xx >= n) continue;
          const p = (yy * n + xx) * ch;
          if (deep) v += x[p + o] * w[(i * k + j) * out + o];
          else { const q = ((o * k + i) * k + j) * ch; for (let d = 0; d < ch; d++) v += x[p + d] * w[q + d]; } } }
      y[(r * m + c) * out + o] = deep ? v : Math.max(0, v);
    }
    return [y, m, out];
  }
  return function run(img) {          // 32x32 values, 0..255
    let x = Float32Array.from(img, v => v), n = 32, ch = 1;
    for (const l of layers) {
      if (l.kind === 'pool') {
        const m = n >> 1, y = new Float32Array(m * m * ch);
        for (let r = 0; r < m; r++) for (let c = 0; c < m; c++) for (let d = 0; d < ch; d++)
          y[(r * m + c) * ch + d] = (x[(2 * r * n + 2 * c) * ch + d] + x[(2 * r * n + 2 * c + 1) * ch + d] + x[((2 * r + 1) * n + 2 * c) * ch + d] + x[((2 * r + 1) * n + 2 * c + 1) * ch + d]) / 4;
        x = y; n = m;
      } else if (l.kind === 'dense') {
        let v = l.b[0]; for (let i = 0; i < l.weights; i++) v += x[i] * l.w[i];
        return 1 / (1 + Math.exp(-v));
      } else [x, n, ch] = conv(x, n, ch, l);
    }
  };
}

/* Same steps as perception/preprocess.py: shrink to 32x32, then stretch the contrast. */
export function eyeInput(gray, W, H, x0, y0, side) {
  if (x0 < 0 || y0 < 0 || x0 + side > W || y0 + side > H || side < 12) return null;
  const out = new Float32Array(1024), f = side / 32;
  for (let r = 0; r < 32; r++) for (let c = 0; c < 32; c++) {
    let v = 0, area = 0;
    if (f >= 1) {
      const a = r * f, b = a + f, l = c * f, m = l + f;
      for (let y = Math.floor(a); y < Math.min(side, Math.ceil(b - 1e-6)); y++) { const hy = Math.min(b, y + 1) - Math.max(a, y);
        for (let x = Math.floor(l); x < Math.min(side, Math.ceil(m - 1e-6)); x++) { const k = hy * (Math.min(m, x + 1) - Math.max(l, x)); v += k * gray[(y0 + y) * W + x0 + x]; area += k; } }
    } else {
      const y = Math.min(side - 1, Math.max(0, (r + .5) * f - .5)), x = Math.min(side - 1, Math.max(0, (c + .5) * f - .5)), yi = Math.min(side - 2, y | 0), xi = Math.min(side - 2, x | 0), g = (j, i) => gray[(y0 + yi + j) * W + x0 + xi + i];
      v = (g(0, 0) * (1 - x + xi) + g(0, 1) * (x - xi)) * (1 - y + yi) + (g(1, 0) * (1 - x + xi) + g(1, 1) * (x - xi)) * (y - yi); area = 1;
    }
    out[r * 32 + c] = v / area;
  }
  const s = Float32Array.from(out).sort(), q = p => { const i = p * 1023, k = Math.floor(i); return s[k] + (s[Math.min(1023, k + 1)] - s[k]) * (i - k); };
  const lo = q(.02), span = Math.max(q(.98) - lo, 24);
  return out.map(v => Math.floor(Math.min(1, Math.max(0, (v - lo) / span)) * 255));
}
