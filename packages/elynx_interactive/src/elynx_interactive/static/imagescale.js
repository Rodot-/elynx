// Image display like SAOImage DS9: limits (which values map to black and white), a scale (how
// values in between are stretched) and a colour map. Pure functions, so the browser tests can
// check them; drawing is in views/object.js.

export const SCALES = {
  linear: { title: "linear", f: (x) => x },
  log: { title: "log", f: (x) => Math.log10(1000 * x + 1) / 3 }, // DS9: log10(a·x+1)/log10(a), a=1000
  pow: { title: "power", f: (x) => (Math.pow(1000, x) - 1) / 999 }, // DS9: (a^x − 1)/a
  sqrt: { title: "square root", f: (x) => Math.sqrt(x) },
  squared: { title: "squared", f: (x) => x * x },
  asinh: { title: "asinh", f: (x) => Math.asinh(10 * x) / Math.asinh(10) },
  sinh: { title: "sinh", f: (x) => Math.sinh(10 * x) / Math.sinh(10) },
  histeq: { title: "histogram equalization", f: null }, // needs the pixel values; see stretch()
};

export const LIMITS = {
  minmax: "min–max",
  zscale: "zscale",
  99.5: "99.5%",
  99: "99%",
  98: "98%",
  95: "95%",
  90: "90%",
  user: "your own",
};

function finite(values) {
  return values.filter((x) => x !== null && Number.isFinite(x)).sort((a, b) => a - b);
}

function quantile(sorted, q) {
  if (!sorted.length) return 0;
  const i = Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))));
  return sorted[i];
}

// IRAF's zscale: fit a line to the sorted sample (rejecting outliers) and spread its slope
// over the range, divided by the contrast (0.25 as in DS9).
export function zscale(sorted, contrast = 0.25, maxSamples = 1000) {
  const n0 = sorted.length;
  if (!n0) return [0, 1];
  const step = Math.max(1, Math.floor(n0 / maxSamples));
  const s = sorted.filter((_, i) => i % step === 0);
  const n = s.length;
  const mid = (n - 1) / 2;
  const median = n % 2 ? s[Math.floor(mid)] : (s[n / 2 - 1] + s[n / 2]) / 2;
  let keep = s.map(() => true);
  let slope = 0;
  let intercept = median;
  for (let it = 0; it < 5; it += 1) {
    let sx = 0; let sy = 0; let sxx = 0; let sxy = 0; let k = 0;
    s.forEach((y, i) => { if (keep[i]) { sx += i; sy += y; sxx += i * i; sxy += i * y; k += 1; } });
    if (k < Math.max(5, n / 2)) break;
    const den = k * sxx - sx * sx;
    slope = den ? (k * sxy - sx * sy) / den : 0;
    intercept = (sy - slope * sx) / k;
    const res = s.map((y, i) => y - (intercept + slope * i));
    const kept = res.filter((_, i) => keep[i]);
    const sd = Math.sqrt(kept.reduce((a, r) => a + r * r, 0) / kept.length);
    const next = res.map((r) => Math.abs(r) <= 2.5 * sd);
    if (next.every((v, i) => v === keep[i])) break;
    keep = next;
  }
  const z1 = Math.max(s[0], median - mid * slope / contrast);
  const z2 = Math.min(s[n - 1], median + (n - 1 - mid) * slope / contrast);
  return z1 < z2 ? [z1, z2] : [s[0], s[n - 1]];
}

// The values shown as black and white.
export function limits(values, how, user = {}) {
  const sorted = finite(values);
  if (!sorted.length) return [0, 1];
  if (how === "user") {
    const lo = Number.isFinite(user.min) ? user.min : sorted[0];
    const hi = Number.isFinite(user.max) ? user.max : sorted[sorted.length - 1];
    return [lo, hi];
  }
  if (how === "zscale") return zscale(sorted);
  if (how === "minmax") return [sorted[0], sorted[sorted.length - 1]];
  const p = Number(how) / 100;
  return [quantile(sorted, (1 - p) / 2), quantile(sorted, 1 - (1 - p) / 2)];
}

// Values to 0..1 with the chosen limits and scale.
export function stretch(values, scale, [lo, hi]) {
  const span = hi - lo || 1;
  const clip = (v) => Math.min(1, Math.max(0, ((v ?? lo) - lo) / span));
  if (scale !== "histeq") {
    const f = (SCALES[scale] || SCALES.linear).f;
    return values.map((v) => Math.min(1, Math.max(0, f(clip(v)))));
  }
  // histogram equalization: each value's rank among the clipped values
  const x = values.map(clip);
  const sorted = [...x].sort((a, b) => a - b);
  const rank = (v) => {
    let a = 0; let b = sorted.length;
    while (a < b) { const m = (a + b) >> 1; if (sorted[m] <= v) a = m + 1; else b = m; }
    return a / sorted.length;
  };
  return x.map(rank);
}

// Colour maps as stops (0..1 → RGB 0..255).
const STOPS = {
  grey: [[0, [0, 0, 0]], [1, [255, 255, 255]]],
  heat: [[0, [0, 0, 0]], [0.34, [255, 0, 0]], [0.67, [255, 255, 0]], [1, [255, 255, 255]]],
  cool: [[0, [0, 0, 0]], [0.29, [0, 0, 128]], [0.57, [0, 128, 255]], [1, [255, 255, 255]]],
  viridis: [[0, [68, 1, 84]], [0.25, [59, 82, 139]], [0.5, [33, 145, 140]], [0.75, [94, 201, 98]], [1, [253, 231, 37]]],
};
export const COLORMAPS = { grey: "grey", heat: "heat", cool: "cool", viridis: "viridis" };

export function colormap(name, t, invert = false) {
  const stops = STOPS[name] || STOPS.grey;
  const x = invert ? 1 - t : t;
  for (let i = 1; i < stops.length; i += 1) {
    const [x1, c1] = stops[i];
    if (x <= x1) {
      const [x0, c0] = stops[i - 1];
      const f = (x - x0) / (x1 - x0 || 1);
      return c0.map((c, k) => Math.round(c + f * (c1[k] - c)));
    }
  }
  return stops[stops.length - 1][1];
}

export const DEFAULT_DISPLAY = { scale: "asinh", limits: "99.5", cmap: "grey", invert: false, shared: true, min: null, max: null };
