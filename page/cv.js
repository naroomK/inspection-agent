/* Three-scale local-anomaly detection, in the browser.
 *
 * Same pipeline as agent/detector.py in the repo:
 *   grey -> median background at 3 scales -> residual -> MAD threshold
 *        -> open/close -> connected components -> measure.
 *
 * Nothing here is a model. It is arithmetic on pixels, and you can read
 * all of it. */

export function toGrey(rgba, n) {
  const g = new Uint8Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    // Rec. 601 luma, the usual choice for machine vision.
    g[i] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
  }
  return g;
}

/* Box-average resize to an arbitrary target size. */
export function resizeBox(src, w, h, dw, dh) {
  const out = new Uint8Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const y0 = Math.floor((y * h) / dh);
    const y1 = Math.max(y0 + 1, Math.floor(((y + 1) * h) / dh));
    for (let x = 0; x < dw; x++) {
      const x0 = Math.floor((x * w) / dw);
      const x1 = Math.max(x0 + 1, Math.floor(((x + 1) * w) / dw));
      let sum = 0, cnt = 0;
      for (let yy = y0; yy < y1; yy++) {
        for (let xx = x0; xx < x1; xx++) { sum += src[yy * w + xx]; cnt++; }
      }
      out[y * dw + x] = (sum / cnt) | 0;
    }
  }
  return out;
}

/* Box-average downsample by an integer factor. */
export function downsample(src, w, h, f) {
  const dw = Math.max(4, Math.floor(w / f));
  const dh = Math.max(4, Math.floor(h / f));
  return { data: resizeBox(src, w, h, dw, dh), w: dw, h: dh };
}

/* Bilinear upsample back to the working size. */
export function upsample(src, sw, sh, dw, dh) {
  const out = new Uint8Array(dw * dh);
  const fx = sw / dw, fy = sh / dh;
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1.001, (y + 0.5) * fy - 0.5);
    const y0 = Math.max(0, Math.floor(sy)), y1 = Math.min(sh - 1, y0 + 1);
    const wy = sy - y0;
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1.001, (x + 0.5) * fx - 0.5);
      const x0 = Math.max(0, Math.floor(sx)), x1 = Math.min(sw - 1, x0 + 1);
      const wx = sx - x0;
      const a = src[y0 * sw + x0], b = src[y0 * sw + x1];
      const c = src[y1 * sw + x0], d = src[y1 * sw + x1];
      out[y * dw + x] =
        (a * (1 - wx) * (1 - wy) + b * wx * (1 - wy) +
         c * (1 - wx) * wy + d * wx * wy) | 0;
    }
  }
  return out;
}


/* Remove the illumination surface before looking for defects.
 *
 * A median window cannot model a steep lighting falloff: clamping at the
 * border bends it, reflecting mirrors it, and either way the corners come
 * back as false anomalies. Uneven lighting is smooth and global, so fit it
 * globally - a second-order polynomial in x and y, least squares - and
 * subtract it. This is flat-field correction, the same step a real
 * inspection rig does in hardware with a reference image. */
export function flatField(grey, w, h) {
  const step = Math.max(1, Math.min(w, h) >> 6);
  const rows = [];
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      const xn = x / w - 0.5, yn = y / h - 0.5;
      rows.push([1, xn, yn, xn * xn, xn * yn, yn * yn, grey[y * w + x]]);
    }
  }
  let coef = solveLeastSquares(rows);
  // One reweighting pass, so a large defect cannot drag the fit to itself.
  const res = rows.map((r) => Math.abs(r[6] - evalPoly(coef, r[1], r[2])));
  const medRes = median(res.slice()) || 1;
  const keep = rows.filter((_, i) => res[i] <= 2.5 * medRes);
  if (keep.length > 24) coef = solveLeastSquares(keep);

  let mean = 0;
  for (let i = 0; i < w * h; i++) mean += grey[i];
  mean /= w * h;

  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const yn = y / h - 0.5;
    for (let x = 0; x < w; x++) {
      const v = grey[y * w + x] - evalPoly(coef, x / w - 0.5, yn) + mean;
      out[y * w + x] = v < 0 ? 0 : v > 255 ? 255 : v | 0;
    }
  }
  return out;
}

const evalPoly = (c, x, y) =>
  c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y;

function median(a) { a.sort((p, q) => p - q); return a[a.length >> 1]; }

/* Normal equations + Gaussian elimination. 6x6, so this is plenty. */
function solveLeastSquares(rows) {
  const n = 6;
  const A = Array.from({ length: n }, () => new Float64Array(n + 1));
  for (const r of rows) {
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) A[i][j] += r[i] * r[j];
      A[i][n] += r[i] * r[6];
    }
  }
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let k = i + 1; k < n; k++) if (Math.abs(A[k][i]) > Math.abs(A[piv][i])) piv = k;
    [A[i], A[piv]] = [A[piv], A[i]];
    if (Math.abs(A[i][i]) < 1e-12) continue;
    for (let k = i + 1; k < n; k++) {
      const f = A[k][i] / A[i][i];
      for (let j = i; j <= n; j++) A[k][j] -= f * A[i][j];
    }
  }
  const c = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = A[i][n];
    for (let j = i + 1; j < n; j++) sum -= A[i][j] * c[j];
    c[i] = Math.abs(A[i][i]) < 1e-12 ? 0 : sum / A[i][i];
  }
  return c;
}

/* Median filter with a sliding 256-bin histogram (Huang's method):
 * O(k) per pixel instead of O(k^2 log k). Edges clamp. */
export function medianBlur(src, w, h, k) {
  if (k % 2 === 0) k += 1;
  const r = (k - 1) >> 1;
  const out = new Uint8Array(w * h);
  const hist = new Uint32Array(256);
  const half = ((k * k) >> 1) + 1;
  const cl = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

  for (let y = 0; y < h; y++) {
    hist.fill(0);
    // Prime the window for x = 0.
    for (let dy = -r; dy <= r; dy++) {
      const yy = cl(y + dy, 0, h - 1) * w;
      for (let dx = -r; dx <= r; dx++) hist[src[yy + cl(dx, 0, w - 1)]]++;
    }
    for (let x = 0; x < w; x++) {
      let count = 0, med = 0;
      for (let v = 0; v < 256; v++) {
        count += hist[v];
        if (count >= half) { med = v; break; }
      }
      out[y * w + x] = med;
      if (x === w - 1) break;
      // Slide one column right.
      const xOut = cl(x - r, 0, w - 1), xIn = cl(x + r + 1, 0, w - 1);
      for (let dy = -r; dy <= r; dy++) {
        const yy = cl(y + dy, 0, h - 1) * w;
        hist[src[yy + xOut]]--;
        hist[src[yy + xIn]]++;
      }
    }
  }
  return out;
}

/* Binary morphology with a square structuring element, done separably. */
function morph(mask, w, h, k, isDilate) {
  const pick = isDilate ? 1 : 0;
  const r = (k - 1) >> 1;
  const tmp = new Uint8Array(w * h), out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = isDilate ? 0 : 1;
      for (let d = -r; d <= r; d++) {
        const xx = x + d; if (xx < 0 || xx >= w) continue;
        if (mask[y * w + xx] === pick) { v = pick; break; }
      }
      tmp[y * w + x] = v;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = isDilate ? 0 : 1;
      for (let d = -r; d <= r; d++) {
        const yy = y + d; if (yy < 0 || yy >= h) continue;
        if (tmp[yy * w + x] === pick) { v = pick; break; }
      }
      out[y * w + x] = v;
    }
  }
  return out;
}
const erode = (m, w, h, k) => morph(m, w, h, k, false);
const dilate = (m, w, h, k) => morph(m, w, h, k, true);

function connectedComponents(mask, w, h) {
  const labels = new Int32Array(w * h).fill(-1);
  const comps = [];
  const stack = new Int32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    if (mask[i] !== 1 || labels[i] !== -1) continue;
    const id = comps.length;
    let sp = 0; stack[sp++] = i; labels[i] = id;
    let area = 0, minX = w, minY = h, maxX = -1, maxY = -1, sx = 0, sy = 0;
    const px = [];
    while (sp > 0) {
      const p = stack[--sp];
      const y = (p / w) | 0, x = p - y * w;
      area++; sx += x; sy += y; px.push(p);
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
          const q = ny * w + nx;
          if (mask[q] === 1 && labels[q] === -1) { labels[q] = id; stack[sp++] = q; }
        }
      }
    }
    comps.push({ area, minX, minY, maxX, maxY, cx: sx / area, cy: sy / area, px });
  }
  return comps;
}

/* The whole pipeline. Returns regions in original-image coordinates. */
export function detect(rgba, srcW, srcH, opts = {}) {
  const sensitivity = opts.sensitivity ?? 3.0;
  const maxRegions = opts.maxRegions ?? 12;
  const minAreaFrac = opts.minAreaFrac ?? 2e-5;
  const maxFlagFrac = opts.maxFlagFrac ?? 0.05;
  const t0 = performance.now();

  // Bound the working size so behaviour does not change with input size.
  const scale = Math.min(1, 560 / Math.max(srcW, srcH));
  const w = Math.max(32, Math.round(srcW * scale));
  const h = Math.max(32, Math.round(srcH * scale));

  const greyFull = toGrey(rgba, srcW * srcH);
  const greyRaw = (w === srcW && h === srcH)
    ? greyFull
    : resizeBox(greyFull, srcW, srcH, w, h);

  // Take the lighting out before modelling texture.
  const grey = flatField(greyRaw, w, h);

  // --- background models at three scales -------------------------------
  const kSmall = oddClamp(Math.round(Math.min(w, h) * 0.05), 9, 21);
  const residual = new Uint8Array(w * h);

  const bgFine = medianBlur(grey, w, h, kSmall);
  for (let i = 0; i < w * h; i++) residual[i] = Math.abs(grey[i] - bgFine[i]);

  const levels = [3, 8];
  const scalesUsed = [{ factor: 1, k: kSmall }];
  for (const f of levels) {
    if (Math.min(w, h) / f < 16) continue;
    const d = downsample(grey, w, h, f);
    const k = oddClamp(Math.round(Math.min(d.w, d.h) * 0.18), 5, 15);
    const up = upsample(medianBlur(d.data, d.w, d.h, k), d.w, d.h, w, h);
    for (let i = 0; i < w * h; i++) {
      const v = Math.abs(grey[i] - up[i]);
      if (v > residual[i]) residual[i] = v;
    }
    scalesUsed.push({ factor: f, k, effective: k * f });
  }

  // --- robust threshold -------------------------------------------------
  const med = percentile(residual, 0.5);
  const dev = new Uint8Array(residual.length);
  for (let i = 0; i < residual.length; i++) dev[i] = Math.abs(residual[i] - med);
  const sigma = 1.4826 * Math.max(1, percentile(dev, 0.5));
  // Bound the flagged area: a part where a large share of the surface is
  // anomalous was imaged wrong, not manufactured that badly.
  const areaCap = percentile(residual, 1 - maxFlagFrac);
  const thr = Math.max(med + sensitivity * sigma, areaCap);

  let mask = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) mask[i] = residual[i] > thr ? 1 : 0;

  // --- morphology: drop specks, then rejoin split defects ---------------
  mask = dilate(erode(mask, w, h, 3), w, h, 3);      // opening
  mask = erode(dilate(mask, w, h, 9), w, h, 9);      // closing

  // --- measure ----------------------------------------------------------
  const minArea = Math.max(4, Math.round(minAreaFrac * w * h));
  const inv = 1 / scale;
  let regions = [];
  for (const c of connectedComponents(mask, w, h)) {
    if (c.area < minArea) continue;
    const bw = c.maxX - c.minX + 1, bh = c.maxY - c.minY + 1;

    let inside = 0;
    for (const p of c.px) inside += grey[p];
    inside /= c.area;

    const pad = Math.max(3, Math.round(0.5 * Math.max(bw, bh)));
    let ring = 0, rn = 0;
    const y0 = Math.max(0, c.minY - pad), y1 = Math.min(h - 1, c.maxY + pad);
    const x0 = Math.max(0, c.minX - pad), x1 = Math.min(w - 1, c.maxX + pad);
    const inBox = (x, y) => x >= c.minX && x <= c.maxX && y >= c.minY && y <= c.maxY;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        if (inBox(x, y)) continue;
        ring += grey[y * w + x]; rn++;
      }
    }
    const outside = rn ? ring / rn : inside;

    regions.push({
      x: Math.round(c.minX * inv), y: Math.round(c.minY * inv),
      w: Math.round(bw * inv), h: Math.round(bh * inv),
      area_px: Math.round(c.area * inv * inv),
      area_frac: +(c.area / (w * h)).toFixed(6),
      aspect: +(Math.max(bw, bh) / Math.max(1, Math.min(bw, bh))).toFixed(2),
      extent: +(c.area / Math.max(1, bw * bh)).toFixed(3),
      contrast: +Math.min(1, Math.abs(inside - outside) / 255).toFixed(4),
      polarity: inside < outside ? "darker" : "brighter",
      centroid: [Math.round(c.cx * inv), Math.round(c.cy * inv)],
      score: 0,
    });
  }

  for (const r of regions) r.score = r.contrast * Math.sqrt(r.area_px);
  regions.sort((a, b) => b.score - a.score);
  regions = regions.slice(0, maxRegions);
  regions.forEach((r, i) => { r.id = i + 1; delete r.score; });

  return {
    regions,
    meta: {
      working: [w, h], source: [srcW, srcH],
      scales: scalesUsed, threshold: +thr.toFixed(2), sigma: +sigma.toFixed(2),
      flatFielded: true, maxFlagFrac,
      ms: Math.round(performance.now() - t0),
    },
  };
}

function oddClamp(v, lo, hi) {
  v = Math.max(lo, Math.min(hi, v));
  return v % 2 === 0 ? v + 1 : v;
}

function percentile(arr, q) {
  const hist = new Uint32Array(256);
  for (let i = 0; i < arr.length; i++) hist[arr[i]]++;
  const target = Math.max(1, Math.floor(arr.length * q));
  let acc = 0;
  for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= target) return v; }
  return 255;
}
