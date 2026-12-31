/* A machined panel with uneven lighting, three real defects, and two
 * features that are there by design.
 *
 * Pure arithmetic into an RGBA buffer, so the same generator runs in the
 * page and in the Node test. The lighting falloff is deliberate: it is
 * what flat-fielding has to absorb, and a detector that reports it as a
 * defect is broken. */

export const FEATURES = [
  { at: [250, 216], truth: "defect", what: "scratch, 140 px long" },
  { at: [470, 300], truth: "defect", what: "pit, 26 px across" },
  { at: [140, 390], truth: "defect", what: "bright deposit" },
  { at: [540, 120], truth: "by design", what: "drilled through-hole" },
  { at: [300, 120], truth: "cosmetic", what: "faint handling scuff" },
];

export const PANEL_W = 640;
export const PANEL_H = 480;

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function makePanel(w = PANEL_W, h = PANEL_H, seed = 7) {
  const rnd = mulberry32(seed);
  const grey = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      // Off-centre illumination falloff, as from a single light source.
      const rx = (x - w * 0.38) / (w * 0.80);
      const ry = (y - h * 0.30) / (h * 0.85);
      let v = 168 - 46 * (rx * rx + ry * ry);
      // Faint directional brushing from machining.
      v += 3.2 * Math.sin(y * 0.9 + 2.0 * Math.sin(x * 0.012));
      v += (rnd() - 0.5) * 4.4;                      // sensor noise
      grey[y * w + x] = v;
    }
  }

  const disc = (cx, cy, rad, val, soft = 0) => {
    for (let y = Math.floor(cy - rad - soft); y <= cy + rad + soft; y++)
      for (let x = Math.floor(cx - rad - soft); x <= cx + rad + soft; x++) {
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        const d = Math.hypot(x - cx, y - cy);
        if (d > rad + soft) continue;
        const a = soft > 0 ? Math.min(1, Math.max(0, (rad + soft - d) / soft)) : 1;
        const i = y * w + x;
        grey[i] = grey[i] * (1 - a) + val * a;
      }
  };
  const stroke = (x0, y0, x1, y1, t, val, soft = 0) => {
    const n = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0));
    for (let i = 0; i <= n; i++)
      disc(x0 + ((x1 - x0) * i) / n, y0 + ((y1 - y0) * i) / n, t / 2, val, soft);
  };

  // --- real defects ----------------------------------------------------
  stroke(180, 200, 320, 232, 3, 52);                 // scratch
  disc(470, 300, 13, 38);                            // pit
  for (let k = 0; k < 26; k++) {                     // irregular deposit
    const a = (k / 26) * Math.PI * 2;
    disc(140 + Math.cos(a) * 14 * (0.6 + rnd() * 0.5),
         390 + Math.sin(a) * 8 * (0.6 + rnd() * 0.5), 6, 232);
  }
  disc(140, 390, 9, 236);

  // --- there by design -------------------------------------------------
  disc(540, 120, 11, 34);                            // drilled through-hole
  disc(540, 120, 13.5, 120, 1.2);                    // its chamfer ring
  disc(540, 120, 11, 34);

  // --- cosmetic --------------------------------------------------------
  stroke(286, 112, 318, 128, 7, 152, 3);             // faint scuff

  const px = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    const v = Math.max(0, Math.min(255, grey[i])) | 0;
    px[i * 4] = v; px[i * 4 + 1] = v; px[i * 4 + 2] = v; px[i * 4 + 3] = 255;
  }
  return { data: px, width: w, height: h };
}
