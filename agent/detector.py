"""Candidate-region detector for surface / board inspection.

Two backends:

* ``classical``  (default)  - no model weights, no download, runs anywhere.
  Local-anomaly detection: estimate the background with a median filter,
  take the residual, threshold it, clean it up with morphology, then
  measure every connected component.  This is the standard approach for
  surface and board inspection where defects are *deviations from a
  locally uniform background* rather than named objects.

* ``yolo``  (optional)  - ultralytics YOLO, if installed and weights are
  available.  Same output schema, so the agent does not care which ran.

Both return a list of Region dicts.  Nothing here decides pass/fail -
that judgement belongs to the agent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Literal

import cv2
import numpy as np

Backend = Literal["classical", "yolo"]


@dataclass
class Region:
    """One candidate defect region. Pure measurement, no verdict."""

    id: int
    x: int
    y: int
    w: int
    h: int
    area_px: int
    area_frac: float          # fraction of the whole image
    aspect: float             # long side / short side, >= 1
    extent: float             # area / bbox area, 1.0 == fills its box
    contrast: float           # 0..1, how far the region sits from its surround
    centroid: tuple[float, float]
    source: str               # which backend produced it

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _odd(n: int) -> int:
    return n if n % 2 == 1 else n + 1


def flat_field(gray: np.ndarray) -> np.ndarray:
    """Remove the illumination surface before looking for defects.

    A median window cannot model a steep lighting falloff: clamping at the
    border bends it, reflecting mirrors it, and either way the corners come
    back as false anomalies. Uneven lighting is smooth and global, so fit it
    globally - a second-order polynomial in x and y, least squares - and
    subtract it. This is flat-field correction, the same step a real
    inspection rig does in hardware with a reference image.

    One reweighted pass keeps a large defect from dragging the fit toward
    itself.
    """
    h, w = gray.shape
    step = max(1, min(h, w) // 64)
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    xn = (xs / w - 0.5).ravel()
    yn = (ys / h - 0.5).ravel()
    basis = np.column_stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn])
    target = gray[::step, ::step].astype(np.float64).ravel()

    coef, *_ = np.linalg.lstsq(basis, target, rcond=None)
    for _ in range(1):                       # one reweighting pass
        resid = np.abs(target - basis @ coef)
        keep = resid <= 2.5 * (np.median(resid) or 1.0)
        if keep.sum() > basis.shape[1] * 4:
            coef, *_ = np.linalg.lstsq(basis[keep], target[keep], rcond=None)

    yy, xx = np.mgrid[0:h, 0:w]
    xn_f = (xx / w - 0.5)
    yn_f = (yy / h - 0.5)
    surface = (coef[0] + coef[1] * xn_f + coef[2] * yn_f
               + coef[3] * xn_f ** 2 + coef[4] * xn_f * yn_f
               + coef[5] * yn_f ** 2)
    flat = gray.astype(np.float64) - surface + float(gray.mean())
    return np.clip(flat, 0, 255).astype(np.uint8)


def detect_classical(
    bgr: np.ndarray,
    *,
    sensitivity: float = 3.0,
    min_area_frac: float = 2e-5,
    max_flag_frac: float = 0.05,
    max_regions: int = 12,
) -> list[Region]:
    """Find local anomalies in ``bgr``.

    ``sensitivity`` is in units of robust standard deviation: a pixel joins
    a candidate region when its residual exceeds ``sensitivity * sigma``.
    Lower = finds more. 3.0 is a sane default for printed and coated surfaces.

    ``max_flag_frac`` caps the share of the image that may enter the mask,
    which keeps a busy or badly lit part from returning hundreds of regions.
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Work at a bounded size so behaviour does not change with input size.
    scale = min(1.0, 1024.0 / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gh, gw = gray.shape

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # 0. Flat-field: take the lighting out before modelling texture.
    gray = flat_field(gray)

    # 1. Background estimate, at two scales.
    #
    #    A median window erases any blemish small relative to the window,
    #    but a defect WIDER than the window becomes the median itself and
    #    disappears from the residual. One window size therefore has a
    #    defect size it is blind to. Two sizes, combined by taking the
    #    stronger response, cover a much wider range.
    k_small = _odd(max(9, min(31, int(min(gh, gw) * 0.05))))
    k_large = _odd(min(_odd(k_small * 3), _odd(min(gh, gw) // 2 - 1)))

    # 2. Residual: what the background model failed to explain.
    residual = cv2.absdiff(gray, cv2.medianBlur(gray, k_small))
    if k_large > k_small:
        residual = np.maximum(
            residual, cv2.absdiff(gray, cv2.medianBlur(gray, k_large)))

    #    Third, coarse scale: a defect covering a large share of the frame
    #    would still become its own median at k_large. A huge median window
    #    is expensive, so approximate one by working on a downsampled copy
    #    and scaling the result back up. A gradual change in lighting is
    #    tracked by the median and so does not register.
    fine = max(8, min(gh, gw) // 48)
    if fine >= 2:
        small = cv2.resize(gray, (max(8, gw // fine), max(8, gh // fine)),
                           interpolation=cv2.INTER_AREA)
        coarse = cv2.medianBlur(small, _odd(max(3, min(small.shape) // 3)))
        coarse = cv2.resize(coarse, (gw, gh), interpolation=cv2.INTER_LINEAR)
        residual = np.maximum(residual, cv2.absdiff(gray, coarse))

    # 3. Robust threshold, with a cap on how much of the part may be flagged.
    #
    #    MAD is used instead of std so that the defects themselves do not
    #    inflate the estimate of "normal" variation.
    #
    #    On a nearly uniform surface MAD is tiny, so a plain k-sigma rule
    #    flags every bit of real structure - a trace, a machining mark, the
    #    edge of a component. The second term bounds the flagged area: a
    #    part where a fifth of the surface is anomalous is a part that was
    #    imaged wrong, not a part with a fifth of its surface defective.
    #    Taking the larger of the two keeps k-sigma in charge on a clean
    #    part, where it should be, and keeps the output reviewable on a
    #    busy one.
    med = float(np.median(residual))
    mad = float(np.median(np.abs(residual - med))) or 1.0
    sigma = 1.4826 * mad
    k_sigma = med + sensitivity * sigma
    area_cap = float(np.quantile(residual, 1.0 - max_flag_frac))
    thresh_val = max(k_sigma, area_cap)
    _, mask = cv2.threshold(residual, thresh_val, 255, cv2.THRESH_BINARY)

    # 4. Morphology. Opening removes single-pixel noise; closing joins a
    #    defect that the threshold broke into pieces.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # 5. Connected components + measurement.
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    min_area = max(4, int(min_area_frac * gh * gw))

    regions: list[Region] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])

        comp = labels[y:y + bh, x:x + bw] == i
        inside = float(gray[y:y + bh, x:x + bw][comp].mean())

        # Surround = a dilated ring around the component, same image.
        pad = max(3, int(0.5 * max(bw, bh)))
        y0, y1 = max(0, y - pad), min(gh, y + bh + pad)
        x0, x1 = max(0, x - pad), min(gw, x + bw + pad)
        ring = gray[y0:y1, x0:x1].astype(np.float32).copy()
        ring_mask = np.ones(ring.shape, bool)
        ring_mask[y - y0:y - y0 + bh, x - x0:x - x0 + bw] &= ~comp
        outside = float(ring[ring_mask].mean()) if ring_mask.any() else inside

        inv = 1.0 / scale
        regions.append(Region(
            id=len(regions) + 1,
            x=int(x * inv), y=int(y * inv),
            w=int(bw * inv), h=int(bh * inv),
            area_px=int(area * inv * inv),
            area_frac=round(area / (gh * gw), 7),
            aspect=round(max(bw, bh) / max(1, min(bw, bh)), 2),
            extent=round(area / max(1, bw * bh), 3),
            contrast=round(min(1.0, abs(inside - outside) / 255.0), 4),
            centroid=(round(float(centroids[i][0]) * inv, 1),
                      round(float(centroids[i][1]) * inv, 1)),
            source="classical",
        ))

    regions.sort(key=lambda r: r.contrast * math.sqrt(r.area_px), reverse=True)
    for new_id, r in enumerate(regions[:max_regions], start=1):
        r.id = new_id
    return regions[:max_regions]


def detect_yolo(bgr: np.ndarray, *, weights: str, conf: float = 0.25) -> list[Region]:
    """Optional learned backend. Raises if ultralytics is not installed."""
    from ultralytics import YOLO  # imported lazily: optional dependency

    h, w = bgr.shape[:2]
    model = YOLO(weights)
    out = model.predict(bgr, conf=conf, verbose=False)[0]

    regions: list[Region] = []
    for i, box in enumerate(out.boxes, start=1):
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        regions.append(Region(
            id=i, x=x1, y=y1, w=bw, h=bh,
            area_px=bw * bh,
            area_frac=round(bw * bh / (w * h), 7),
            aspect=round(max(bw, bh) / min(bw, bh), 2),
            extent=1.0,
            contrast=round(float(box.conf[0]), 4),
            centroid=(x1 + bw / 2, y1 + bh / 2),
            source=f"yolo:{out.names[int(box.cls[0])]}",
        ))
    return regions


def detect(bgr: np.ndarray, backend: Backend = "classical", **kw: Any) -> list[Region]:
    if backend == "yolo":
        return detect_yolo(bgr, **kw)
    return detect_classical(bgr, **kw)
