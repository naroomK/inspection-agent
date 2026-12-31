"""The agent's tools.

Each tool is an ordinary Python function plus a JSON schema describing it
to Claude.  ``Toolbox`` holds the state for one inspection run so the
functions stay small and testable.

This is the whole of the "how do I make an agent" question: write normal
functions, describe them, and let the model choose when to call them.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import cv2
import numpy as np

from .approval import Approvals
from .detector import Region, detect


class ToolError(Exception):
    """Raised inside a tool. Returned to the model as an error result so it
    can recover, rather than killing the run."""


class Toolbox:
    def __init__(self, image: np.ndarray, image_name: str,
                 approvals: Approvals, backend: str = "classical", **det_kw: Any):
        self.image = image
        self.image_name = image_name
        self.approvals = approvals
        self.regions: list[Region] = detect(image, backend=backend, **det_kw)
        self.by_id = {r.id: r for r in self.regions}
        self.classified: dict[int, dict[str, Any]] = {}
        self.report: dict[str, Any] | None = None
        self.trace: list[dict[str, Any]] = []

    # ---------------------------------------------------------------- tools

    def list_regions(self) -> dict[str, Any]:
        h, w = self.image.shape[:2]
        return {
            "image": {"name": self.image_name, "width": w, "height": h},
            "count": len(self.regions),
            "regions": [r.as_dict() for r in self.regions],
        }

    def crop_region(self, region_id: int, pad: int = 24) -> list[dict[str, Any]]:
        r = self.by_id.get(int(region_id))
        if r is None:
            raise ToolError(
                f"No region {region_id}. Valid ids: {sorted(self.by_id)}")
        h, w = self.image.shape[:2]
        y0, y1 = max(0, r.y - pad), min(h, r.y + r.h + pad)
        x0, x1 = max(0, r.x - pad), min(w, r.x + r.w + pad)
        crop = self.image[y0:y1, x0:x1]

        # Upscale tiny crops so the model actually has pixels to look at.
        if max(crop.shape[:2]) < 160:
            f = 160 / max(1, max(crop.shape[:2]))
            crop = cv2.resize(crop, None, fx=f, fy=f,
                              interpolation=cv2.INTER_NEAREST)

        ok, buf = cv2.imencode(".png", crop)
        if not ok:
            raise ToolError("failed to encode crop")
        return [
            {"type": "text",
             "text": f"Region {r.id} at ({r.x},{r.y}) {r.w}x{r.h}px, "
                     f"with {pad}px of surround."},
            {"type": "image",
             "source": {"type": "base64", "media_type": "image/png",
                        "data": base64.b64encode(buf.tobytes()).decode()}},
        ]

    def classify_region(self, region_id: int, label: str, severity: str,
                        reason: str, confidence: float = 0.0) -> dict[str, Any]:
        rid = int(region_id)
        if rid not in self.by_id:
            raise ToolError(f"No region {rid}.")
        if label not in {"defect", "cosmetic", "false_positive"}:
            raise ToolError(f"Bad label {label!r}.")
        if severity not in {"critical", "major", "minor", "none"}:
            raise ToolError(f"Bad severity {severity!r}.")
        self.classified[rid] = {
            "region_id": rid, "label": label, "severity": severity,
            "reason": reason, "confidence": float(confidence),
        }
        return {"ok": True, "classified": len(self.classified),
                "remaining": [i for i in self.by_id if i not in self.classified]}

    def flag_for_human(self, reason: str, severity: str = "review",
                       region_ids: list[int] | None = None) -> dict[str, Any]:
        req = self.approvals.request(
            reason=reason, severity=severity,
            image=self.image_name, region_ids=region_ids or [],
        )
        return {"ok": True, "approval_id": req.id,
                "note": "A human will review this. The verdict is now REVIEW."}

    def write_report(self, verdict: str, summary: str,
                     recommended_action: str) -> dict[str, Any]:
        if verdict not in {"PASS", "FAIL", "REVIEW"}:
            raise ToolError(f"Bad verdict {verdict!r}.")
        if self.approvals.escalated and verdict != "REVIEW":
            # The rubric says so; enforce it in code rather than hoping.
            verdict = "REVIEW"
        self.report = {
            "image": self.image_name,
            "verdict": verdict,
            "summary": summary,
            "recommended_action": recommended_action,
            "regions": [self.classified.get(r.id, {
                "region_id": r.id, "label": "unclassified",
                "severity": "none", "reason": "", "confidence": 0.0})
                for r in self.regions],
            "escalations": [r.as_dict() for r in self.approvals.requests],
            "detector": {
                "backend": self.regions[0].source if self.regions else "classical",
                "candidates": len(self.regions),
            },
        }
        return {"ok": True, "verdict": verdict}

    # ------------------------------------------------------------ dispatch

    def call(self, name: str, args: dict[str, Any]) -> Any:
        fn = getattr(self, name, None)
        if fn is None or name not in {t["name"] for t in SCHEMA}:
            raise ToolError(f"No tool named {name!r}.")
        result = fn(**args)
        self.trace.append({"tool": name, "input": args,
                           "ok": True,
                           "output": result if not isinstance(result, list)
                           else "<image>"})
        return result


SCHEMA: list[dict[str, Any]] = [
    {
        "name": "list_regions",
        "description": "Every candidate region the detector found, with its "
                       "measurements. Call this first.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "crop_region",
        "description": "Look at the pixels of one region, with surrounding "
                       "context. Use when the numbers are not enough.",
        "input_schema": {
            "type": "object",
            "properties": {
                "region_id": {"type": "integer"},
                "pad": {"type": "integer",
                        "description": "Pixels of surround. Default 24."},
            },
            "required": ["region_id"],
        },
    },
    {
        "name": "classify_region",
        "description": "Record your judgement for one region. Call once per "
                       "region.",
        "input_schema": {
            "type": "object",
            "properties": {
                "region_id": {"type": "integer"},
                "label": {"type": "string",
                          "enum": ["defect", "cosmetic", "false_positive"]},
                "severity": {"type": "string",
                             "enum": ["critical", "major", "minor", "none"]},
                "reason": {"type": "string",
                           "description": "One sentence, citing the "
                                          "measurement or what you saw."},
                "confidence": {"type": "number",
                               "description": "0..1, your own confidence."},
            },
            "required": ["region_id", "label", "severity", "reason"],
        },
    },
    {
        "name": "flag_for_human",
        "description": "Stop and ask a person. Use for anything critical, "
                       "ambiguous, or unjudgeable. This forces verdict REVIEW.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
                "severity": {"type": "string",
                             "enum": ["critical", "review"]},
                "region_ids": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["reason"],
        },
    },
    {
        "name": "write_report",
        "description": "Finish the run. Call exactly once, last.",
        "input_schema": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string",
                            "enum": ["PASS", "FAIL", "REVIEW"]},
                "summary": {"type": "string",
                            "description": "2-4 sentences for a human reader."},
                "recommended_action": {"type": "string"},
            },
            "required": ["verdict", "summary", "recommended_action"],
        },
    },
]
