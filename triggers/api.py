"""Trigger 1: HTTP. A client's system calls this when it has an image.

    uvicorn triggers.api:app --host 0.0.0.0 --port 8080

POST /inspect   multipart file upload -> JSON report
POST /webhook   JSON {"image_url": ...} style hook -> JSON report
GET  /healthz   liveness
"""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from agent import run_inspection
from agent.approval import Approvals

app = FastAPI(title="Inspection Agent", version="0.1.0")

MAX_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(12 * 1024 * 1024)))


def _decode(raw: bytes) -> np.ndarray:
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"Image larger than {MAX_BYTES} bytes.")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Not a readable image.")
    return img


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/inspect")
async def inspect(
    file: UploadFile = File(...),
    notes: str = Form(""),
    backend: str = Form("classical"),
) -> dict[str, Any]:
    img = _decode(await file.read())
    name = file.filename or "upload"
    approvals = Approvals(job=name)
    result = run_inspection(img, name, notes=notes,
                            backend=backend, approvals=approvals)
    return {
        "report": result.report,
        "verdict": result.verdict,
        "escalated": approvals.escalated,
        "turns": result.turns,
        "seconds": result.seconds,
        "tokens": {"in": result.input_tokens, "out": result.output_tokens},
    }
