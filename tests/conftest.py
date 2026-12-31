"""Test fixtures: a synthetic board and a fake Claude.

Neither network nor an API key is needed to run this suite.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pytest


# ------------------------------------------------------------------ image

def make_board(w: int = 640, h: int = 480, seed: int = 7) -> np.ndarray:
    """A machined/coated panel with an illumination gradient and three
    planted defects.

    The gradient is deliberate: it is what a median background model is
    supposed to absorb, and a detector that reports it as a defect is
    broken.
    """
    rng = np.random.default_rng(seed)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Off-centre illumination falloff, as from a single light source.
    rad = np.hypot((xx - w * 0.38) / (w * 0.80), (yy - h * 0.30) / (h * 0.85))
    base = 168.0 - 46.0 * rad ** 2

    # Faint directional brushing from machining.
    base += 3.2 * np.sin(yy * 0.9 + 2.0 * np.sin(xx * 0.012))
    base += rng.normal(0, 1.8, (h, w))                      # sensor noise

    img = cv2.cvtColor(np.clip(base, 0, 255).astype(np.uint8),
                       cv2.COLOR_GRAY2BGR)

    # Planted defects, returned below so tests can assert they were found.
    cv2.line(img, (180, 200), (320, 232), (52, 52, 52), 3)        # scratch
    cv2.circle(img, (470, 300), 13, (38, 38, 38), -1)             # pit
    cv2.ellipse(img, (140, 390), (22, 11), 25, 0, 360,
                (232, 232, 232), -1)                              # deposit
    return img


DEFECT_SITES = [(250, 216), (470, 300), (140, 390)]


@pytest.fixture
def board() -> np.ndarray:
    return make_board()


@pytest.fixture
def blank() -> np.ndarray:
    img = np.full((480, 640, 3), (40, 90, 40), np.uint8)
    return img


# ------------------------------------------------------------- fake Claude

@dataclass
class _Block:
    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict[str, Any] | None = None


@dataclass
class _Usage:
    input_tokens: int = 100
    output_tokens: int = 50


@dataclass
class _Response:
    content: list[_Block]
    usage: _Usage


class FakeMessages:
    """Replays a scripted set of turns. Each turn is a list of blocks."""

    def __init__(self, script: list[list[_Block]]):
        self.script = script
        self.calls: list[dict[str, Any]] = []

    def create(self, **kw: Any) -> _Response:
        self.calls.append(kw)
        i = min(len(self.calls) - 1, len(self.script) - 1)
        return _Response(content=self.script[i], usage=_Usage())


class FakeClient:
    def __init__(self, script: list[list[_Block]]):
        self.messages = FakeMessages(script)


def tool(name: str, **inp: Any) -> _Block:
    return _Block(type="tool_use", id=f"tu_{name}_{len(inp)}",
                  name=name, input=inp)


def text(s: str) -> _Block:
    return _Block(type="text", text=s)
