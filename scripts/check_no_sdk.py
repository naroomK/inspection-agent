"""Check the detector path works with no Anthropic SDK and no API key.

Run after `pip uninstall anthropic`. Guards the promise in the README that
`--dry` needs neither a key nor the SDK: the import chain must not drag
`agent.loop` in. A plain unit test cannot cover this, because the test
suite itself imports the loop.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def make_panel(path: Path) -> None:
    import cv2
    import numpy as np

    rng = np.random.default_rng(7)
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = np.hypot((xx - w * 0.38) / (w * 0.80), (yy - h * 0.30) / (h * 0.85))
    base = 168.0 - 46.0 * rad ** 2
    base += 3.2 * np.sin(yy * 0.9 + 2.0 * np.sin(xx * 0.012))
    base += rng.normal(0, 1.8, (h, w))
    img = cv2.cvtColor(np.clip(base, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.line(img, (180, 200), (320, 232), (52, 52, 52), 3)
    cv2.circle(img, (470, 300), 13, (38, 38, 38), -1)
    cv2.ellipse(img, (140, 390), (22, 11), 25, 0, 360, (232, 232, 232), -1)
    cv2.imwrite(str(path), img)


def main() -> int:
    try:
        import anthropic  # noqa: F401
    except ModuleNotFoundError:
        pass
    else:
        print("The Anthropic SDK is still installed; this check is not "
              "testing what it claims to.", file=sys.stderr)
        return 2

    panel = ROOT / "examples" / "sample-panel.png"
    if not panel.exists():
        make_panel(panel)

    out = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "run_local.py"),
         str(panel), "--dry"],
        capture_output=True, text=True, cwd=ROOT)
    if out.returncode != 0:
        print("--dry failed without the SDK:\n" + out.stderr, file=sys.stderr)
        return 1

    regions = json.loads(out.stdout)
    if len(regions) != 3:
        print(f"expected the 3 planted defects, got {len(regions)}",
              file=sys.stderr)
        print(json.dumps(regions, indent=2), file=sys.stderr)
        return 1

    print(f"OK: {len(regions)} regions found with no SDK and no API key")
    return 0


if __name__ == "__main__":
    sys.exit(main())
