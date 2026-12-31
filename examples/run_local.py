"""Inspect one image from the command line.

    export ANTHROPIC_API_KEY=sk-ant-...
    python examples/run_local.py path/to/board.png

Add --dry to run the detector only, with no API call and no key.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.approval import Approvals                  # noqa: E402
from agent.detector import detect                     # noqa: E402
# `run_inspection` is imported inside main(), so that --dry runs without
# the Anthropic SDK installed and without an API key.


def annotate(img, report, out: Path) -> None:
    colour = {"defect": (0, 0, 255), "cosmetic": (0, 180, 255),
              "false_positive": (120, 120, 120), "unclassified": (0, 255, 255)}
    vis = img.copy()
    for r in report["regions"]:
        rid = r["region_id"]
        box = next((b for b in report.get("_boxes", []) if b["id"] == rid), None)
        if box is None:
            continue
        c = colour.get(r["label"], (0, 255, 255))
        cv2.rectangle(vis, (box["x"], box["y"]),
                      (box["x"] + box["w"], box["y"] + box["h"]), c, 2)
        cv2.putText(vis, f"{rid}:{r['label'][:4]}", (box["x"], box["y"] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    cv2.imwrite(str(out), vis)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--notes", default="")
    ap.add_argument("--backend", default="classical")
    ap.add_argument("--dry", action="store_true",
                    help="detector only; no API call, no key needed")
    ap.add_argument("--annotate", type=Path)
    args = ap.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        print(f"cannot read {args.image}", file=sys.stderr)
        return 2

    if args.dry:
        regions = detect(img, backend=args.backend)
        print(json.dumps([r.as_dict() for r in regions], indent=2))
        return 0

    try:
        from agent import run_inspection
    except ModuleNotFoundError as exc:
        print(f"{exc}. Install the dependencies first:\n"
              f"    pip install -r requirements.txt\n"
              f"Or run the detector alone with --dry, which needs neither "
              f"the SDK nor a key.", file=sys.stderr)
        return 2
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set, so the agent cannot run.\n"
              "Set it, or use --dry to run the detector alone.",
              file=sys.stderr)
        return 2

    approvals = Approvals(job=args.image.name)
    result = run_inspection(img, args.image.name, notes=args.notes,
                            backend=args.backend, approvals=approvals,
                            on_step=lambda k, d: print(
                                f"  [{k}] {d.get('name') or d.get('text','')[:70]}",
                                file=sys.stderr))

    report = dict(result.report)
    report["_boxes"] = [{"id": r.id, "x": r.x, "y": r.y, "w": r.w, "h": r.h}
                        for r in detect(img, backend=args.backend)]
    if args.annotate:
        annotate(img, report, args.annotate)
        print(f"annotated -> {args.annotate}", file=sys.stderr)

    report.pop("_boxes", None)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nverdict {result.verdict} | {result.turns} turns | "
          f"{result.seconds}s | {result.input_tokens}+{result.output_tokens} tokens",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
