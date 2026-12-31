"""Trigger 2: schedule. Run on a timer; inspect whatever is new.

    python -m triggers.cron --watch ./incoming --out ./reports

Crontab entry, hourly:

    0 * * * * cd /srv/inspection-agent && /usr/bin/python -m triggers.cron \
      --watch /srv/incoming --out /srv/reports >> /var/log/inspection.log 2>&1

This is the same shape as a scheduled task in a hosted assistant: something
outside the process decides *when*, the process decides *what*.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2

from agent import run_inspection
from agent.approval import Approvals

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def already_done(out_dir: Path, image: Path) -> bool:
    return (out_dir / f"{image.stem}.json").exists()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect new images on a schedule.")
    ap.add_argument("--watch", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--backend", default="classical")
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    pending = sorted(p for p in args.watch.iterdir()
                     if p.suffix.lower() in IMAGE_SUFFIXES
                     and not already_done(args.out, p))[:args.limit]

    if not pending:
        print(f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M}] nothing new")
        return 0

    failures = 0
    for path in pending:
        img = cv2.imread(str(path))
        if img is None:
            print(f"  SKIP  {path.name}: unreadable")
            failures += 1
            continue
        approvals = Approvals(job=path.name,
                              path=args.out / "approvals.jsonl")
        try:
            result = run_inspection(img, path.name, backend=args.backend,
                                    approvals=approvals)
        except Exception as exc:                      # noqa: BLE001
            print(f"  ERROR {path.name}: {exc}")
            failures += 1
            continue
        (args.out / f"{path.stem}.json").write_text(
            json.dumps(result.report, indent=2, ensure_ascii=False),
            encoding="utf-8")
        mark = {"PASS": "PASS  ", "FAIL": "FAIL  ", "REVIEW": "REVIEW"}
        print(f"  {mark.get(result.verdict, '?')} {path.name}"
              f"  ({result.turns} turns, {result.seconds}s)")

    print(f"done: {len(pending) - failures} inspected, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
