"""Human approval gate.

Anything the agent cannot decide alone, or any action with a consequence
outside this process, stops here instead of happening.

The default sink is a JSONL file so the repo runs with no infrastructure.
Swap ``Approvals.sink`` for Slack, a queue, or a database row without
touching the agent.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ApprovalRequest:
    id: str
    created_at: str
    job: str
    reason: str
    severity: str
    payload: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Approvals:
    """Collects everything a human must look at.

    ``sink`` is called once per request. Replace it to route somewhere real::

        approvals.sink = lambda r: slack.post(CHANNEL, render(r))
    """

    def __init__(self, job: str, path: str | os.PathLike[str] | None = None):
        self.job = job
        self.path = Path(path or os.getenv("APPROVAL_QUEUE", "approvals.jsonl"))
        self.requests: list[ApprovalRequest] = []
        self.sink: Callable[[ApprovalRequest], None] = self._write_jsonl

    def _write_jsonl(self, req: ApprovalRequest) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(req.as_dict(), ensure_ascii=False) + "\n")

    def request(self, reason: str, severity: str = "review",
                **payload: Any) -> ApprovalRequest:
        req = ApprovalRequest(
            id=uuid.uuid4().hex[:12],
            created_at=_now(),
            job=self.job,
            reason=reason,
            severity=severity,
            payload=payload,
        )
        self.requests.append(req)
        self.sink(req)
        return req

    @property
    def escalated(self) -> bool:
        return bool(self.requests)
