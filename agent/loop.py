"""The agent loop.

This is the whole thing. Everything else in the repo is a tool, a trigger,
or a test.

    send messages -> Claude replies
                  -> if it asked for tools, run them
                  -> append the results, send again
                  -> repeat until it stops asking

That is what an "AI agent" is. There is no framework here and none is
needed.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from anthropic import Anthropic

from .approval import Approvals
from .prompts import SYSTEM, user_prompt
from .tools import SCHEMA, Toolbox, ToolError

DEFAULT_MODEL = os.getenv("INSPECTION_MODEL", "claude-sonnet-5-6")
MAX_TURNS = int(os.getenv("INSPECTION_MAX_TURNS", "16"))


@dataclass
class RunResult:
    report: dict[str, Any] | None
    trace: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    stopped_because: str = "complete"
    seconds: float = 0.0

    @property
    def verdict(self) -> str:
        return (self.report or {}).get("verdict", "REVIEW")


def run_inspection(
    image: np.ndarray,
    image_name: str = "image",
    *,
    client: Anthropic | None = None,
    model: str = DEFAULT_MODEL,
    notes: str = "",
    backend: str = "classical",
    approvals: Approvals | None = None,
    on_step: Callable[[str, dict[str, Any]], None] | None = None,
    **detector_kwargs: Any,
) -> RunResult:
    """Inspect one image and return a structured report.

    ``client`` is injectable so tests can run without network or an API key.
    ``on_step`` is called as the run proceeds, for logging or a live UI.
    """
    started = time.monotonic()
    client = client or Anthropic()          # reads ANTHROPIC_API_KEY
    approvals = approvals or Approvals(job=image_name)
    box = Toolbox(image, image_name, approvals,
                  backend=backend, **detector_kwargs)

    messages: list[dict[str, Any]] = [{
        "role": "user",
        "content": user_prompt(image_name, len(box.regions), notes),
    }]

    result = RunResult(report=None)

    for turn in range(1, MAX_TURNS + 1):
        result.turns = turn

        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=SYSTEM,
            tools=SCHEMA,
            messages=messages,
        )
        usage = getattr(response, "usage", None)
        if usage is not None:
            result.input_tokens += getattr(usage, "input_tokens", 0) or 0
            result.output_tokens += getattr(usage, "output_tokens", 0) or 0

        messages.append({"role": "assistant", "content": response.content})

        tool_uses = [b for b in response.content
                     if getattr(b, "type", None) == "tool_use"]

        for block in response.content:
            if getattr(block, "type", None) == "text" and block.text.strip():
                result.trace.append({"kind": "thinking", "text": block.text})
                if on_step:
                    on_step("thinking", {"text": block.text})

        if not tool_uses:
            # No tools requested: the model is done talking.
            result.stopped_because = "complete"
            break

        tool_results: list[dict[str, Any]] = []
        for block in tool_uses:
            if on_step:
                on_step("tool", {"name": block.name, "input": block.input})
            try:
                out = box.call(block.name, dict(block.input))
                content = out if isinstance(out, list) else _json(out)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": content,
                })
                result.trace.append({"kind": "tool", "name": block.name,
                                     "input": dict(block.input), "ok": True})
            except ToolError as exc:
                # Hand the error back; the model usually fixes itself.
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": f"Error: {exc}",
                    "is_error": True,
                })
                result.trace.append({"kind": "tool", "name": block.name,
                                     "input": dict(block.input),
                                     "ok": False, "error": str(exc)})

        messages.append({"role": "user", "content": tool_results})

        if box.report is not None:
            result.stopped_because = "report_written"
            break
    else:
        result.stopped_because = "max_turns"
        approvals.request(
            reason=f"Agent did not finish within {MAX_TURNS} turns.",
            severity="review", image=image_name,
        )

    result.report = box.report
    if result.report is None:
        # Never return "nothing happened" as a pass.
        result.report = {
            "image": image_name,
            "verdict": "REVIEW",
            "summary": "The agent did not produce a report.",
            "recommended_action": "Inspect this part manually.",
            "regions": [r.as_dict() for r in box.regions],
            "escalations": [r.as_dict() for r in approvals.requests],
            "detector": {"backend": backend, "candidates": len(box.regions)},
        }
    result.seconds = round(time.monotonic() - started, 2)
    return result


def _json(obj: Any) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False, default=str)
