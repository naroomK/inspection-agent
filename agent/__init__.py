"""Inspection agent.

``detect`` and the approval queue import cleanly on their own. The agent
loop needs the Anthropic SDK, so it is loaded on first use rather than at
import time - that way the detector, the tests and ``run_local.py --dry``
work in an environment that has only OpenCV.
"""

from .approval import Approvals, ApprovalRequest
from .detector import detect, Region

__all__ = ["run_inspection", "RunResult", "Approvals", "ApprovalRequest",
           "detect", "Region"]
__version__ = "0.1.0"


def __getattr__(name):                       # PEP 562
    if name in {"run_inspection", "RunResult"}:
        from . import loop
        return getattr(loop, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
