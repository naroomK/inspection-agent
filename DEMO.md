# Live demo

**https://claude.ai/artifact/Luo3GMVRxcaUZDThxyNEKF**

Upload any image, or use the built-in machined panel. The page runs the
same pipeline as `agent/detector.py`, written in JavaScript so it executes
in the browser with no server:

| Page file | Repo equivalent |
|---|---|
| `cv.js` | `agent/detector.py` |
| `board.js` | the panel fixture in `tests/conftest.py` |
| the system prompt in `app.js` | `agent/prompts.py` |
| the three tools in `app.js` | `agent/tools.py` |

The page is a demonstration. The repository is the deliverable: it has the
agent loop, the approval queue, the HTTP and cron triggers, the Dockerfile
and the tests.

One difference worth knowing: in the page the agent loop is run by the host
for the browser. In the repository the loop is `agent/loop.py`, about forty
lines, and it is yours to read and change.
