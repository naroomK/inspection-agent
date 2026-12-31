# Inspection Agent

[![tests](https://github.com/naroomK/inspection-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/naroomK/inspection-agent/actions/workflows/tests.yml)

An agent that looks at an image of a manufactured surface, decides what is
a real defect and what is not, and escalates to a human when it should not
decide alone.

It is deliberately small. There is no agent framework here, because an
agent does not need one: it is a loop around the Anthropic API plus some
ordinary Python functions.

**Live demo:** upload an image and watch it work — see `DEMO.md` for the link.

---

## What it does

```
image ──▶ detector ──▶ agent loop ──▶ report
          (measures)   (judges)       PASS / FAIL / REVIEW
                            │
                            └──▶ approval queue (human)
```

The split matters. The **detector measures and never judges**: it returns
candidate regions with area, aspect, extent and local contrast. The
**agent judges and never measures**: it reads those numbers, looks at the
pixels when the numbers are not enough, and classifies each region as
`defect`, `cosmetic`, or `false_positive`.

On a circuit board that means telling a solder void from a drilled hole,
and a scratch from a silkscreen line. The detector fires on all four.

---

## The loop

The whole idea, from `agent/loop.py`:

```python
while True:
    response = client.messages.create(model=..., system=SYSTEM,
                                      tools=SCHEMA, messages=messages)
    messages.append({"role": "assistant", "content": response.content})

    tool_uses = [b for b in response.content if b.type == "tool_use"]
    if not tool_uses:
        break                                    # it is done

    results = [run_tool(b) for b in tool_uses]   # ordinary Python functions
    messages.append({"role": "user", "content": results})
```

That is it. Everything else in this repository is a tool, a trigger, or a
test.

## The tools

| Tool | What it does |
|---|---|
| `list_regions` | Every candidate with its measurements |
| `crop_region` | Returns actual pixels when the numbers are not enough |
| `classify_region` | Records one judgement, with a reason |
| `flag_for_human` | Stops and asks a person; forces verdict `REVIEW` |
| `write_report` | Ends the run |

Each is a plain method on `Toolbox` plus a JSON schema in `agent/tools.py`.
A tool that raises `ToolError` returns the error to the model instead of
crashing the run, so the model can correct itself — there is a test for it.

## The approval gate

Anything with a consequence stops at `agent/approval.py`. The default sink
is a JSONL file so the repo runs with no infrastructure. Point it at a real
destination in one line:

```python
approvals.sink = lambda req: slack.post(CHANNEL, render(req))
```

A run that escalated **cannot** return `PASS`. The rubric says so and
`write_report` enforces it in code rather than trusting the model to
remember. There is a test for that too.

---

## The detector

`agent/detector.py`, backend `classical` — no weights, no download.

Three-scale local anomaly detection: estimate the background with a median
filter, take the residual, threshold at `k · σ` using a MAD-based σ so the
defects do not inflate the estimate of normal variation, clean up with
morphological opening and closing, then measure the connected components.

Three scales because one median window is blind to defects wider than
itself — such a defect *becomes* the median and vanishes from the residual.
A small window, a large window and a coarse downsampled window together
cover a wide range of defect sizes. `test_multiscale_catches_wide_defects`
guards this.

Backend `yolo` swaps in an ultralytics model with the same output schema.
The agent cannot tell which one ran.

On a real production line you would add a golden-template mask so the
detector stops firing on known-good features in the first place. Here it
does fire on them, on purpose, so that the agent's discrimination is
visible.

---

## Running it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...        # the client's key

python examples/run_local.py examples/sample-panel.png --annotate out.png
python examples/run_local.py examples/sample-panel.png --dry   # no key needed
```

### Trigger 1 — HTTP

```bash
uvicorn triggers.api:app --host 0.0.0.0 --port 8080
curl -F file=@board.png http://localhost:8080/inspect
```

### Trigger 2 — schedule

```bash
python -m triggers.cron --watch ./incoming --out ./reports
```

```cron
0 * * * * cd /srv/inspection-agent && python -m triggers.cron \
  --watch /srv/incoming --out /srv/reports >> /var/log/inspection.log 2>&1
```

### Docker

```bash
docker build -t inspection-agent .
docker run -p 8080:8080 -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY inspection-agent
```

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

30 tests. They use a scripted fake client, so the suite needs no API key
and no network.

CI runs them on Python 3.11, 3.12 and 3.13 on every push, then uninstalls
the Anthropic SDK and checks that `--dry` still works - the README promises
the detector runs without a key, and `scripts/check_no_sdk.py` holds it to
that.

---

## Deploying into someone else's system

Three parts. Only the middle one is interesting.

| Part | Where it lives | This repo |
|---|---|---|
| **Trigger** — decides *when* | their cron, webhook, queue, or app | `triggers/` |
| **Agent** — decides *what* | their VM, container, or function | `agent/` |
| **Tools** — the things it can do | their APIs and data | `agent/tools.py` |

The agent runs under the client's own `ANTHROPIC_API_KEY`, in their cloud
account, against their data. Nothing is hosted by the author.

To adapt it to a different inspection problem, change two files: the rubric
in `agent/prompts.py` and the tool list in `agent/tools.py`.

---

## Layout

```
agent/
  loop.py        the agent loop
  tools.py       tool implementations + JSON schemas
  detector.py    three-scale classical CV, optional YOLO
  prompts.py     system prompt and inspection rubric
  approval.py    human approval gate
triggers/
  api.py         FastAPI: POST /inspect
  cron.py        scheduled folder scan
tests/           30 tests, no network needed
scripts/
  check_no_sdk.py  CI guard: detector works with no SDK, no key
examples/
  run_local.py   CLI
```

## Limitations

- The classical backend finds *anomalies*, not named defect classes. For
  named classes, train a model and use the `yolo` backend.
- Severity thresholds in `prompts.py` are generic. On a real line they come
  from the customer's own accept/reject standard.
- Single images only. Multi-view and 3D are not handled.

## Licence

MIT.
