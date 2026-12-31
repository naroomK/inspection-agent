import { detect } from "./cv.js";
import { makePanel, PANEL_W, PANEL_H } from "./board.js";

const $ = (id) => document.getElementById(id);
const cvs = $("cv"), ctx = cvs.getContext("2d", { willReadFrequently: true });

const COLOUR = {
  defect: "--defect", cosmetic: "--cosmetic",
  false_positive: "--falsepos", unjudged: "--accent",
};
const css = (v) => getComputedStyle(document.documentElement)
  .getPropertyValue(v).trim() || "#888";

let frame = null;          // {data,width,height,name}
let result = null;         // detector output
let judged = new Map();    // region id -> {label,severity,reason,confidence}
let report = null;
let running = false;

/* ------------------------------------------------------------- rendering */

function drawFrame(highlight = null) {
  if (!frame) return;
  cvs.width = frame.width; cvs.height = frame.height;
  ctx.putImageData(new ImageData(frame.data, frame.width, frame.height), 0, 0);
  if (!result) return;

  ctx.lineJoin = "round";
  ctx.font = "600 13px IBM Plex Mono, monospace";
  for (const r of result.regions) {
    const j = judged.get(r.id);
    const colour = css(COLOUR[j ? j.label : "unjudged"]);
    const pad = 4;
    const x = r.x - pad, y = r.y - pad;
    const w = r.w + pad * 2, h = r.h + pad * 2;

    ctx.lineWidth = highlight === r.id ? 4 : 2;
    ctx.strokeStyle = colour;
    ctx.globalAlpha = highlight && highlight !== r.id ? 0.42 : 1;
    ctx.strokeRect(x, y, w, h);

    const label = String(r.id);
    const tw = ctx.measureText(label).width + 10;
    ctx.fillStyle = colour;
    ctx.fillRect(x, Math.max(0, y - 17), tw, 17);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, x + 5, Math.max(0, y - 17) + 13);
    ctx.globalAlpha = 1;
  }
}

function renderTable() {
  const tb = $("rows");
  tb.textContent = "";
  if (!result || !result.regions.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 10; td.className = "why";
    td.textContent = "No regions above threshold. The surface reads as clean "
      + "at this sensitivity.";
    tr.append(td); tb.append(tr); return;
  }
  for (const r of result.regions) {
    const j = judged.get(r.id);
    const tr = document.createElement("tr");
    tr.dataset.id = r.id;
    const cell = (txt, cls) => {
      const td = document.createElement("td");
      if (cls) td.className = cls;
      td.textContent = txt; tr.append(td); return td;
    };
    cell(r.id);
    const jt = document.createElement("td");
    const pill = document.createElement("span");
    pill.className = "pill p-" + (j ? j.label : "unjudged");
    pill.textContent = j ? j.label.replace("_", " ") : "unjudged";
    jt.append(pill); tr.append(jt);
    const sv = cell(j ? j.severity : "\u2013");
    sv.className = "sev sev-" + (j ? j.severity : "none");
    cell(r.area_px); cell(r.aspect.toFixed(2)); cell(r.extent.toFixed(2));
    cell(r.contrast.toFixed(3)); cell(r.polarity);
    cell(`${r.centroid[0]}, ${r.centroid[1]}`);
    cell(j ? j.reason : "\u2013", "why");

    tr.addEventListener("mouseenter", () => {
      drawFrame(r.id);
      tb.querySelectorAll("tr").forEach((x) => x.classList.remove("sel"));
      tr.classList.add("sel");
    });
    tr.addEventListener("mouseleave", () => {
      drawFrame(); tr.classList.remove("sel");
    });
    tb.append(tr);
  }
}

function renderTiles() {
  $("v-cands").textContent = result ? result.regions.length : 0;
  $("v-ms").textContent = result ? result.meta.ms : "\u2013";
  $("v-thr").textContent = result ? result.meta.threshold.toFixed(1) : "\u2013";
  $("v-thr-s").textContent = result
    ? `\u03c3 = ${result.meta.sigma.toFixed(2)}, cap ${(result.meta.maxFlagFrac * 100).toFixed(0)}% of frame`
    : "grey levels";

  const verdict = report ? report.verdict : null;
  const tile = $("t-verdict");
  tile.className = "tile verdict v-" + (verdict || "IDLE");
  $("v-verdict").textContent = verdict || "\u2013";
  $("v-verdict-s").textContent = verdict
    ? (report.escalated ? "escalated to a human" : "decided by the agent")
    : "agent not run";

  const n = [...judged.values()].filter((j) => j.label === "defect").length;
  $("v-defects").textContent = judged.size ? n : "\u2013";
  $("v-defects-s").textContent = judged.size
    ? `${judged.size} region${judged.size === 1 ? "" : "s"} judged`
    : "after judgement";
}

function renderJson() {
  $("json").textContent = JSON.stringify(report ?? {
    note: "The agent has not run yet. Detector output only.",
    image: frame ? { name: frame.name, width: frame.width, height: frame.height } : null,
    detector: result ? result.meta : null,
    regions: result ? result.regions : [],
  }, null, 2);
}

function renderAll() { drawFrame(); renderTable(); renderTiles(); renderJson(); }

/* ----------------------------------------------------------- agent trace */

function step(kind, title, detail) {
  const rail = $("rail");
  if (rail.querySelector(".placeholder")) rail.textContent = "";
  const row = document.createElement("div");
  row.className = "step " + kind;
  const dot = document.createElement("div");
  dot.className = "dot";
  dot.textContent = kind === "tool" ? "fn" : kind === "flag" ? "!" : "\u00b7\u00b7";
  const txt = document.createElement("div");
  txt.className = "txt";
  const b = document.createElement("b");
  b.textContent = title;
  txt.append(b);
  if (detail) {
    const d = document.createElement("div");
    d.className = "args"; d.textContent = detail;
    txt.append(d);
  }
  row.append(dot, txt);
  rail.append(row);
  rail.scrollTop = rail.scrollHeight;
  return txt;
}

function showError(msg) {
  const box = document.createElement("div");
  box.className = "err"; box.textContent = msg;
  $("summary").append(box);
}

/* -------------------------------------------------------------- detection */

function runDetector() {
  if (!frame) return;
  judged = new Map(); report = null;
  $("summary").textContent = "";
  result = detect(frame.data, frame.width, frame.height,
                  { sensitivity: parseFloat($("sens").value) });
  renderAll();
}

async function loadImageFile(file) {
  const bmp = await createImageBitmap(file);
  const max = 1400;
  const s = Math.min(1, max / Math.max(bmp.width, bmp.height));
  const w = Math.max(32, Math.round(bmp.width * s));
  const h = Math.max(32, Math.round(bmp.height * s));
  const off = document.createElement("canvas");
  off.width = w; off.height = h;
  const oc = off.getContext("2d", { willReadFrequently: true });
  oc.drawImage(bmp, 0, 0, w, h);
  // ImageData exposes data/width/height as prototype accessors, so a
  // spread copies none of them. Read the fields explicitly.
  const id = oc.getImageData(0, 0, w, h);
  frame = { data: id.data, width: w, height: h, name: file.name };
  $("frame-name").textContent = `${file.name} \u2014 ${w}\u00d7${h}`;
  $("rail").textContent = "";
  $("rail").innerHTML = '<p class="placeholder">New frame measured. '
    + 'Press <b>Run the agent</b> to have it judged.</p>';
  runDetector();
}

function loadSample() {
  const p = makePanel();
  frame = { data: p.data, width: p.width, height: p.height,
            name: "machined-panel.png" };
  $("frame-name").textContent = `sample panel \u2014 ${PANEL_W}\u00d7${PANEL_H}`;
  runDetector();
}

/* ------------------------------------------------------------ the agent */

const SYSTEM = `You are an automated visual inspection agent for manufactured
surfaces: machined and coated panels, circuit boards, wafers, moulded parts.

A detector has already found candidate regions. It measures; it does not
judge. The judgement is yours.

You are given images. Image 1 is the whole frame with every candidate region
outlined and numbered. The images after it are close-ups of individual
regions, named in the message.

CLASSIFY every region with exactly one label:
  defect          a real flaw: crack, pit, void, scratch, contamination,
                  short, missing or misplaced feature.
  cosmetic        real but harmless: light scuffing, discolouration, a mark
                  outside any functional area.
  false_positive  not a flaw: a drilled hole, a pad, a fiducial, a stamped
                  marking, a reflection, image noise, a compression artefact.

and a severity: critical (cannot ship), major (rework first), minor (record
and ship), or none (for cosmetic and false_positive).

MEASUREMENT GUIDE, which you may override if the pixels say otherwise:
- contrast below 0.05 is usually sensor noise or compression.
- aspect above 6 with low extent suggests a scratch, not a void.
- extent above 0.75 with aspect near 1.0 is a circle: often a drilled hole
  or a pad, there by design.
- regions in a straight line at even spacing are usually by design.

ESCALATE with flag_for_human when any of these holds:
- you label anything critical;
- you are unsure between defect and false_positive on a region whose
  area_frac exceeds 0.005;
- the image is too blurred, dark or cropped to judge;
- more than 8 regions come back as defects, which usually means the detector
  is mistuned rather than the part being that bad.

VERDICT: PASS when nothing exceeds minor. FAIL on any critical, or three or
more major. REVIEW for anything escalated or in between. A run you escalated
cannot PASS.

Call region_detail only when you need a measurement you were not given.
Finish by calling submit_report exactly once, covering every region.
Never invent a region that was not listed. Say plainly when you cannot tell.`;

function toBlob(canvas) {
  return new Promise((res) => canvas.toBlob(res, "image/png"));
}

async function cropBlob(r, pad = 26) {
  const x0 = Math.max(0, r.x - pad), y0 = Math.max(0, r.y - pad);
  const x1 = Math.min(frame.width, r.x + r.w + pad);
  const y1 = Math.min(frame.height, r.y + r.h + pad);
  let w = Math.max(1, x1 - x0), h = Math.max(1, y1 - y0);
  const src = document.createElement("canvas");
  src.width = frame.width; src.height = frame.height;
  src.getContext("2d").putImageData(
    new ImageData(frame.data, frame.width, frame.height), 0, 0);
  const scale = Math.min(6, Math.max(1, 190 / Math.max(w, h)));
  const out = document.createElement("canvas");
  out.width = Math.round(w * scale); out.height = Math.round(h * scale);
  const oc = out.getContext("2d");
  oc.imageSmoothingEnabled = false;
  oc.drawImage(src, x0, y0, w, h, 0, 0, out.width, out.height);
  return toBlob(out);
}

async function runAgent() {
  if (running || !result) return;
  running = true;
  $("btn-run").disabled = true;
  $("agent-note").textContent = "starting";
  $("rail").textContent = "";
  $("summary").textContent = "";
  judged = new Map(); report = null; renderAll();

  const sample = await window.claude?.use?.("sample");
  if (!sample) {
    showError("Claude is not reachable from this page for this viewer, so the "
      + "judgement step cannot run. The detector output above is complete and "
      + "unaffected.");
    $("agent-note").textContent = "unavailable";
    $("btn-run").disabled = false; running = false;
    return;
  }

  if (!result.regions.length) {
    showError("Nothing to judge: the detector found no regions above "
      + "threshold. Lower the sensitivity or try another image.");
    $("agent-note").textContent = "nothing to judge";
    $("btn-run").disabled = false; running = false;
    return;
  }

  let images = [];
  let legend = "No images are attached.";
  try {
    const limits = await sample.limits();
    if (limits?.images) {
      drawFrame();
      images.push(await toBlob(cvs));
      const picks = result.regions.slice(0, 6);
      for (const r of picks) images.push(await cropBlob(r));
      legend = `Image 1 is the whole frame, each candidate outlined and `
        + `numbered. Images 2 to ${images.length} are close-ups of regions `
        + `${picks.map((r) => r.id).join(", ")}, in that order.`;
      images = images.filter(Boolean);
    }
  } catch { images = []; }

  const escalations = [];
  const tools = [
    {
      name: "region_detail",
      description: "Full measurements for one region, plus its nearest "
        + "neighbours, which helps tell a regular pattern from a stray mark.",
      inputSchema: {
        type: "object",
        properties: { region_id: { type: "integer" } },
        required: ["region_id"],
      },
      execute: ({ region_id }) => {
        const r = result.regions.find((x) => x.id === region_id);
        step("tool", "region_detail", `region ${region_id}`);
        if (!r) return { error: `no region ${region_id}` };
        const others = result.regions.filter((x) => x.id !== r.id)
          .map((x) => ({
            id: x.id,
            dx: x.centroid[0] - r.centroid[0],
            dy: x.centroid[1] - r.centroid[1],
            dist: Math.round(Math.hypot(x.centroid[0] - r.centroid[0],
                                        x.centroid[1] - r.centroid[1])),
          }))
          .sort((a, b) => a.dist - b.dist).slice(0, 4);
        return { region: r, nearest: others,
                 frame: { width: frame.width, height: frame.height } };
      },
    },
    {
      name: "flag_for_human",
      description: "Stop and ask a person. Forces the verdict to REVIEW.",
      inputSchema: {
        type: "object",
        properties: {
          reason: { type: "string" },
          severity: { type: "string", enum: ["critical", "review"] },
          region_ids: { type: "array", items: { type: "integer" } },
        },
        required: ["reason"],
      },
      execute: (a) => {
        escalations.push(a);
        step("flag", "flag_for_human", a.reason);
        return { ok: true, note: "Queued for a human. Verdict is now REVIEW." };
      },
    },
    {
      name: "submit_report",
      description: "Finish the run. Call exactly once, covering every region.",
      inputSchema: {
        type: "object",
        properties: {
          verdict: { type: "string", enum: ["PASS", "FAIL", "REVIEW"] },
          summary: { type: "string" },
          recommended_action: { type: "string" },
          regions: {
            type: "array",
            items: {
              type: "object",
              properties: {
                region_id: { type: "integer" },
                label: { type: "string",
                  enum: ["defect", "cosmetic", "false_positive"] },
                severity: { type: "string",
                  enum: ["critical", "major", "minor", "none"] },
                reason: { type: "string" },
                confidence: { type: "number" },
              },
              required: ["region_id", "label", "severity", "reason"],
            },
          },
        },
        required: ["verdict", "summary", "recommended_action", "regions"],
      },
      execute: (a) => {
        step("tool", "submit_report",
             `${a.verdict} \u2014 ${a.regions.length} region(s) judged`);
        for (const r of a.regions) judged.set(r.region_id, r);
        // The rubric says an escalated run cannot pass. Enforced here, not
        // left to the model to remember.
        const verdict = escalations.length ? "REVIEW" : a.verdict;
        report = {
          image: frame.name, verdict,
          verdict_as_submitted: a.verdict,
          escalated: escalations.length > 0,
          summary: a.summary,
          recommended_action: a.recommended_action,
          regions: result.regions.map((r) => ({
            ...r, ...(judged.get(r.id) ?? {
              label: "unjudged", severity: "none", reason: "", confidence: 0 }),
          })),
          escalations,
          detector: result.meta,
        };
        renderAll();
        return { ok: true, verdict };
      },
    },
  ];

  const prompt = [
    `Inspect \`${frame.name}\` (${frame.width}\u00d7${frame.height}).`,
    legend,
    `The detector returned ${result.regions.length} candidate region(s). `
    + `Threshold ${result.meta.threshold} grey levels at `
    + `\u03c3 ${result.meta.sigma}; the frame was flat-fielded first, so a `
    + `lighting gradient should not appear as a region.`,
    "Measurements:",
    JSON.stringify(result.regions, null, 1),
    "Judge every region, then call submit_report.",
  ].join("\n\n");

  let live = null;
  try {
    $("agent-note").textContent = "thinking";
    await sample([{ role: "user", content: prompt }], {
      system: SYSTEM,
      tools,
      images,
      modelTier: "complex",
      onText: ({ text }) => {
        if (!live) live = step("say", "reasoning", "");
        live.querySelector(".args").textContent = text;
        $("rail").scrollTop = $("rail").scrollHeight;
      },
    });
    if (!report) {
      showError("The agent finished without calling submit_report, so no "
        + "verdict was recorded. Nothing is marked as passing.");
    }
    $("agent-note").textContent = report ? report.verdict.toLowerCase() : "no verdict";
  } catch (e) {
    const code = e?.code ?? "";
    showError(code === "not_granted"
      ? "This viewer has not granted the page permission to ask Claude. The "
        + "detector output above is unaffected."
      : code === "rate_limited"
      ? "Rate limited. Wait a moment and run it again."
      : `The agent call failed: ${e?.message ?? e}`);
    $("agent-note").textContent = "failed";
  } finally {
    renderAll();
    $("btn-run").disabled = false;
    running = false;
  }
}

/* --------------------------------------------------------------- wiring */

$("btn-sample").addEventListener("click", () => { loadSample(); });
$("btn-run").addEventListener("click", runAgent);
$("file").addEventListener("change", (e) => {
  const f = e.target.files?.[0]; if (f) loadImageFile(f);
});
$("sens").addEventListener("input", (e) => {
  $("sens-out").textContent = parseFloat(e.target.value).toFixed(1) + "\u03c3";
});
$("sens").addEventListener("change", runDetector);

const stage = $("stage");
for (const ev of ["dragenter", "dragover"]) {
  stage.addEventListener(ev, (e) => {
    e.preventDefault(); stage.classList.add("over");
  });
}
for (const ev of ["dragleave", "drop"]) {
  stage.addEventListener(ev, (e) => {
    e.preventDefault(); stage.classList.remove("over");
  });
}
stage.addEventListener("drop", (e) => {
  const f = e.dataTransfer?.files?.[0];
  if (f && f.type.startsWith("image/")) loadImageFile(f);
});

$("btn-copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText($("json").textContent);
    $("btn-copy").textContent = "Copied";
    setTimeout(() => { $("btn-copy").textContent = "Copy"; }, 1400);
  } catch { $("btn-copy").textContent = "Press \u2318C"; }
});

$("foot").innerHTML =
  'The detector is <code>cv.js</code>: flat-field by a least-squares quadratic, '
  + 'median background at three scales, MAD threshold with a cap on the share of '
  + 'the frame that may be flagged, morphological opening then closing, '
  + 'connected components, then measurement. No model weights and no network. '
  + 'The judgement step is the only part that calls Claude. '
  + 'The same pipeline in Python, with the agent loop, the approval queue and '
  + 'the HTTP and cron triggers, is in the accompanying repository.';

loadSample();
