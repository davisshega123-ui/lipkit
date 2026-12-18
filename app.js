// lipkit: phone lip reader. Camera -> MediaPipe mouth crop -> Auto-AVSR (ONNX, on this phone) -> optional small local LLM smoothing.
import { FaceLandmarker, FilesetResolver, DrawingUtils } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
ort.env.wasm.numThreads = 1; // GitHub Pages cannot send the headers threads need

const $ = (id) => document.getElementById(id);
const v = $("v"), ov = $("ov"), st = $("st");
const FPS = 25, SIDE = 88, MOUTH_SCALE = 1.75; // model frame rate, crop size, crop side / mouth width (tune on real video)
const PRE = 6, MIN_FRAMES = 12, MAX_FRAMES = 200, END_PAUSE = 700; // frames kept before speech, shortest/longest utterance, ms of stillness that ends one
const SOS_EOS = 5048;

let lmk, stream = null, enc = null, dec = null, tokens = null, llm = null;
let facing = "user", mode = localStorage.mode || "clean", listening = false, camBusy = false, busy = "";
let mv = 0, prevGeo = null, lastMove = 0, lastSample = 0, moveRun = 0;
let pre = [], utt = null, queue = [];

// ---------- model storage (IndexedDB keeps the 300 MB file on the phone) ----------
const idb = () => new Promise((res, rej) => { const r = indexedDB.open("lipkit", 1); r.onupgradeneeded = () => r.result.createObjectStore("kv"); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
const kv = async (mode, fn) => { const d = await idb(); return new Promise((res, rej) => { const t = d.transaction("kv", mode), q = fn(t.objectStore("kv")); t.oncomplete = () => res(q?.result); t.onerror = () => rej(t.error); }); };

async function loadModel(blob) {
  busy = "loading model…"; caption();
  const hl = new DataView(await blob.slice(0, 8).arrayBuffer());
  if (new TextDecoder().decode(await blob.slice(0, 4).arrayBuffer()) !== "LIPM") throw new Error("not a lipmodel.bin file");
  const n = hl.getUint32(4, true), meta = JSON.parse(await blob.slice(8, 8 + n).text()), base = 8 + n;
  const part = async ([o, l]) => new Uint8Array(await blob.slice(base + o, base + o + l).arrayBuffer());
  const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  enc = await ort.InferenceSession.create(await part(meta.enc), opts);
  dec = await ort.InferenceSession.create(await part(meta.dec), opts);
  tokens = meta.tokens;
  $("mstat").innerHTML = "<small>model loaded ✓ (stays on this phone)</small>";
  busy = "";
}

// ---------- mouth crop in the shape the model was trained on ----------
const cc = document.createElement("canvas"); cc.width = cc.height = SIDE;
const cx = cc.getContext("2d", { willReadFrequently: true });
function mouthCrop(lm, w, h) {
  const a = [lm[61].x * w, lm[61].y * h], b = [lm[291].x * w, lm[291].y * h];
  const mx = (lm[13].x + lm[14].x + lm[61].x + lm[291].x) / 4 * w, my = (lm[13].y + lm[14].y + lm[61].y + lm[291].y) / 4 * h;
  const mw = Math.hypot(b[0] - a[0], b[1] - a[1]), ang = Math.atan2(b[1] - a[1], b[0] - a[0]), k = SIDE / (mw * MOUTH_SCALE);
  cx.setTransform(1, 0, 0, 1, 0, 0); cx.clearRect(0, 0, SIDE, SIDE);
  cx.translate(SIDE / 2, SIDE / 2); cx.rotate(-ang); cx.scale(k, k); cx.translate(-mx, -my);
  cx.drawImage(v, 0, 0);
  const px = cx.getImageData(0, 0, SIDE, SIDE).data, g = new Float32Array(SIDE * SIDE);
  for (let i = 0; i < g.length; i++) g[i] = ((0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2]) / 255 - 0.421) / 0.165;
  return g;
}
function showCrop(g) {
  const c = $("crop").getContext("2d"), im = c.createImageData(SIDE, SIDE);
  for (let i = 0; i < g.length; i++) { const x = Math.max(0, Math.min(255, (g[i] * 0.165 + 0.421) * 255)); im.data.set([x, x, x, 255], 4 * i); }
  c.putImageData(im, 0, 0);
}

// ---------- recognition ----------
const word = (t) => t.replace(/▁/g, " ").replace(/<[^>]*>/g, "").trim();
async function recognize(frames) {
  const T = frames.length, x = new Float32Array(T * SIDE * SIDE);
  frames.forEach((f, i) => x.set(f, i * SIDE * SIDE));
  const r = await enc.run({ video: new ort.Tensor("float32", x, [1, 1, T, SIDE, SIDE]) });
  // attention decoder, greedy (the model's main output)
  const seq = [SOS_EOS], maxLen = Math.min(120, Math.ceil(T * 0.8) + 8);
  let done = false;
  for (let s = 0; s < maxLen && !done; s++) {
    const o = await dec.run({ tgt: new ort.Tensor("int64", BigInt64Array.from(seq.map(BigInt)), [1, seq.length]), memory: r.enc });
    const lp = o.logp.data; let best = 1;
    for (let k = 2; k < lp.length; k++) if (lp[k] > lp[best]) best = k;
    if (best === SOS_EOS) done = true; else seq.push(best);
    const n = seq.length; if (n > 8 && seq.slice(-3).join() === seq.slice(-6, -3).join()) break; // stuck repeating
  }
  let text = word(seq.slice(1).map((i) => tokens[i]).join(""));
  if (!done) { // decoder never finished: fall back to the CTC head
    const c = r.ctc.data, V = 5049, ids = []; let p = -1;
    for (let t = 0; t < T; t++) { let b = 0; for (let k = 1; k < V; k++) if (c[t * V + k] > c[t * V + b]) b = k; if (b !== 0 && b !== p) ids.push(b); p = b; }
    text = word(ids.map((i) => tokens[i]).join(""));
  }
  return text.toLowerCase();
}

// ---------- optional small local LLM to smooth errors ----------
async function smooth(text) {
  if (!$("smooth").checked || !text) return text;
  try {
    if (!llm) {
      $("sstat").textContent = "downloading small AI (once)…";
      const { pipeline } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2/+esm");
      llm = await pipeline("text-generation", "HuggingFaceTB/SmolLM2-135M-Instruct", { dtype: "int8", device: "wasm" });
      $("sstat").textContent = "small AI ready";
    }
    const msg = [{ role: "system", content: "You fix lip-reading transcripts. Fix obvious wrong words so the sentence makes sense. Change as little as possible. Reply with the sentence only." }, { role: "user", content: text }];
    const out = (await llm(msg, { max_new_tokens: 40, do_sample: false }))[0].generated_text.at(-1).content.trim().toLowerCase().replace(/[^a-z' ]/g, "");
    const a = text.split(/\s+/), b = out.split(/\s+/);
    return out && Math.abs(a.length - b.length) <= 2 && editRatio(a, b) <= 0.4 ? out : text; // reject rewrites
  } catch (e) { $("sstat").textContent = "small AI unavailable: " + e.message; return text; }
}
function editRatio(a, b) {
  const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) d[0][j] = j;
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
  return d[a.length][b.length] / Math.max(a.length, 1);
}

let working = false;
async function pump() {
  if (working) return; working = true;
  while (queue.length) {
    busy = "reading…"; caption();
    try {
      const raw = await recognize(queue.shift()), fixed = await smooth(raw);
      if (fixed) { $("last").textContent = $("live").textContent; $("live").textContent = fixed; const p = document.createElement("p"); p.textContent = fixed + (fixed !== raw ? `  (raw: ${raw})` : ""); $("out").prepend(p); }
    } catch (e) { st.textContent = "error: " + e.message; }
  }
  busy = ""; working = false; caption();
}

// ---------- per-frame loop: sample at 25 fps, split into utterances by mouth stillness ----------
function onFrame(g, geo, now) {
  if (!listening || !enc) return;
  if (g) {
    if (prevGeo) mv = 0.5 * mv + 0.5 * (Math.abs(geo[0] - prevGeo[0]) + Math.abs(geo[1] - prevGeo[1]) + Math.abs(geo[2] - prevGeo[2]));
    prevGeo = geo;
  }
  const moving = mv > $("thr").value / 1000;
  if (moving) lastMove = now;
  if (now - lastSample < 1000 / FPS - 2 || !g) return;
  lastSample = now;
  if (mode === "tracking") showCrop(g);
  if (!utt) {
    pre.push(g); if (pre.length > PRE) pre.shift();
    moveRun = moving ? moveRun + 1 : 0;
    if (moveRun >= 3) { utt = { frames: [...pre], t0: now }; pre = []; }
  } else {
    utt.frames.push(g);
    if (now - lastMove > END_PAUSE || utt.frames.length >= MAX_FRAMES) {
      const f = utt.frames.slice(0, Math.max(MIN_FRAMES, utt.frames.length - Math.round(END_PAUSE / (1000 / FPS)) + 4));
      utt = null; moveRun = 0;
      if (f.length >= MIN_FRAMES) { queue.push(f); pump(); }
    }
  }
  caption();
}

function caption() {
  if (!lmk) st.textContent = camBusy ? "starting camera…" : "tap Start";
  else if (busy) st.textContent = busy;
  else if (!listening) st.textContent = "tap Listen";
  else if (!enc) st.textContent = "no model: open ⚙ and pick lipmodel.bin";
  else st.textContent = utt ? "hearing lips…" : mode === "tracking" ? `still  motion ${mv.toFixed(3)}` : "";
}

function draw(res) { // "tracking" mode: show what the computer sees
  if (ov.width !== v.videoWidth) { ov.width = v.videoWidth; ov.height = v.videoHeight; }
  const g = ov.getContext("2d");
  g.clearRect(0, 0, ov.width, ov.height);
  $("crop").style.display = mode === "tracking" ? "block" : "none";
  if (mode !== "tracking" || !res.faceLandmarks.length) return;
  const du = new DrawingUtils(g), lm = res.faceLandmarks[0];
  du.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_TESSELATION, { color: "#ffffff30", lineWidth: 1 });
  du.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_FACE_OVAL, { color: "#8cf", lineWidth: 2 });
  du.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LIPS, { color: "#0f8", lineWidth: 3 });
}

function loop() {
  let last = -1;
  const tick = () => {
    if (stream && v.readyState >= 2 && v.currentTime !== last) {
      last = v.currentTime;
      const now = performance.now(), r = lmk.detectForVideo(v, now);
      draw(r);
      if (r.faceLandmarks.length) {
        const lm = r.faceLandmarks[0], w = v.videoWidth, h = v.videoHeight, face = Math.hypot((lm[234].x - lm[454].x) * w, (lm[234].y - lm[454].y) * h);
        const d = (i, j) => Math.hypot((lm[i].x - lm[j].x) * w, (lm[i].y - lm[j].y) * h) / face;
        const due = listening && enc && now - lastSample >= 1000 / FPS - 2; // only crop when a 25 fps sample is due
        onFrame(due ? mouthCrop(lm, w, h) : null, [d(13, 14), d(61, 291), d(0, 17)], now);
      } else onFrame(null, null, now);
    }
    requestAnimationFrame(tick);
  };
  tick();
}

async function startCam() {
  camBusy = true; caption();
  try {
    stream?.getTracks().forEach((t) => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing, width: { ideal: 720 }, height: { ideal: 960 } } });
    v.srcObject = stream;
    for (const e of [v, ov]) e.classList.toggle("mirror", facing === "user");
    await v.play();
    $("stage").style.aspectRatio = `${v.videoWidth} / ${v.videoHeight}`;
    if (!lmk) {
      const fs = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
      const base = { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" };
      const mk = (delegate) => FaceLandmarker.createFromOptions(fs, { baseOptions: { ...base, delegate }, runningMode: "VIDEO", numFaces: 1 });
      lmk = await mk("GPU").catch(() => mk("CPU"));
      loop();
    }
    $("cam").textContent = "Stop"; $("cam").classList.add("on");
  } catch (e) { st.textContent = "camera error: " + e.message; }
  camBusy = false; caption();
}
$("cam").onclick = () => {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; v.srcObject = null; $("cam").textContent = "Start"; $("cam").classList.remove("on"); }
  else startCam();
};
$("flip").onclick = () => { facing = facing === "user" ? "environment" : "user"; if (stream) startCam(); };
$("mode").onclick = () => { mode = mode === "clean" ? "tracking" : "clean"; localStorage.mode = mode; $("mode").textContent = mode === "clean" ? "Clean" : "Tracking"; $("mode").classList.toggle("on", mode === "tracking"); };
$("go").onclick = async () => {
  if (!enc) { const b = await kv("readonly", (s) => s.get("model")).catch(() => null); if (b) await loadModel(b).catch((e) => (st.textContent = "model error: " + e.message)); }
  if (!enc) $("panel").classList.add("open");
  listening = !!enc && !listening;
  $("go").classList.toggle("on", listening); $("go").textContent = listening ? "Listening" : "Listen"; caption();
};
$("gear").onclick = () => $("panel").classList.add("open");
$("close").onclick = () => $("panel").classList.remove("open");
$("mfile").onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  try { await navigator.storage?.persist?.(); await kv("readwrite", (s) => s.put(f, "model")); await loadModel(f); }
  catch (err) { $("mstat").textContent = "model error: " + err.message; busy = ""; }
};
$("mdel").onclick = async () => { await kv("readwrite", (s) => s.delete("model")); enc = dec = null; listening = false; $("mstat").innerHTML = "<small>removed</small>"; };
$("mode").textContent = mode === "clean" ? "Clean" : "Tracking"; $("mode").classList.toggle("on", mode === "tracking");
$("smooth").checked = localStorage.smooth === "1"; $("smooth").onchange = () => (localStorage.smooth = $("smooth").checked ? "1" : "0");

kv("readonly", (s) => s.count("model")).then((n) => { $("mstat").innerHTML = `<small>${n ? "model saved on this phone (loads when you tap Listen)" : "not loaded"}</small>`; }).catch(() => {});
caption();
window.lipkit = { recognize, loadModel, smooth, kv, getSessions: () => ({ enc, dec, tokens }) };   // for testing in the console
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
