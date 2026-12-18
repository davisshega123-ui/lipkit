import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { EX, lattice, runsToString, Picker } from "./decoder.js";

const $ = (id) => document.getElementById(id);
const v = $("v"), st = $("st");
const K = 5, CROP = 16;           // kNN neighbours, mouth crop size (teeth/tongue show up in these pixels)
const WORD_PAUSE = 350;           // ms of stillness = word boundary
const SENT_PAUSE = 1500, SENT_PAUSE_LIKELY = 600; // ms of stillness = sentence over (shorter if last word usually ends sentences)

let lex, picker, lmk, samples = JSON.parse(localStorage.samples || "[]"), stats = null;
let rec = null, listening = false, labels = [], words = [], prev = "", lastMove = 0, mv = 0, prevGeo = null;

const cc = document.createElement("canvas"); cc.width = cc.height = CROP;
const cx = cc.getContext("2d", { willReadFrequently: true });

function mouth(lm, w, h) {
  const d = (a, b) => Math.hypot((lm[a].x - lm[b].x) * w, (lm[a].y - lm[b].y) * h);
  const face = d(234, 454), o = d(13, 14) / face, wd = d(61, 291) / face, oh = d(0, 17) / face;
  const mx = (lm[61].x + lm[291].x) / 2 * w, my = (lm[0].y + lm[17].y) / 2 * h;
  const half = Math.max(d(61, 291), d(0, 17)) * 0.7;
  cx.drawImage(v, mx - half, my - half, 2 * half, 2 * half, 0, 0, CROP, CROP);
  const px = cx.getImageData(0, 0, CROP, CROP).data, g = [];
  for (let i = 0; i < px.length; i += 4) g.push(0.3 * px[i] + 0.59 * px[i + 1] + 0.11 * px[i + 2]);
  const m = g.reduce((a, b) => a + b) / g.length, s = Math.sqrt(g.reduce((a, b) => a + (b - m) ** 2, 0) / g.length) || 1;
  return { geo: [o, wd, oh, o / (wd + 1e-6)], pix: g.map((x) => (x - m) / s) };
}

function fit() { // per-feature mean/std of geometry so it can be compared with pixels
  if (!samples.length) return (stats = null);
  const n = samples.length, mean = [0, 1, 2, 3].map((i) => samples.reduce((a, s) => a + s.g[i], 0) / n);
  const sd = mean.map((m, i) => Math.sqrt(samples.reduce((a, s) => a + (s.g[i] - m) ** 2, 0) / n) || 1);
  stats = { mean, sd };
}

function classify(f) { // k nearest calibration frames vote
  const z = f.geo.map((x, i) => (x - stats.mean[i]) / stats.sd[i]), near = [];
  for (const s of samples) {
    let d = 0;
    for (let i = 0; i < 4; i++) d += (z[i] - (s.g[i] - stats.mean[i]) / stats.sd[i]) ** 2;
    let dp = 0;
    for (let i = 0; i < f.pix.length; i++) dp += (f.pix[i] - s.p[i]) ** 2;
    near.push([d + dp / f.pix.length, s.c]);
  }
  near.sort((a, b) => a[0] - b[0]);
  const vote = {};
  for (const [d, c] of near.slice(0, K)) vote[c] = (vote[c] || 0) + 1 / (d + 0.1);
  return Object.keys(vote).reduce((a, b) => (vote[a] > vote[b] ? a : b));
}

function chunkDone() {
  const obs = runsToString(labels); labels = [];
  if (!obs) return;
  const r = picker.pick(lattice(obs, lex), prev);
  words.push(...r.words); prev = r.last;
}
function sentenceDone() {
  if (words.length) { const p = document.createElement("p"); p.textContent = words.join(" "); $("out").prepend(p); }
  words = []; prev = "";
}

function onFrame(f, now) {
  if (rec) { // calibration
    if (f) { samples.push({ c: rec.c, g: f.geo.map((x) => +x.toFixed(4)), p: f.pix.map((x) => +x.toFixed(2)) }); rec.n++; }
    if (now > rec.until) { localStorage.samples = JSON.stringify(samples); fit(); rec = null; drawCal(); st.textContent = "saved"; }
    return;
  }
  if (!listening || !stats) return;
  if (f) {
    if (prevGeo) mv = 0.5 * mv + 0.5 * (Math.abs(f.geo[0] - prevGeo[0]) + Math.abs(f.geo[1] - prevGeo[1]) + Math.abs(f.geo[2] - prevGeo[2]));
    prevGeo = f.geo;
    if (mv > $("thr").value / 1000) { lastMove = now; labels.push(classify(f)); }
  }
  const idle = now - lastMove;
  if (labels.length && idle > WORD_PAUSE) chunkDone();           // stillness splits words
  const end = picker.endRate(prev) > 0.3 ? SENT_PAUSE_LIKELY : SENT_PAUSE; // last word + stillness decides sentence end
  if (!labels.length && words.length && idle > end) sentenceDone();
  $("live").textContent = words.join(" ") + (labels.length ? " …" + runsToString(labels) : "");
}

function loop() {
  let last = -1;
  const tick = () => {
    if (v.readyState >= 2 && v.currentTime !== last) {
      last = v.currentTime;
      const now = performance.now(), r = lmk.detectForVideo(v, now);
      onFrame(r.faceLandmarks.length ? mouth(r.faceLandmarks[0], v.videoWidth, v.videoHeight) : null, now);
    }
    requestAnimationFrame(tick);
  };
  tick();
}

function drawCal() {
  $("cal").innerHTML = "";
  for (const c of Object.keys(EX)) {
    const n = samples.filter((s) => s.c === c).length, row = document.createElement("div");
    row.innerHTML = `<span><b>${c}</b> ${EX[c]} (${n})</span>`;
    const b = document.createElement("button"); b.textContent = "Record";
    b.onclick = () => { if (!lmk) return (st.textContent = "start camera first"); rec = { c, n: 0, until: performance.now() + 2500 }; st.textContent = `say: ${EX[c]}`; };
    row.append(b); $("cal").append(row);
  }
}

$("cam").onclick = async () => {
  try {
    v.srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: $("face").value, width: 640 } });
    v.style.transform = $("face").value === "user" ? "scaleX(-1)" : "";
    await v.play();
    if (!lmk) {
      const fs = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
      const base = { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" };
      const mk = (delegate) => FaceLandmarker.createFromOptions(fs, { baseOptions: { ...base, delegate }, runningMode: "VIDEO", numFaces: 1 });
      lmk = await mk("GPU").catch(() => mk("CPU"));
      loop();
    }
    st.textContent = "camera on";
  } catch (e) { st.textContent = "camera error: " + e.message + (location.protocol === "http:" ? " (needs https)" : ""); }
};
$("go").onclick = () => {
  if (!stats) return (st.textContent = "calibrate first (open step 2)");
  listening = !listening; $("go").classList.toggle("off", !listening);
  $("go").textContent = listening ? "3. Listening… (tap to stop)" : "3. Listen";
  if (!listening) { chunkDone(); sentenceDone(); }
};
$("clr").onclick = () => { samples = []; localStorage.removeItem("samples"); fit(); drawCal(); };
$("corpus").value = localStorage.corpus || "";
$("corpus").onchange = () => { localStorage.corpus = $("corpus").value; picker = new Picker(lex, $("corpus").value); };

lex = await (await fetch("lex.json")).json();
picker = new Picker(lex, $("corpus").value);
fit(); drawCal();
st.textContent = "ready";
window.lipkit = { lex, lattice, picker };   // for debugging in the console

if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {}); // offline cache is optional
