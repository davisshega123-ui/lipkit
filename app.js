// lipkit shell: three on-device modes (lips, hand, keyboard), live visualizers, and a
// session recorder you export for Claude to review. No live AI, no key, no bill.
import { FaceLandmarker, FilesetResolver, DrawingUtils } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import * as lip from "./lip.js";
import { initHands, solveHomography, applyH, TapDetector, THUMB_TIP } from "./hand.js";
import { Recorder } from "./recorder.js";

const $ = (id) => document.getElementById(id);
const v = $("v"), ov = $("ov"), FPS = 25;
const rec = new Recorder();

let mode = localStorage.mode || "lips", facing = "user", overlay = localStorage.overlay === "1";
let stream = null, faceLmk = null, handLmk = null, listening = false, camBusy = false, busy = "";
let cliUp = false, lastCorr = ""; // live bridge to the lipkit CLI (Claude's corrections)

// Stream a result to the CLI if it's serving us; once it answers, poll for Claude's corrections.
async function postEvent(ev) {
  try { const r = await fetch("event", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(ev) }); if (r.ok && !cliUp) { cliUp = true; pollCorrections(); } } catch {}
}
function pollCorrections() {
  setInterval(async () => {
    try { const c = await (await fetch("corrections")).json();
      if (c && c.text && c.text !== lastCorr) { lastCorr = c.text; $("live").textContent = c.text; add("Claude: " + c.text + (c.note ? "  (" + c.note + ")" : "")); }
    } catch {}
  }, 2000);
}

// ---------- lips state ----------
const LIP = { pre: [], utt: null, queue: [], working: false, mv: 0, prevGeo: null, lastMove: 0, lastSample: 0, run: 0 };
const PRE = 6, MIN_FRAMES = 12, MAX_FRAMES = 200, END_PAUSE = 700;

// ---------- hand state ----------
let H = JSON.parse(localStorage.handCal || "null");          // homography, from 4 corners
let calib = null;                                             // {pts:[]} while calibrating
const tap = new TapDetector();

// ---------- keyboard state ----------
const KEY = { win: [], lastWin: 0 };
const ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"];

function setMode(m) {
  mode = m; localStorage.mode = m;
  for (const b of $("tabs").children) b.setAttribute("aria-selected", b.dataset.mode === m);
  $("vizPhone").classList.toggle("show", m === "hand");
  $("vizKbd").classList.toggle("show", m === "key");
  $("banner").style.display = "none";
  status();
}

// ---------- status / captions ----------
function status() {
  const st = $("st");
  if (!faceLmk && !handLmk) st.textContent = camBusy ? "starting camera…" : "tap Start";
  else if (busy) st.textContent = busy;
  else if (!listening) st.textContent = "tap Listen";
  else if (mode === "lips") st.textContent = lip.ready() ? (LIP.utt ? "reading lips…" : "watching") : "no lip model — open ⚙";
  else if (mode === "hand") st.textContent = "tracking thumb";
  else st.textContent = "watching for typing cues";
  $("recStat") && ($("recStat").textContent = `${rec.session.events.length} events recorded`);
}

// ================= LIPS =================
async function pumpLips() {
  if (LIP.working) return; LIP.working = true;
  while (LIP.queue.length) {
    busy = "reading…"; status();
    try {
      const { text, conf, fallback, trace } = await lip.recognize(LIP.queue.shift(), { trace: true });
      rec.log("lips", "utterance", { text, conf: +conf.toFixed(3), frames: trace ? undefined : 0, fallback, steps: trace });
      postEvent({ mode: "lips", type: "utterance", text, conf: +conf.toFixed(3), fallback });
      if (text) { $("last").textContent = $("live").textContent; $("live").textContent = text; add(`"${text}" (${conf.toFixed(2)})`); }
    } catch (e) { $("st").textContent = "error: " + e.message; }
  }
  busy = ""; LIP.working = false; status();
}
function lipsFrame(lm, w, h, now) {
  const face = Math.hypot((lm[234].x - lm[454].x) * w, (lm[234].y - lm[454].y) * h);
  const d = (i, j) => Math.hypot((lm[i].x - lm[j].x) * w, (lm[i].y - lm[j].y) * h) / face;
  const geo = [d(13, 14), d(61, 291), d(0, 17)];
  if (LIP.prevGeo) LIP.mv = 0.5 * LIP.mv + 0.5 * (Math.abs(geo[0] - LIP.prevGeo[0]) + Math.abs(geo[1] - LIP.prevGeo[1]) + Math.abs(geo[2] - LIP.prevGeo[2]));
  LIP.prevGeo = geo;
  const moving = LIP.mv > $("thr").value / 1000;
  if (moving) LIP.lastMove = now;
  if (now - LIP.lastSample < 1000 / FPS - 2 || !lip.ready()) return;
  LIP.lastSample = now;
  const g = lip.mouthCrop(v, lm, w, h);
  if (overlay) $("crop").getContext("2d").putImageData(lip.cropToImageData(g), 0, 0);
  if (!LIP.utt) {
    LIP.pre.push(g); if (LIP.pre.length > PRE) LIP.pre.shift();
    LIP.run = moving ? LIP.run + 1 : 0;
    if (LIP.run >= 3) { LIP.utt = [...LIP.pre]; LIP.pre = []; }
  } else {
    LIP.utt.push(g);
    if (now - LIP.lastMove > END_PAUSE || LIP.utt.length >= MAX_FRAMES) {
      const f = LIP.utt.slice(0, Math.max(MIN_FRAMES, LIP.utt.length - Math.round(END_PAUSE / (1000 / FPS)) + 4));
      LIP.utt = null; LIP.run = 0;
      if (f.length >= MIN_FRAMES) { LIP.queue.push(f); pumpLips(); }
    }
  }
}

// ================= HAND =================
function handFrame(hand, now) {
  const p = $("phone"), pw = p.clientWidth, ph = p.clientHeight;
  if (p.width !== pw) { p.width = pw; p.height = ph; }
  const g = p.getContext("2d"); g.clearRect(0, 0, pw, ph);
  if (!hand) { tap.push(null, now); return; }
  const t = hand[THUMB_TIP];
  let src = [t.x, t.y];                                        // normalized thumb-tip in frame
  if (v.classList.contains("mirror")) src = [1 - src[0], src[1]]; // match the selfie view
  let [x, y] = H ? applyH(H, src) : src;                       // calibrated phone space, else raw frame (no setup)
  x = Math.max(0, Math.min(1, x)); y = Math.max(0, Math.min(1, y));
  // live dot
  g.fillStyle = "rgba(255,255,255,.85)"; g.beginPath(); g.arc(x * pw, y * ph, 9, 0, 7); g.fill();
  g.strokeStyle = "rgba(255,255,255,.3)"; g.beginPath(); g.arc(x * pw, y * ph, 18, 0, 7); g.stroke();
  const hit = tap.push([x, y], now);
  if (hit) {
    rec.log("hand", "tap", { mapped: [+x.toFixed(3), +y.toFixed(3)], raw: [+src[0].toFixed(3), +src[1].toFixed(3)], calibrated: !!H, conf: 0.6 });
    postEvent({ mode: "hand", type: "tap", mapped: [+x.toFixed(3), +y.toFixed(3)], calibrated: !!H });
    ripple(g, x * pw, y * ph, pw);
    $("live").textContent = `tap (${x.toFixed(2)}, ${y.toFixed(2)})`;
    add(`tap (${x.toFixed(2)}, ${y.toFixed(2)})`);
  }
}
function ripple(g, x, y, pw) { // quick expanding flash
  let r = 10; const id = setInterval(() => { g.strokeStyle = `rgba(120,160,255,${1 - r / 60})`; g.beginPath(); g.arc(x, y, r, 0, 7); g.stroke(); if ((r += 6) > 60) clearInterval(id); }, 16); }

// ================= KEYBOARD =================
function buildKbd() {
  const k = $("kbd"); if (k.children.length) return;
  for (const row of ROWS) { const r = document.createElement("div"); r.className = "krow"; for (const c of row) { const d = document.createElement("div"); d.className = "key"; d.textContent = c; d.dataset.k = c; r.append(d); } k.append(r); }
}
function keyFrame(lm, now) {
  // visibility score: can we even see eyes + is a hand moving over a keyboard? On a selfie cam
  // this is almost always too low — we say so honestly instead of inventing text.
  const openL = Math.abs(lm[159].y - lm[145].y), openR = Math.abs(lm[386].y - lm[374].y);
  KEY.win.push(openL + openR);
  if (now - KEY.lastWin < 1500) return;
  KEY.lastWin = now;
  const span = KEY.win.length ? Math.max(...KEY.win) - Math.min(...KEY.win) : 0;  // eye movement range
  KEY.win = [];
  const visibility = Math.min(1, span * 20) * 0.3;           // honest cap: eye-reflection keystrokes are not readable from a phone cam
  const enough = visibility >= 0.15;
  rec.log("key", "window", { visibility: +visibility.toFixed(3), decision: enough ? "attempted" : "skipped", reason: enough ? "" : "not enough data / visibility for keystrokes" });
  postEvent({ mode: "key", type: "window", visibility: +visibility.toFixed(3), decision: enough ? "attempted" : "skipped" });
  const b = $("banner");
  if (!enough) { b.style.display = "block"; b.textContent = "Not enough data / visibility to read typing. (On-device, this is expected — the file you save notes it so Claude can confirm.)"; }
  else { b.style.display = "none"; }
}

// ================= overlay drawing =================
function drawOverlay(face, hand) {
  if (ov.width !== v.videoWidth) { ov.width = v.videoWidth; ov.height = v.videoHeight; }
  const g = ov.getContext("2d"); g.clearRect(0, 0, ov.width, ov.height);
  $("crop").style.display = overlay && mode === "lips" ? "block" : "none";
  if (!overlay) return;
  const du = new DrawingUtils(g);
  if (face?.faceLandmarks.length && mode !== "hand") {
    const lm = face.faceLandmarks[0];
    du.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_TESSELATION, { color: "#ffffff22", lineWidth: 1 });
    du.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LIPS, { color: "#6aa3ff", lineWidth: 3 });
    if (mode === "key") du.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, { color: "#9b6aff", lineWidth: 2 }), du.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, { color: "#9b6aff", lineWidth: 2 });
  }
  if (hand?.landmarks.length) {
    du.drawConnectors(hand.landmarks[0], HandLandmarker.HAND_CONNECTIONS, { color: "#36d99a", lineWidth: 3 });
    du.drawLandmarks(hand.landmarks[0], { color: "#fff", radius: 3 });
  }
}

// ================= main loop =================
function loop() {
  let last = -1;
  const tick = () => {
    if (stream && v.readyState >= 2 && v.currentTime !== last) {
      last = v.currentTime;
      const now = performance.now(), w = v.videoWidth, h = v.videoHeight;
      const needFace = mode === "lips" || mode === "key", needHand = mode === "hand";
      const face = needFace && faceLmk ? faceLmk.detectForVideo(v, now) : null;
      const hand = needHand && handLmk ? handLmk.detectForVideo(v, now) : null;
      drawOverlay(face, hand);
      if (listening) {
        if (mode === "lips" && face?.faceLandmarks.length) lipsFrame(face.faceLandmarks[0], w, h, now);
        else if (mode === "hand") handFrame(hand?.landmarks[0], now);
        else if (mode === "key" && face?.faceLandmarks.length) keyFrame(face.faceLandmarks[0], now);
      }
    }
    requestAnimationFrame(tick);
  };
  tick();
}

async function ensureModels() {
  const fs = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  if ((mode === "lips" || mode === "key") && !faceLmk) {
    const base = { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" };
    const mk = (d) => FaceLandmarker.createFromOptions(fs, { baseOptions: { ...base, delegate: d }, runningMode: "VIDEO", numFaces: 1 });
    faceLmk = await mk("GPU").catch(() => mk("CPU"));
  }
  if (mode === "hand" && !handLmk) handLmk = await initHands();
}

async function startCam() {
  camBusy = true; status();
  try {
    stream?.getTracks().forEach((t) => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing, width: { ideal: 720 }, height: { ideal: 960 } } });
    v.srcObject = stream; for (const e of [v, ov]) e.classList.toggle("mirror", facing === "user");
    await v.play();
    $("stage").style.aspectRatio = `${v.videoWidth} / ${v.videoHeight}`;
    await ensureModels();
    if (!loop.started) { loop(); loop.started = true; }
    $("cam").textContent = "Stop"; $("cam").classList.add("on");
  } catch (e) { $("st").textContent = "camera error: " + e.message; }
  camBusy = false; status();
}

// ================= UI wiring =================
const add = (t) => { const p = document.createElement("div"); p.textContent = t; $("out").prepend(p); };
$("cam").onclick = () => { if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; v.srcObject = null; $("cam").textContent = "Start"; $("cam").classList.remove("on"); } else startCam(); };
$("flip").onclick = () => { facing = facing === "user" ? "environment" : "user"; if (stream) startCam(); };
$("overlay").onclick = () => { overlay = !overlay; localStorage.overlay = overlay ? "1" : "0"; $("overlay").classList.toggle("on", overlay); };
$("overlay").classList.toggle("on", overlay);
for (const b of $("tabs").children) b.onclick = async () => { setMode(b.dataset.mode); if (stream) { await ensureModels(); } };
$("go").onclick = async () => {
  if (mode === "lips" && !lip.ready()) { const blob = await lip.kv("readonly", (s) => s.get("model")).catch(() => null); if (blob) { busy = "loading model…"; status(); try { await lip.loadModel(blob); } catch (e) { $("st").textContent = "model error: " + e.message; } busy = ""; } }
  if (mode === "lips" && !lip.ready()) { // try the CLI's local copy (served at /lipmodel.bin), cache it for next time
    try { busy = "loading model from CLI…"; status(); const r = await fetch("lipmodel.bin"); if (r.ok) { const b = await r.blob(); await lip.loadModel(b); await lip.kv("readwrite", (s) => s.put(b, "model")); } } catch {} busy = "";
  }
  if (mode === "lips" && !lip.ready()) { $("panel").classList.add("open"); return; }
  if (!stream) await startCam();
  listening = !listening; $("go").textContent = listening ? "Stop" : "Listen"; $("go").classList.toggle("on", listening); status();
};
// Capture a short burst of frames and send them to the CLI for Claude to read (do the tracking).
async function askClaude() {
  if (!stream) { $("st").textContent = "start the camera first"; return; }
  $("st").textContent = "capturing for Claude…";
  const c = document.createElement("canvas"), g = c.getContext("2d"); c.width = v.videoWidth; c.height = v.videoHeight;
  const frames = [];
  for (let i = 0; i < 6; i++) { g.drawImage(v, 0, 0, c.width, c.height); frames.push(c.toDataURL("image/jpeg", 0.7)); await new Promise((r) => setTimeout(r, 200)); }
  try { const r = await fetch("frames", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ mode, frames }) });
    if (r.ok && !cliUp) { cliUp = true; pollCorrections(); }
    $("st").textContent = r.ok ? "sent to Claude — ask Claude to look" : "no CLI (open via localhost)";
  } catch { $("st").textContent = "no CLI connected (open the app from the lipkit CLI)"; }
}
$("ask").onclick = askClaude;
$("gear").onclick = () => $("panel").classList.add("open");
$("close").onclick = () => $("panel").classList.remove("open");
// Send to the lipkit CLI if the app is being served by it (same origin /session); else download a file.
const doSave = async () => {
  try { const r = await fetch("session", { method: "POST", headers: { "content-type": "text/markdown" }, body: rec.toMarkdown() }); if (r.ok) { add("sent to CLI ✓"); $("st").textContent = "sent to CLI ✓"; return; } } catch {}
  const f = rec.download(); add("saved " + f); $("st").textContent = "saved " + f;
};
$("save").onclick = doSave; $("save2").onclick = doSave;

$("mfile").onchange = async (e) => { const f = e.target.files[0]; if (!f) return; try { await navigator.storage?.persist?.(); await lip.kv("readwrite", (s) => s.put(f, "model")); busy = "loading model…"; status(); await lip.loadModel(f); $("mstat").innerHTML = "<small>model loaded ✓ (stays on this phone)</small>"; busy = ""; } catch (err) { $("mstat").textContent = "model error: " + err.message; busy = ""; } };
$("mdel").onclick = async () => { await lip.kv("readwrite", (s) => s.delete("model")); $("mstat").innerHTML = "<small>removed</small>"; };

// calibration: tap the 4 phone corners in the camera view (TL, TR, BR, BL)
$("calib").onclick = () => { calib = { pts: [] }; $("panel").classList.remove("open"); $("banner").style.display = "block"; $("banner").textContent = "Tap the TOP-LEFT corner of the phone as you see it in the camera."; };
$("stage").addEventListener("click", (e) => {
  if (!calib) return;
  const r = v.getBoundingClientRect(); let x = (e.clientX - r.left) / r.width; if (v.classList.contains("mirror")) x = 1 - x;
  calib.pts.push([x, (e.clientY - r.top) / r.height]);
  const names = ["TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT"];
  if (calib.pts.length < 4) { $("banner").textContent = `Now tap the ${names[calib.pts.length - 1]} corner.`; return; }
  H = solveHomography(calib.pts, [[0, 0], [1, 0], [1, 1], [0, 1]]); localStorage.handCal = JSON.stringify(H);
  calib = null; $("banner").style.display = "none"; $("calibStat").textContent = "calibrated ✓"; status();
});

buildKbd(); setMode(mode);
$("calibStat").textContent = H ? "calibrated ✓" : "not calibrated";
lip.kv("readonly", (s) => s.count("model")).then((n) => { $("mstat").innerHTML = `<small>${n ? "model saved on this phone" : "not loaded"}</small>`; }).catch(() => {});
status();
window.lipkit = { rec, lip, solveHomography, applyH, TapDetector };
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
