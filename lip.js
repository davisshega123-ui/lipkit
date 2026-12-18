// Lip engine: Auto-AVSR (ONNX) running on this phone. DOM-free; app.js drives it.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.min.mjs";
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
ort.env.wasm.numThreads = 1; // GitHub Pages can't send the cross-origin-isolation headers threads need

export const SIDE = 88;
const SOS_EOS = 5048;
let enc = null, dec = null, tokens = null;
export const ready = () => !!enc;

// model file (300 MB) stays on the phone in IndexedDB
const idb = () => new Promise((res, rej) => { const r = indexedDB.open("lipkit", 1); r.onupgradeneeded = () => r.result.createObjectStore("kv"); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
export const kv = async (mode, fn) => { const d = await idb(); return new Promise((res, rej) => { const t = d.transaction("kv", mode), q = fn(t.objectStore("kv")); t.oncomplete = () => res(q?.result); t.onerror = () => rej(t.error); }); };

export async function loadModel(blob) {
  if (new TextDecoder().decode(await blob.slice(0, 4).arrayBuffer()) !== "LIPM") throw new Error("not a lipmodel.bin file");
  const n = new DataView(await blob.slice(4, 8).arrayBuffer()).getUint32(0, true);
  const meta = JSON.parse(await blob.slice(8, 8 + n).text()), base = 8 + n;
  const part = async ([o, l]) => new Uint8Array(await blob.slice(base + o, base + o + l).arrayBuffer());
  const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  enc = await ort.InferenceSession.create(await part(meta.enc), opts);
  dec = await ort.InferenceSession.create(await part(meta.dec), opts);
  tokens = meta.tokens;
}

// mouth crop in the model's trained shape (88x88, rotation-corrected, normalized grayscale)
const cc = document.createElement("canvas"); cc.width = cc.height = SIDE;
const cx = cc.getContext("2d", { willReadFrequently: true });
export function mouthCrop(video, lm, w, h, scale = 1.75) {
  const a = [lm[61].x * w, lm[61].y * h], b = [lm[291].x * w, lm[291].y * h];
  const mx = (lm[13].x + lm[14].x + lm[61].x + lm[291].x) / 4 * w, my = (lm[13].y + lm[14].y + lm[61].y + lm[291].y) / 4 * h;
  const mw = Math.hypot(b[0] - a[0], b[1] - a[1]), ang = Math.atan2(b[1] - a[1], b[0] - a[0]), k = SIDE / (mw * scale);
  cx.setTransform(1, 0, 0, 1, 0, 0); cx.clearRect(0, 0, SIDE, SIDE);
  cx.translate(SIDE / 2, SIDE / 2); cx.rotate(-ang); cx.scale(k, k); cx.translate(-mx, -my);
  cx.drawImage(video, 0, 0);
  const px = cx.getImageData(0, 0, SIDE, SIDE).data, g = new Float32Array(SIDE * SIDE);
  for (let i = 0; i < g.length; i++) g[i] = ((0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2]) / 255 - 0.421) / 0.165;
  return g;
}
export function cropToImageData(g) {
  const im = new ImageData(SIDE, SIDE);
  for (let i = 0; i < g.length; i++) { const x = Math.max(0, Math.min(255, (g[i] * 0.165 + 0.421) * 255)); im.data.set([x, x, x, 255], 4 * i); }
  return im;
}

const word = (t) => t.replace(/▁/g, " ").replace(/<[^>]*>/g, "").trim();
// returns { text, conf, trace } — conf is a rough 0..1 from the mean top-token prob;
// trace (when asked) records each decoder step's chosen token and probability, for Claude review.
export async function recognize(frames, { trace = false } = {}) {
  const T = frames.length, x = new Float32Array(T * SIDE * SIDE);
  frames.forEach((f, i) => x.set(f, i * SIDE * SIDE));
  const r = await enc.run({ video: new ort.Tensor("float32", x, [1, 1, T, SIDE, SIDE]) });
  const seq = [SOS_EOS], maxLen = Math.min(120, Math.ceil(T * 0.8) + 8), steps = [];
  let done = false, lpSum = 0;
  for (let s = 0; s < maxLen && !done; s++) {
    const o = await dec.run({ tgt: new ort.Tensor("int64", BigInt64Array.from(seq.map(BigInt)), [1, seq.length]), memory: r.enc });
    const lp = o.logp.data; let best = 1; for (let k = 2; k < lp.length; k++) if (lp[k] > lp[best]) best = k;
    lpSum += lp[best];
    if (trace && best !== SOS_EOS) steps.push({ tok: tokens[best], p: +Math.exp(lp[best]).toFixed(3) });
    if (best === SOS_EOS) done = true; else seq.push(best);
    if (seq.length > 8 && seq.slice(-3).join() === seq.slice(-6, -3).join()) break;
  }
  let text = word(seq.slice(1).map((i) => tokens[i]).join("")), fallback = null;
  if (!done) { // decoder never finished: fall back to CTC
    fallback = "decoder did not reach end token; used CTC";
    const c = r.ctc.data, V = 5049, ids = []; let p = -1;
    for (let t = 0; t < T; t++) { let b = 0; for (let k = 1; k < V; k++) if (c[t * V + k] > c[t * V + b]) b = k; if (b !== 0 && b !== p) ids.push(b); p = b; }
    text = word(ids.map((i) => tokens[i]).join(""));
  }
  const conf = steps.length || lpSum ? Math.min(1, Math.exp(lpSum / Math.max(1, steps.length || 1))) : 0;
  return { text: text.toLowerCase(), conf, fallback, trace: trace ? steps : undefined };
}
