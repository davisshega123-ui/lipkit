// Hand mode front end: MediaPipe hand landmarks (on-device). Pure math lives in geom.js.
import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
export { THUMB_TIP, INDEX_MCP, WRIST, solveHomography, applyH, TapDetector } from "./geom.js";

export async function initHands() {
  const fs = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  const base = { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" };
  const mk = (delegate) => HandLandmarker.createFromOptions(fs, { baseOptions: { ...base, delegate }, runningMode: "VIDEO", numHands: 1 });
  return mk("GPU").catch(() => mk("CPU"));
}
