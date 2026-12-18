// Records the full trace of every on-device model/algorithm during a session, then
// writes one Markdown file (human- and Claude-readable, with the raw log as embedded
// JSON) that you upload to the Claude app so Claude can review it and suggest fixes.
export class Recorder {
  constructor() {
    this.t0 = Date.now();
    this.session = { app: "lipkit", started: new Date().toISOString(), ua: navigator.userAgent, events: [] };
  }
  // type examples: "utterance" (lips), "tap"/"sample" (hand), "window" (keyboard), "note"
  log(mode, type, data = {}) {
    this.session.events.push({ ms: Date.now() - this.t0, mode, type, ...data });
    if (this.session.events.length > 5000) this.session.events.splice(0, 1000); // cap memory on a long session
    return data;
  }
  clear() { this.session.events = []; this.t0 = Date.now(); this.session.started = new Date().toISOString(); }

  summary() {
    const by = (m, t) => this.session.events.filter((e) => e.mode === m && e.type === t);
    return {
      lips: by("lips", "utterance").map((u) => ({ text: u.text, conf: u.conf, frames: u.frames, fallback: u.fallback || null })),
      taps: by("hand", "tap").map((e) => ({ at: e.mapped, conf: e.conf })),
      keyboard: by("key", "window").map((w) => ({ decision: w.decision, visibility: w.visibility, text: w.text || "", reason: w.reason || "" })),
    };
  }

  toMarkdown() {
    const s = this.summary(), dur = ((Date.now() - this.t0) / 1000).toFixed(0);
    const L = [];
    L.push("# lipkit session for Claude review", "");
    L.push("You are reviewing a session from **lipkit**, a phone app that runs entirely on-device:");
    L.push("- **Lips/tongue:** MediaPipe face mesh crops the mouth (88×88, rotation-corrected); an Auto-AVSR ONNX model (encoder + CTC + attention decoder) transcribes it. `conf` is the mean probability of the chosen tokens (0–1).");
    L.push("- **Hand:** MediaPipe hand landmarks; the thumb tip is mapped through a 4-corner homography into the phone's 0–1 screen space; a dwell detector fires taps.");
    L.push("- **Keyboard-from-eyes:** a visibility score gates whether any guess is even attempted; low signal is reported as *not enough data* on purpose.", "");
    L.push("**Please:** point out likely mistakes, say which outputs to trust, and suggest concrete refinements (thresholds, mouth-crop scale, tap dwell, when it should stay silent).", "");
    L.push(`Duration: ${dur}s · events: ${this.session.events.length}`, "");

    L.push("## Lips — what it transcribed", "");
    if (!s.lips.length) L.push("_no utterances_", "");
    else for (const u of s.lips) L.push(`- "${u.text}"  — conf ${(u.conf ?? 0).toFixed(2)}, ${u.frames} frames${u.fallback ? `, fallback: ${u.fallback}` : ""}`);
    L.push("");
    L.push("## Hand — taps located", "");
    if (!s.taps.length) L.push("_no taps_", "");
    else for (const t of s.taps) L.push(`- (${t.at[0].toFixed(2)}, ${t.at[1].toFixed(2)}) on screen — conf ${(t.conf ?? 0).toFixed(2)}`);
    L.push("");
    L.push("## Keyboard-from-eyes — decisions", "");
    if (!s.keyboard.length) L.push("_not run_", "");
    else for (const w of s.keyboard) L.push(`- ${w.decision}${w.text ? ` "${w.text}"` : ""} — visibility ${(w.visibility ?? 0).toFixed(2)}${w.reason ? `, ${w.reason}` : ""}`);
    L.push("");
    L.push("## Full trace (raw log)", "", "```json", JSON.stringify(this.session, null, 1), "```", "");
    return L.join("\n");
  }

  download(name) {
    const file = name || `lipkit-session-${new Date().toISOString().replace(/[:.]/g, "-")}.md`;
    const url = URL.createObjectURL(new Blob([this.toMarkdown()], { type: "text/markdown" }));
    const a = document.createElement("a"); a.href = url; a.download = file; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    return file;
  }
}
