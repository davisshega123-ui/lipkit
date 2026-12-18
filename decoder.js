// Viseme string -> word lattice -> sentence. Pure JS, no dependencies, runs on a phone.
export const EX = {  // class letter -> words to say while calibrating
  P: "pop, bob, mom", F: "fan, van", H: "think, that", W: "who, would, we",
  R: "her, red", C: "she, chair, judge", S: "see, do, no, lie",
  K: "go, key, hey, yes", A: "father, but, my", E: "bad, bed", I: "it, eat, say", O: "go, off, boy",
};
const MAX_WORD = 14, WORD_COST = 5, SKIP_COST = 8; // tune on real data

export function runsToString(labels, minRun = 2) {
  let out = "", i = 0;
  while (i < labels.length) {
    let j = i;
    while (j < labels.length && labels[j] === labels[i]) j++;
    if (j - i >= minRun) out += labels[i];
    i = j;
  }
  return out;
}

// K best splits of `obs`; each is a list of slots (word alternatives, "?" = unreadable shape).
export function lattice(obs, lex, k = 5) {
  const n = obs.length, best = Array.from({ length: n + 1 }, () => []);
  best[0] = [[0, []]];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j <= Math.min(n, i + MAX_WORD); j++) {
      const opts = lex[obs.slice(i, j)];
      if (opts) for (const [sc, p] of best[i]) best[j].push([sc + opts[0][1] - WORD_COST, [...p, opts.slice(0, 4).map((o) => o[0])]]);
    }
    for (const [sc, p] of best[i]) best[i + 1].push([sc - SKIP_COST, [...p, ["?"]]]);
    best[i + 1].sort((a, b) => b[0] - a[0]);
    best[i + 1].length = Math.min(k, best[i + 1].length);
  }
  return best[n].map((x) => x[1]);
}

// Offline "make sense" step: word frequency + bigrams + sentence-end stats from text you paste.
export class Picker {
  constructor(lex, corpus = "") {
    this.zipf = {};
    for (const opts of Object.values(lex)) for (const [w, z] of opts) this.zipf[w] = Math.max(this.zipf[w] ?? 0, z);
    this.big = {}; this.cnt = {}; this.end = {};
    for (const s of corpus.toLowerCase().split(/[.!?\n]+/)) {
      const t = s.match(/[a-z']+/g) || [];
      t.forEach((w, i) => {
        this.cnt[w] = (this.cnt[w] || 0) + 1;
        if (i) this.big[t[i - 1] + " " + w] = (this.big[t[i - 1] + " " + w] || 0) + 1;
      });
      if (t.length) this.end[t.at(-1)] = (this.end[t.at(-1)] || 0) + 1;
    }
  }
  // How often `w` ends a sentence in your text (0 if seen < 2 times).
  endRate(w) { return (this.cnt[w] || 0) >= 2 ? (this.end[w] || 0) / this.cnt[w] : 0; }
  pick(paths, prev = "") {
    let best = [-1e9, [], prev];
    for (const p of paths) {
      let pv = prev, total = 0; const out = [];
      for (const slot of p) {
        if (slot[0] === "?") { total -= SKIP_COST; out.push("..."); pv = ""; continue; }
        let bs = -1e9, bw = slot[0];
        for (const w of slot) {
          const s = (this.zipf[w] ?? 0) + 3 * Math.log1p(this.big[pv + " " + w] || 0);
          if (s > bs) { bs = s; bw = w; }
        }
        total += bs - WORD_COST; out.push(bw); pv = bw;
      }
      if (total > best[0]) best = [total, out, pv];
    }
    return { words: best[1], last: best[2] };
  }
}
