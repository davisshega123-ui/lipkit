// Cache-first so the app (and the MediaPipe files it loads from CDN) works offline after one visit.
// Bump V when you change files, or the phone keeps the old copy.
const V = "lipkit-v1";
self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(V).then((c) => c.addAll(["./", "index.html", "app.js", "decoder.js", "lex.json", "manifest.webmanifest", "icon.png"])));
  self.skipWaiting();
});
self.addEventListener("activate", (e) => e.waitUntil(clients.claim()));
self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET") return;
  e.respondWith(caches.open(V).then(async (c) => {
    const hit = await c.match(e.request);
    if (hit) return hit;
    const r = await fetch(e.request);
    if (r.ok) c.put(e.request, r.clone());
    return r;
  }));
});
