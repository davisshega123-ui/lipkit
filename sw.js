// Keeps a copy of the app (and the MediaPipe files it loads from CDN) so it opens offline after one visit.
const V = "lipkit-v7";
self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(V).then((c) => c.addAll(["./", "index.html", "app.js", "lip.js", "hand.js", "geom.js", "recorder.js", "manifest.webmanifest", "icon.png"])));
  self.skipWaiting();
});
self.addEventListener("activate", (e) => e.waitUntil(clients.claim()));
// Network first (so updates arrive), cache as the offline fallback.
self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET") return;
  e.respondWith(fetch(e.request).then((r) => {
    if (r.ok) caches.open(V).then((c) => c.put(e.request, r.clone()));
    return r;
  }).catch(() => caches.match(e.request)));
});
