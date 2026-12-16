const CACHE_NAME = "abdullah-reid-v27";
const MODEL_ASSETS = [
  "/manifest.json",
  "/favicon.ico",
  "/models/reid_encoder.onnx",
  "/models/reid_pair_head.onnx",
  "/models/scrfd_500m.onnx",
  "/models/edgeface_xxs.onnx",
  "/wasm/ort-wasm-simd-threaded.mjs",
  "/wasm/ort-wasm-simd-threaded.wasm",
  "/evaluation/evaluation_report.json",
  "/samples/probe_camA.png",
  "/samples/same_camB.png",
  "/samples/diff_probeA.png",
  "/samples/diff_cand1.png",
  "/samples/diff_cand2.png",
  "/samples/diff_cand3.png",
  "/icons/brand-logo.png",
  "/icons/icon-192.png",
  "/icons/icon-512.png"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(MODEL_ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  const url = new URL(event.request.url);
  if (url.pathname.startsWith("/api/")) return;

  const isModelOrWasm =
    url.pathname.startsWith("/models/") ||
    url.pathname.startsWith("/icons/") ||
    (url.origin === "https://cdn.jsdelivr.net" && url.pathname.includes("onnxruntime-web"));

  if (isModelOrWasm) {
    // Cache-first for immutable model/WASM assets
    event.respondWith(
      caches.match(event.request).then((cached) => {
        if (cached) return cached;
        return fetch(event.request).then((response) => {
          if (response && response.status === 200) {
            const clone = response.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone));
          }
          return response;
        });
      })
    );
    return;
  }

  // Network-first for HTML & JS chunks so deployments never get stuck on stale HTML
  if (url.origin === self.location.origin) {
    event.respondWith(
      fetch(event.request)
        .then((response) => {
          if (response && response.status === 200) {
            const clone = response.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone));
          }
          return response;
        })
        .catch(() => caches.match(event.request))
    );
  }
});
