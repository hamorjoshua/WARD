// Service worker: offline app shell + engine cache, update hand-off and the
// Web Share Target. The __PLACEHOLDERS__ are filled in by web/build.py.
const APP_ID = "__APP_ID__";
const BUILD = "__BUILD__";
const SHELL = __SHELL__;
const ENGINE = __ENGINE__;
const ENGINE_VERSION = "__ENGINE_VERSION__";

const SHELL_CACHE = `${APP_ID}-shell-${BUILD}`;
const ENGINE_CACHE = `${APP_ID}-engine-${ENGINE_VERSION}`;
const SHARE_CACHE = `${APP_ID}-share`;

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    await (await caches.open(SHELL_CACHE)).addAll(SHELL);
    // The engine (~28 MB) is versioned separately so app updates don't
    // re-download it. A failure here only costs offline support.
    const engine = await caches.open(ENGINE_CACHE);
    const missing = [];
    for (const url of ENGINE) if (!(await engine.match(url))) missing.push(url);
    await engine.addAll(missing).catch((e) => console.warn("Engine precache failed", e));
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    const keep = new Set([SHELL_CACHE, ENGINE_CACHE, SHARE_CACHE]);
    for (const key of await caches.keys()) {
      if (key.startsWith(`${APP_ID}-`) && !keep.has(key)) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

self.addEventListener("message", (event) => {
  if (event.data === "skipWaiting") self.skipWaiting();
});

async function receiveShare(request) {
  const form = await request.formData();
  const file = form.get("image");
  if (file && typeof file !== "string") {
    const cache = await caches.open(SHARE_CACHE);
    await cache.put(new URL("shared-image", self.registration.scope), new Response(file, {
      headers: { "content-type": file.type, "x-file-name": encodeURIComponent(file.name || "shared") },
    }));
  }
  return Response.redirect(new URL("./?shared=1", self.registration.scope).href, 303);
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  if (request.method === "POST" && url.pathname.endsWith("/share-target")) {
    event.respondWith(receiveShare(request));
    return;
  }
  if (request.method !== "GET") return;

  event.respondWith((async () => {
    if (request.mode === "navigate") {
      const page = await caches.match(new URL("./", self.registration.scope).href, { ignoreSearch: true });
      if (page) return page;
    }
    const hit = await caches.match(request, { ignoreSearch: true });
    return hit || fetch(request);
  })());
});
