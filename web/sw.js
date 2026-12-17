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

// Resolve paths relative to the deployed app (including project Pages subpaths).
const absolute = (path) => new URL(path, self.registration.scope).href;
const resources = new Map();
for (const path of SHELL) resources.set(absolute(path), SHELL_CACHE);
for (const path of ENGINE) resources.set(absolute(path), ENGINE_CACHE);

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const shell = await caches.open(SHELL_CACHE);
    await shell.addAll(SHELL.map((path) => new Request(absolute(path), { cache: "reload" })));
    // A waiting worker must be usable offline before it replaces the current
    // one. Keep completed runtime downloads so a later install can resume.
    const engine = await caches.open(ENGINE_CACHE);
    await Promise.all(ENGINE.map(async (path) => {
      const url = absolute(path);
      if (!(await engine.match(url))) await engine.add(new Request(url, { cache: "reload" }));
    }));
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
  const app = new URL("./", self.registration.scope);
  if (file && typeof file !== "string") {
    const cache = await caches.open(SHARE_CACHE);
    const id = crypto.randomUUID();
    await cache.put(new URL(`shared-image-${id}`, self.registration.scope), new Response(file, {
      headers: { "content-type": file.type, "x-file-name": encodeURIComponent(file.name || "shared") },
    }));
    // Bound storage if a share target tab is closed before it reads the file.
    const pending = await cache.keys();
    await Promise.all(pending.slice(0, -8).map(old => cache.delete(old)));
    app.searchParams.set("shared", id);
  }
  return Response.redirect(app.href, 303);
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  if (request.method === "POST" && url.pathname === new URL("share-target", self.registration.scope).pathname) {
    event.respondWith(receiveShare(request));
    return;
  }
  if (request.method !== "GET") return;

  // Only handle the manifest shipped with this worker. CacheStorage.match()
  // also searches other apps, pending updates and in-flight share payloads.
  url.search = "";
  const key = url.href;
  const cacheName = resources.get(key);
  if (!cacheName) return;

  event.respondWith((async () => {
    const cache = await caches.open(cacheName);
    return await cache.match(key) || fetch(request);
  })());
});
