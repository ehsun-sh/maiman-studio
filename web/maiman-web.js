/* Maiman Studio without a server: the engine runs in this tab.

   Loaded by the web build (tools/build_web.py) before the studio's own script.
   The studio reaches its engine only through fetch("/api/..."); this file
   wraps window.fetch so those requests go to engine-worker.js, which runs the
   Python engine under Pyodide, and every other request goes out as before.
   Nothing in the studio page itself changes.

   Stop: when the page is cross-origin isolated (the build's _headers asks for
   it), a SharedArrayBuffer lets the worker raise KeyboardInterrupt inside the
   run. Where it is not, the worker is thrown away and a fresh one loads,
   which stops the run just as surely and costs a reload of the engine.

   The badge in the corner says what the engine is doing and how long things
   took. The same numbers are kept in window.maimanWeb.timings. */
(() => {
  "use strict";

  const script = document.currentScript;
  const PYODIDE = (script && script.dataset.pyodide) ||
                  "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
  const ENGINE = new URL((script && script.dataset.engine) || "maiman-engine.json",
                         location.href).href;
  const WORKER = new URL("engine-worker.js", script ? script.src : location.href).href;

  const realFetch = window.fetch.bind(window);
  const encoder = new TextEncoder();
  const state = {
    worker: null,
    interrupt: null,
    pending: new Map(),   // id -> {resolve, reject, line, end, path, t0}
    running: null,        // id the worker is busy with
    nextId: 1,
    ready: false,
    loadSeconds: null,
    versions: null,
    timings: [],          // {what, ms}
  };
  window.maimanWeb = state;

  /* ---------- the badge ---------- */
  let badge = null, fade = null;
  function say(text, tone) {
    if (!document.body) {
      document.addEventListener("DOMContentLoaded", () => say(text, tone), { once: true });
      return;
    }
    if (!badge) {
      badge = document.createElement("div");
      badge.id = "maiman-web-badge";
      badge.setAttribute("role", "status");
      badge.style.cssText =
        "position:fixed;right:12px;bottom:36px;z-index:2147483000;" +
        "font:12px/1.35 system-ui,sans-serif;padding:6px 10px;border-radius:8px;" +
        "background:rgba(20,24,32,.88);color:#e8ecf2;pointer-events:none;" +
        "box-shadow:0 2px 10px rgba(0,0,0,.25);max-width:320px";
      document.body.appendChild(badge);
    }
    badge.style.borderLeft = "3px solid " +
      (tone === "fail" ? "#e5484d" : tone === "busy" ? "#f5a524" : "#3dd68c");
    badge.textContent = text;
    /* Out of the way once there is nothing to wait for: the studio's own
       status bar already shows how long the last run took. */
    badge.style.transition = "opacity .4s";
    badge.style.opacity = "1";
    clearTimeout(fade);
    if (tone !== "busy" && tone !== "fail") {
      fade = setTimeout(() => { badge.style.opacity = "0"; }, 6000);
    }
  }
  function kernelText(text) {
    /* While the engine loads the studio's status line would still read its
       static "engine ready"; say what is actually happening there too. The
       studio overwrites it itself once /api/health answers. */
    const node = document.getElementById("kernel-text");
    if (node && !state.ready) node.textContent = text;
  }
  const STAGES = {
    runtime: "loading Python (WebAssembly)…",
    numpy: "loading numpy…",
    engine: "loading the Maiman engine…",
    import: "importing components…",
  };

  /* ---------- the worker ---------- */
  function start() {
    state.ready = false;
    state.running = null;
    const worker = new Worker(WORKER, { type: "module" });
    state.worker = worker;
    state.interrupt = window.crossOriginIsolated
      ? new Int32Array(new SharedArrayBuffer(4)) : null;
    worker.onmessage = (event) => receive(worker, event.data);
    worker.onerror = (event) => {
      say("engine worker failed: " + (event.message || "unknown error"), "fail");
    };
    worker.postMessage({ type: "init", pyodide: PYODIDE, engine: ENGINE,
                         interrupt: state.interrupt });
    say("Engine in browser: starting…", "busy");
  }

  function receive(worker, message) {
    if (worker !== state.worker) return;   // a stopped worker's last words
    switch (message.type) {
      case "status": {
        const text = STAGES[message.stage] || message.stage;
        say(`Engine in browser: ${text} ${message.seconds.toFixed(1)} s`, "busy");
        kernelText(text);
        return;
      }
      case "ready":
        state.ready = true;
        state.loadSeconds = message.seconds;
        state.versions = message.versions;
        state.timings.push({ what: "load", ms: message.seconds * 1000 });
        console.info(`[maiman-web] engine ready in ${message.seconds.toFixed(2)} s`,
                     message.versions);
        say(`Engine in browser ready · loaded in ${message.seconds.toFixed(1)} s · ` +
            `Python ${message.versions.python}, numpy ${message.versions.numpy}`);
        return;
      case "failed":
        say("Engine in browser could not load: " + message.error, "fail");
        kernelText("engine failed to load");
        console.error("[maiman-web] engine failed to load:", message.error);
        return;
      case "start":
        state.running = message.id;
        return;
      case "line": {
        const job = state.pending.get(message.id);
        if (job && job.line) job.line(message.line);
        return;
      }
      case "response": {
        if (state.running === message.id) state.running = null;
        const job = state.pending.get(message.id);
        if (!job) return;
        state.pending.delete(message.id);
        const ms = message.ms;
        if (job.path !== "/api/health" && job.path !== "/api/manifests") {
          state.timings.push({ what: job.path, ms });
          console.info(`[maiman-web] ${job.path} ${message.status} in ${ms.toFixed(0)} ms`);
          say(`Engine in browser · ${job.path.replace("/api/", "")} took ` +
              `${(ms / 1000).toFixed(2)} s`);
        }
        if (job.end) {
          /* A stream the worker could not run at all (the engine never
             loaded, or the worker itself failed) comes back as a status and
             a JSON error, not as lines. Hand that on as the stream's error
             line, or the studio sees an empty stream and can only say the
             run ended without a result. */
          if (message.status !== 200 && message.body) {
            let error = message.body;
            try { error = JSON.parse(message.body).error || error; } catch { /* as is */ }
            job.line(JSON.stringify({ error, status: message.status }));
          }
          job.end();
        } else job.resolve(new Response(message.body, {
          status: message.status,
          headers: { "Content-Type": "application/json; charset=utf-8" },
        }));
        return;
      }
    }
  }

  function stop(id) {
    const job = state.pending.get(id);
    if (!job) return;
    state.pending.delete(id);
    job.reject(new DOMException("The run was stopped.", "AbortError"));
    if (state.running !== id && state.running !== null) return;
    if (state.interrupt) {
      Atomics.store(state.interrupt, 0, 2);   // SIGINT: KeyboardInterrupt in Python
    } else if (state.running === id) {
      /* No way into a running worker without shared memory: replace it. The
         requests queued behind the run are answered by the new one. */
      const waiting = [...state.pending.entries()];
      state.worker.terminate();
      start();
      for (const [, other] of waiting) state.worker.postMessage(other.message);
      say("Run stopped · reloading the engine…", "busy");
    }
  }

  async function bodyText(input, init) {
    if (init && init.body != null) {
      return typeof init.body === "string" ? init.body : await new Response(init.body).text();
    }
    if (input instanceof Request) return await input.clone().text();
    return null;
  }

  window.fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input), location.href);
    if (url.origin !== location.origin || !url.pathname.startsWith("/api/")) {
      return realFetch(input, init);
    }
    const method = ((init && init.method) || (input instanceof Request && input.method) ||
                    "GET").toUpperCase();
    const signal = (init && init.signal) || (input instanceof Request ? input.signal : null);
    if (signal && signal.aborted) throw new DOMException("The run was stopped.", "AbortError");
    const stream = url.pathname === "/api/run/stream";
    const message = {
      type: "request", id: state.nextId++, method,
      path: url.pathname, body: await bodyText(input, init), stream,
    };

    return new Promise((resolve, reject) => {
      const job = { resolve, reject, path: url.pathname, message };
      if (stream) {
        /* The worker sends NDJSON lines as the run reports; they go into the
           response body as they come, which is what the studio's reader wants. */
        let controller;
        const body = new ReadableStream({ start(c) { controller = c; } });
        job.line = (line) => controller.enqueue(encoder.encode(line + "\n"));
        job.end = () => controller.close();
        job.reject = (error) => { try { controller.error(error); } catch { /* closed */ }
                                  reject(error); };
        resolve(new Response(body, {
          status: 200,
          headers: { "Content-Type": "application/x-ndjson; charset=utf-8" },
        }));
      }
      state.pending.set(message.id, job);
      if (signal) signal.addEventListener("abort", () => stop(message.id), { once: true });
      state.worker.postMessage(message);
    });
  };

  /* Started at once, not on DOMContentLoaded: the studio's first request can
     come before then, and the download is the slow part. */
  start();

})();
