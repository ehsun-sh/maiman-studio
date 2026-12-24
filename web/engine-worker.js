/* The Maiman engine, running in a Web Worker under Pyodide.

   The studio page asks for `/api/...` exactly as it does of `maiman serve`;
   maiman-web.js catches those requests and posts them here. This worker loads
   CPython compiled to WebAssembly, numpy, and the maiman package, then answers
   each request through web/maiman_web.py, which calls the same functions the
   HTTP server calls.

   A worker rather than the page's own thread, because a run is synchronous
   Python: on the page it would freeze every click and redraw until it ended.
   A module worker, because current Pyodide refuses to load in a classic one.

   Messages in:   {type: "init", pyodide, engine, interrupt?}
                  {type: "request", id, method, path, body, stream}
   Messages out:  {type: "status", stage, seconds}      while loading
                  {type: "ready", seconds, versions}    once, when it can answer
                  {type: "failed", error}               if it never can
                  {type: "start", id}                   a request began running
                  {type: "line", id, line}              one NDJSON line (stream)
                  {type: "response", id, status, body, ms}
*/
let py = null;
let bridge = null;
let interrupt = null;
let ready = null;
const started = performance.now();

function seconds() {
  return (performance.now() - started) / 1000;
}

function status(stage) {
  self.postMessage({ type: "status", stage, seconds: seconds() });
}

async function load(config) {
  status("runtime");
  const { loadPyodide } = await import(config.pyodide + "pyodide.mjs");
  py = await loadPyodide({ indexURL: config.pyodide });
  if (config.interrupt) py.setInterruptBuffer(config.interrupt);

  status("numpy");
  await py.loadPackage("numpy");

  status("engine");
  const response = await fetch(config.engine);
  if (!response.ok) throw new Error(`engine archive: ${response.status} ${response.statusText}`);
  /* A zip, base64 in JSON (see ENGINE in tools/build_web.py): a download
     manager in the browser would grab a binary file and leave us nothing. */
  const text = await response.text();
  let engine;
  try { engine = JSON.parse(text); } catch {
    throw new Error(`engine archive: ${text.length ? "not JSON" : "empty response"} ` +
                    "(a download manager may have taken it)");
  }
  const binary = atob(engine.base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  py.unpackArchive(bytes, engine.format, { extractDir: "/home/pyodide/engine" });
  py.runPython("import sys; sys.path.insert(0, '/home/pyodide/engine')");

  /* Importing maiman registers every component, which is most of the work of
     the first request. Done here so that cost lands in the load time, where it
     is reported, and not in the first Run, where it would look like the run. */
  status("import");
  bridge = py.pyimport("maiman_web");
  const versions = py.runPython(
    "import sys, numpy, maiman; " +
    "f'{maiman.__version__}|{numpy.__version__}|{sys.version.split()[0]}'"
  ).split("|");
  self.postMessage({
    type: "ready",
    seconds: seconds(),
    versions: { maiman: versions[0], numpy: versions[1], python: versions[2] },
  });
}

function answer(message) {
  const t0 = performance.now();
  if (interrupt) Atomics.store(interrupt, 0, 0);
  self.postMessage({ type: "start", id: message.id });
  if (message.stream) {
    bridge.stream_run(message.body, (line) =>
      self.postMessage({ type: "line", id: message.id, line }));
    self.postMessage({ type: "response", id: message.id, status: 200, body: null,
                       ms: performance.now() - t0 });
    return;
  }
  const result = bridge.handle(message.method, message.path, message.body);
  const [code, body] = result.toJs();
  result.destroy();
  self.postMessage({ type: "response", id: message.id, status: code, body,
                     ms: performance.now() - t0 });
}

self.onmessage = async (event) => {
  const message = event.data;
  if (message.type === "init") {
    interrupt = message.interrupt || null;
    ready = load(message).catch((error) => {
      self.postMessage({ type: "failed", error: String(error && error.message || error) });
      throw error;
    });
    return;
  }
  if (message.type !== "request") return;
  try {
    await ready;
  } catch (error) {
    self.postMessage({
      type: "response", id: message.id, status: 503, ms: 0,
      body: JSON.stringify({ error: `the in-browser engine did not load: ${error.message || error}` }),
    });
    return;
  }
  try {
    answer(message);
  } catch (error) {
    self.postMessage({
      type: "response", id: message.id, status: 500, ms: 0,
      body: JSON.stringify({ error: `engine worker: ${error.message || error}` }),
    });
  }
};
