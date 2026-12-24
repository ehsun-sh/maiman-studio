# Maiman Studio in the browser (prototype)

The studio, with the engine running inside the tab: no `maiman serve`, no
server of ours at all. The whole thing is static files, so any static host
(Cloudflare Pages, GitHub Pages, a bucket) can serve it.

```sh
python tools/build_web.py --serve        # builds build/web/ and serves it on :8000
```

Open http://127.0.0.1:8000. The first load downloads Pyodide and numpy from the
Pyodide CDN; after that the browser has them cached.

## How it works

The studio talks to its engine only through `fetch("/api/...")`. The web build
adds one script ahead of the studio's own, and changes nothing else in the page.

| File | Role |
|---|---|
| `web/maiman-web.js` | Wraps `window.fetch`. Requests to `/api/*` go to the worker; everything else goes out as usual. Builds the `Response` objects, including the NDJSON stream that `/api/run/stream` returns, and handles Stop. |
| `web/engine-worker.js` | A module Web Worker. Loads Pyodide (CPython 3.14 as WebAssembly), numpy and the engine zip, then answers each request. |
| `web/maiman_web.py` | Python side of that. Calls the same `maiman.server` functions the HTTP handler calls (`run_project`, `run_sweep`, ...), so results and error messages are the same. |
| `tools/build_web.py` | Writes `build/web/`: the studio page with the shim injected, the two scripts, `maiman-engine.json` (a zip of the package plus the bridge, base64 in JSON, about 0.7 MB and 0.5 MB compressed; see below) and `_headers` for Cloudflare Pages. |

**Stop.** When the page is cross-origin isolated (the build's `_headers` asks
for it, and `--serve` sends it), a SharedArrayBuffer lets the worker raise
`KeyboardInterrupt` inside a run, so it stops right away. Without isolation the
worker is replaced and the engine reloads, which takes a few seconds.

**Sweeps** run their points one at a time (`SWEEP_WORKERS = 1`). A worker has
only one thread, so it cannot use the server's thread pool.

## Measured (2026-12-24)

Headless Chromium in a 4-core cloud container, Pyodide 314.0.8 (Python 3.14.2).
The numpy there was 2.6.0rc1 because the CDN was unreachable from the
container. A real deployment gets Pyodide's own numpy 2.4.6.

- **Engine ready:** 5 to 7 s after the page opens, with every file already
  local. On a real first visit you also download about 19 MB (Pyodide 9.6 MB,
  its stdlib 2.5 MB, numpy 5.3 MB, the studio 1.4 MB, the engine 0.5 MB). The
  palette and canvas work while that loads.
- **All 49 examples run** and give the same numbers as native CPython (the
  worst relative difference in any scalar was 1.6e-12).
- **Speed:** a median of 2x slower than native Python, between 1x and 3.7x.
  34 of the 49 examples finish in under 0.3 s and 39 in under 1 s. The slowest:

  | Example | Native | Browser |
  |---|---:|---:|
  | tilted_grating | 27.5 s | 84.7 s |
  | dwdm_link | 11.7 s | 21.8 s |
  | lpg_pair | 6.1 s | 15.9 s |
  | mode_partition | 5.0 s | 12.3 s |
  | coherent_sdfec | 3.4 s | 10.4 s |
  | zr400 | 0.41 s | 1.32 s |

- **Sweep:** pam4_lane, 8 points of laser power: 7.8 s in the browser against
  3.5 s for native Python running the points one after another.
- **Stop** during tilted_grating: with isolation the next run started 30 ms
  later; without it, 4.7 s later, after the engine reloaded.

**Download managers.** Internet Download Manager's browser extension takes
over any request answered as `application/octet-stream` for a URL with an
extension, and hands the page an empty response. Served as `maiman-engine.zip`
the engine never loaded in Edge with IDM installed, and every run ended with
"the run ended without a result". It leaves JSON alone, hence the base64. If
the engine still cannot load, the run now says so in the log instead.

## Not done yet

- No deployment. `_headers` is written, but nothing is published.
- Pyodide comes from the jsDelivr CDN. `--pyodide URL` points the build at a
  self-hosted copy instead.
- The server's request limits (`MAX_SAMPLES` and the sweep caps) apply as they
  are. A browser tab has less memory than a desktop process, so the largest
  windows may need a lower limit here.
- No CI check that loads the build in a real browser. `tests/test_web.py`
  covers the bridge under CPython and what the build writes.
- The desktop and `maiman serve` paths are unchanged. This build is extra.
