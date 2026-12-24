"""Build the studio as static files that run the engine in the browser.

    python tools/build_web.py [--out build/web] [--pyodide URL] [--serve [PORT]]

``--serve`` then serves the result on http://127.0.0.1:8000 with the headers
the host would send. Any static server works, but ``python -m http.server``
sends no isolation headers (so Stop reloads the engine instead of interrupting
it) and on some Windows machines labels ``.js`` as text, which a module worker
refuses.

The result needs no server of ours: the studio page, a shim that answers its
``/api/...`` requests (web/maiman-web.js), a Web Worker that runs the engine
under Pyodide (web/engine-worker.js), and the engine itself as a zip of the
``maiman`` package plus web/maiman_web.py. Pyodide and numpy come from the
Pyodide CDN unless ``--pyodide`` points somewhere else. Any static host will
serve it; ``_headers`` is Cloudflare Pages' way of asking for cross-origin
isolation, which is what lets the Stop button interrupt a run in place.

A prototype: see web/README.md for what it is and is not yet.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import functools
import hashlib
import http.server
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "maiman"
WEB = ROOT / "web"
STUDIO = PACKAGE / "studio" / "index.html"

#: The Pyodide release the build was tested against. Its numpy is 2.4.x on
#: CPython 3.14, inside the package's supported range.
PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/"

#: The engine: a zip of the package, base64 inside a JSON file. Not a .zip,
#: nor any binary file: download managers (Internet Download Manager in Edge,
#: for one) take over any request answered as application/octet-stream for a
#: URL with an extension, .zip, .pyz and .dat alike, and hand the page an empty
#: response. The engine then never loads and every run ends without a result.
#: They leave JSON alone, and every static host serves .json as JSON. Hosts
#: compress JSON, so base64 costs little on the wire.
ENGINE = "maiman-engine.json"

#: Asks the browser for cross-origin isolation (SharedArrayBuffer, so Stop can
#: interrupt a run). `credentialless` rather than `require-corp` so the
#: Pyodide CDN does not have to opt in. The engine archive is the one file that
#: changes with every build, so it is the one that is not cached for long.
HEADERS = """\
/*
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: credentialless
  X-Content-Type-Options: nosniff

/index.html
  Cache-Control: no-cache

/maiman-engine.json
  Cache-Control: no-cache
"""


def engine_archive(target: Path) -> str:
    """Zip the package (less the studio page, which the browser already has).

    Written as ``{"format": "zip", "base64": ...}``; see :data:`ENGINE`.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(PACKAGE.rglob("*")):
            relative = path.relative_to(PACKAGE.parent)
            if path.is_dir() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            if path.parent.name == "studio":
                continue
            archive.write(path, relative.as_posix())
        archive.write(WEB / "maiman_web.py", "maiman_web.py")
    data = buffer.getvalue()
    payload = {"format": "zip", "base64": base64.b64encode(data).decode("ascii")}
    target.write_text(json.dumps(payload), encoding="ascii")
    return hashlib.sha256(data).hexdigest()[:12]


def studio_page(pyodide: str, engine: str) -> str:
    """The studio as shipped, with the shim loaded ahead of its own script."""
    page = STUDIO.read_text(encoding="utf-8")
    tag = f'<script src="maiman-web.js" data-pyodide="{pyodide}" data-engine="{engine}"></script>\n'
    marker = "\n<script>"
    at = page.find(marker)
    if at < 0:
        raise SystemExit("could not find the studio's first <script> to load the shim before")
    page = page[: at + 1] + tag + page[at + 1 :]
    # `maiman serve` names the encoding in its Content-Type header; a static
    # host may not, and the page is full of em dashes and arrows. Said in the
    # document too, near enough the top that the browser reads it first.
    head = page.find(">", page.find("<html")) + 1
    return page[:head] + '\n<meta charset="utf-8">' + page[head:]


def build(out: Path, pyodide: str) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    digest = engine_archive(out / ENGINE)
    (out / "index.html").write_text(
        studio_page(pyodide, f"{ENGINE}?v={digest}"), encoding="utf-8"
    )
    for name in ("maiman-web.js", "engine-worker.js"):
        shutil.copyfile(WEB / name, out / name)
    (out / "_headers").write_text(HEADERS, encoding="utf-8")
    size = sum(p.stat().st_size for p in out.iterdir())
    print(f"built {out} ({size / 1e6:.1f} MB, engine {digest}, pyodide {pyodide})")


class _Static(http.server.SimpleHTTPRequestHandler):
    """A static file server that sends what ``_headers`` asks a host to send."""

    extensions_map = {  # noqa: RUF012 -- the base class declares it this way
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
        ".html": "text/html; charset=utf-8",
    }

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def serve(out: Path, port: int) -> None:
    handler = functools.partial(_Static, directory=str(out))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        print(f"serving {out} on http://127.0.0.1:{port}/  (ctrl+c to stop)")
        with contextlib.suppress(KeyboardInterrupt):
            httpd.serve_forever()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "web")
    parser.add_argument(
        "--pyodide",
        default=PYODIDE,
        help="base URL of a Pyodide distribution, ending in '/' (default: the CDN)",
    )
    parser.add_argument(
        "--serve",
        type=int,
        nargs="?",
        const=8000,
        metavar="PORT",
        help="serve the build on 127.0.0.1 afterwards (default port 8000)",
    )
    args = parser.parse_args(argv)
    if not args.pyodide.endswith("/"):
        args.pyodide += "/"
    build(args.out, args.pyodide)
    if args.serve:
        serve(args.out, args.serve)
    return 0


if __name__ == "__main__":
    sys.exit(main())
