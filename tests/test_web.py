"""The in-browser build: web/maiman_web.py and tools/build_web.py.

The bridge is ordinary Python, so it is tested here under CPython; the same
module runs under Pyodide in the browser. What these hold it to is the one
promise it makes -- that the studio cannot tell it from ``maiman serve`` --
plus the shape of what the build writes. Whether Pyodide actually loads it is
a browser's question, answered by hand (web/README.md), not by CI.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from maiman import server

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "maiman" / "ook_eye.maiman"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bridge() -> Iterator[ModuleType]:
    # Importing the bridge sets server.SWEEP_WORKERS for the browser; put it
    # back so the rest of the suite sees the server it is testing.
    before = server.SWEEP_WORKERS
    yield _load("maiman_web", ROOT / "web" / "maiman_web.py")
    server.SWEEP_WORKERS = before
    sys.modules.pop("maiman_web", None)


@pytest.fixture(scope="module")
def builder() -> ModuleType:
    return _load("build_web", ROOT / "tools" / "build_web.py")


def _answer(bridge: ModuleType, method: str, route: str, body: Any = None) -> tuple[int, Any]:
    text = body if body is None or isinstance(body, str) else json.dumps(body)
    status, payload = bridge.handle(method, route, text)
    return status, json.loads(payload)


def test_sweeps_run_on_one_thread(bridge: ModuleType) -> None:
    # A worker has no threads to give a ThreadPoolExecutor.
    assert server.SWEEP_WORKERS == 1


def test_health_and_manifests(bridge: ModuleType) -> None:
    status, health = _answer(bridge, "GET", "/api/health")
    assert status == 200 and health["status"] == "ok" and health["runtime"] == "pyodide"
    status, body = _answer(bridge, "GET", "/api/manifests")
    assert status == 200 and len(body["manifests"]) == health["components"]


def test_run_matches_the_server(bridge: ModuleType) -> None:
    document = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    status, body = _answer(bridge, "POST", "/api/run", document)
    assert status == 200
    assert body == json.loads(json.dumps(server.run_project(document), allow_nan=False))


def test_refusals_read_as_the_server_writes_them(bridge: ModuleType) -> None:
    assert _answer(bridge, "POST", "/api/run", "{not json")[0] == 400
    assert _answer(bridge, "POST", "/api/run", None)[0] == 400
    status, body = _answer(bridge, "POST", "/api/nowhere", {})
    assert status == 404 and "nowhere" in body["error"]
    status, body = _answer(bridge, "POST", "/api/run", {"nodes": [{"id": "x", "type": "Nope"}]})
    assert status == 400 and body["error"]


def test_stream_is_progress_then_one_result(bridge: ModuleType) -> None:
    lines: list[dict[str, Any]] = []
    bridge.stream_run(EXAMPLE.read_text(encoding="utf-8"), lambda s: lines.append(json.loads(s)))
    assert lines and all("progress" in line for line in lines[:-1])
    assert "result" in lines[-1] and lines[-1]["result"]["results"]


def test_stream_reports_a_refusal_in_the_body(bridge: ModuleType) -> None:
    lines: list[dict[str, Any]] = []
    bridge.stream_run("[]", lambda s: lines.append(json.loads(s)))
    assert len(lines) == 1 and lines[0]["status"] == 400


def test_sweep(bridge: ModuleType) -> None:
    document = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    laser = next(n["id"] for n in document["nodes"] if n["type"] == "CWLaser")
    axis = {"node": laser, "parameter": "power", "values": [-3, 0]}
    request = {"project": document, "axis": axis}
    status, body = _answer(bridge, "POST", "/api/sweep", request)
    assert status == 200 and [p["value"] for p in body["points"]] == [-3, 0]


def test_build_writes_a_static_site(builder: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "web"
    builder.build(out, "https://example.invalid/pyodide/")
    names = {p.name for p in out.iterdir()}
    want = {"index.html", "maiman-web.js", "engine-worker.js", "maiman-engine.json", "_headers"}
    assert want <= names

    page = (out / "index.html").read_text(encoding="utf-8")
    shim = page.index('<script src="maiman-web.js"')
    assert shim < page.index("<script>"), "the shim must wrap fetch before the studio runs"
    assert 'data-pyodide="https://example.invalid/pyodide/"' in page
    assert page.index('<meta charset="utf-8">') < 200

    engine = json.loads((out / "maiman-engine.json").read_text(encoding="ascii"))
    assert engine["format"] == "zip"
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(engine["base64"]))) as archive:
        contents = set(archive.namelist())
    assert {"maiman_web.py", "maiman/__init__.py", "maiman/server.py"} <= contents
    assert "maiman/data/pcs_block_order.npy" in contents
    assert not any("__pycache__" in name or "/studio/" in name for name in contents)
    assert "Cross-Origin-Embedder-Policy" in (out / "_headers").read_text(encoding="utf-8")
