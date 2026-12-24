"""The session server's routes, answered inside the browser.

The studio talks to its engine through ``fetch("/api/...")``. Served by
``maiman serve`` those requests reach :class:`maiman.server.StudioHandler`; in
the web build they never leave the tab. ``engine-worker.js`` runs this module
under Pyodide and hands it each request, and it answers through the very same
functions the HTTP handler calls -- :func:`maiman.server.run_project`,
:func:`~maiman.server.run_sweep` and the rest -- so the numbers a browser run
produces are the numbers a local run produces, and a refusal reads the same.

What differs is only what a browser cannot do:

* **No threads.** WebAssembly in a worker has one, so sweeps run their points
  one after another (``SWEEP_WORKERS = 1``). Same results, in the same order;
  only slower on a machine with cores to spare.
* **No socket.** The status and body go back to JavaScript as a pair, and the
  shim builds a ``Response`` out of them.
"""

from __future__ import annotations

import json
import time
import traceback
from collections.abc import Callable
from http import HTTPStatus
from typing import Any

from maiman import __version__, manifests, server
from maiman.graph import Progress

# One thread is all a worker has. sweep() runs its points in sequence when it
# is given one lane, and never touches ThreadPoolExecutor.
server.SWEEP_WORKERS = 1

_POST: dict[str, Callable[[Any], dict[str, Any]]] = {
    "/api/run": server.run_project,
    "/api/sweep": server.run_sweep,
    "/api/spectrum": server.run_spectrum,
    "/api/goal-seek": server.run_goal_seek,
    "/api/theory": server.run_theory,
    "/api/export/python": server.export_python,
}


def _dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, allow_nan=False)


def _refusal(error: server.RequestError) -> tuple[int, str]:
    payload: dict[str, Any] = {"error": error.message}
    if error.detail:
        payload["detail"] = error.detail
    return int(error.status), _dump(payload)


def _parse(body: str | None) -> Any:
    if not body:
        raise server.RequestError(HTTPStatus.BAD_REQUEST, "empty request body")
    if len(body) > server.MAX_BODY:
        raise server.RequestError(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            f"request body of {len(body)} bytes exceeds the limit of {server.MAX_BODY}",
        )
    try:
        return json.loads(body)
    except json.JSONDecodeError as error:
        raise server.RequestError(
            HTTPStatus.BAD_REQUEST, f"body is not valid JSON: {error}"
        ) from error


def handle(method: str, route: str, body: str | None) -> tuple[int, str]:
    """Answer one request as ``(status, json text)``, as the HTTP handler would."""
    route = route.split("?", 1)[0].rstrip("/") or "/"
    try:
        if method == "GET" and route == "/api/health":
            return 200, _dump(
                {
                    "status": "ok",
                    "components": len(manifests()),
                    "version": __version__,
                    "runtime": "pyodide",
                }
            )
        if method == "GET" and route == "/api/manifests":
            return 200, _dump({"manifests": manifests()})
        if method == "POST" and route in _POST:
            return 200, _dump(_POST[route](_parse(body)))
        raise server.RequestError(HTTPStatus.NOT_FOUND, f"no route {route!r}")
    except server.RequestError as error:
        return _refusal(error)
    except KeyboardInterrupt:
        # The page's Stop button, delivered through Pyodide's interrupt buffer.
        return 499, _dump({"error": "stopped"})
    except Exception as error:
        traceback.print_exc()
        return 500, _dump(
            {
                "error": f"the run failed unexpectedly: {type(error).__name__}: {error}",
                "detail": "The full traceback is in the browser console.",
            }
        )


def stream_run(body: str | None, emit: Callable[[str], None]) -> None:
    """``/api/run/stream``: NDJSON lines handed to ``emit`` one at a time.

    The same contract as :meth:`maiman.server.StudioHandler._stream_run` --
    any number of ``progress`` lines, then exactly one ``result`` or ``error``
    -- so the page's reader cannot tell which of the two it is talking to.
    """
    last = 0.0

    def progress(report: Progress) -> None:
        nonlocal last
        now = time.monotonic()
        if now - last < server.PROGRESS_INTERVAL and report.index < report.total:
            return
        last = now
        emit(
            _dump(
                {
                    "progress": {
                        "label": report.label,
                        "index": report.index,
                        "total": report.total,
                        "fraction": report.fraction,
                    }
                }
            )
        )

    try:
        emit(_dump({"result": server.run_project(_parse(body), progress=progress)}))
    except server.RequestError as error:
        emit(_dump({"error": error.message, "status": int(error.status)}))
    except KeyboardInterrupt:
        emit(_dump({"error": "stopped", "status": 499}))
    except Exception as error:
        traceback.print_exc()
        emit(_dump({"error": f"{type(error).__name__}: {error}", "status": 500}))
