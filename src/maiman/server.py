"""The session server: the engine, over HTTP, for the interface to call.

The studio has always been a picture of an application. This is the part that
makes it one — the thing that lets pressing Run produce a number that did not
exist before.

**It is an ordinary client of the public API.** Every endpoint here is a thin
wrapper over something a script can already call: :func:`maiman.manifests`,
:func:`maiman.project.graph_from_dict`, :meth:`maiman.Graph.run`. Nothing in
this module knows any physics, and nothing in the engine knows this module
exists. If a feature is not reachable from Python it is not reachable from the
interface either, which is the constraint that keeps the two from drifting.

**No new dependencies.** The engine's only dependency is numpy, deliberately,
and a local design tool talking to one browser tab does not need a web
framework to do it. ``http.server`` is enough, is in the standard library, and
adds nothing to what someone installing this has to trust.

**Loopback only, by default.** ``/api/run`` accepts a graph description and
executes it. The registry already makes that far less dangerous than it sounds
— a project file may only *name* components that are already registered, never
import a dotted path, so opening one is not equivalent to running its author's
code. What remains is resource exhaustion: a graph is arbitrary work, and a
window big enough will occupy a core for a long time. So the socket binds to
127.0.0.1 unless a host is given explicitly, and a run is refused before it
starts if its window exceeds :data:`MAX_SAMPLES`.

Run it with ``maiman serve`` (or ``python -m maiman.server``) and open the
printed URL.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
import traceback
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any

import numpy as np

from . import __version__, manifests
from .analysis import theoretical_ber
from .encoding import EncodingError, encode, encode_results, scalars
from .graph import Graph, GraphError, Progress, Results
from .project import ProjectError, component_from_dict, graph_from_dict, to_python, ui_from_dict
from .registry import UnknownComponentError
from .sweep import goal_seek, sweep

#: Largest simulation window a request may ask for, in samples per port.
#: ``sequence_length * samples_per_symbol``. Generous for interactive work — the
#: coherent example runs at 16384 — and small enough that a mistyped zero cannot
#: take the server away from the person using it.
MAX_SAMPLES = 4_194_304

#: Largest request body accepted, in bytes. A project file describing a link is
#: kilobytes; anything approaching this is not one.
MAX_BODY = 8 * 1024 * 1024

#: Where the interface is served from. The studio is a single file with no build
#: step, which is what lets the whole application be opened from a checkout.
#:
#: It lives *inside the package* so that it also travels in the wheel. It used to
#: sit in ``docs/``, three directories above this one — which resolves from a
#: checkout and nowhere else, so ``pip install maiman`` produced a server with no
#: interface to serve. Reached through :mod:`importlib.resources` rather than
#: ``__file__`` because that is what a packaged resource is addressed by, and it
#: keeps working if the distribution is ever imported from an archive.
STUDIO = resources.files("maiman") / "studio" / "index.html"


class RequestError(Exception):
    """A request that is wrong in a way the client can fix.

    Carries the status to answer with, so the handler does not have to guess
    which failures are the caller's fault and which are the server's.
    """

    def __init__(self, status: HTTPStatus, message: str, detail: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.detail = detail


def _build(document: dict[str, Any]) -> Graph:
    """The graph a project document describes, or a refusal saying whose fault it is.

    Shared by every endpoint that takes a project, so that a malformed document
    is answered the same way whether it arrived to be run once or swept.

    The window is checked *before* the graph is built, because the point is to
    refuse the work rather than to discover part-way through that it was too
    much.
    """
    if not isinstance(document, dict):
        raise RequestError(HTTPStatus.BAD_REQUEST, "the request body must be a JSON object")

    context = document.get("context")
    if isinstance(context, dict):
        window = int(context.get("sequence_length", 0)) * int(context.get("samples_per_symbol", 1))
        if window > MAX_SAMPLES:
            raise RequestError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"a window of {window} samples exceeds the server limit of {MAX_SAMPLES}",
                "Reduce sequence_length or samples_per_symbol, or run it from Python, "
                "where nothing is holding a browser open while it works.",
            )

    try:
        return graph_from_dict(document)
    except UnknownComponentError as error:
        raise RequestError(HTTPStatus.BAD_REQUEST, str(error)) from error
    except (ProjectError, GraphError, ValueError, TypeError, KeyError) as error:
        raise RequestError(
            HTTPStatus.BAD_REQUEST, f"the project could not be built: {error}"
        ) from error


def _context(graph: Graph) -> dict[str, Any]:
    """What the run was actually done at, echoed back so the client need not assume."""
    return {
        "bit_rate": graph.ctx.bit_rate,
        "samples_per_symbol": graph.ctx.samples_per_symbol,
        "sequence_length": graph.ctx.sequence_length,
        "seed": graph.ctx.seed,
        "precision": graph.ctx.precision,
        "num_samples": graph.ctx.num_samples,
    }


def _execute(graph: Graph, progress: Callable[[Progress], None] | None = None) -> Results:
    """Run a graph, mapping the two ways it can refuse onto the caller's fault."""
    try:
        return graph.run(progress=progress)
    except GraphError as error:
        # A wiring or validation problem: the graph as described cannot run, and
        # the person who described it is the one who can fix it.
        raise RequestError(HTTPStatus.UNPROCESSABLE_ENTITY, str(error)) from error
    except (ValueError, TypeError) as error:
        # A component rejecting its own parameters or its input. Also the
        # caller's to fix, and its message is written for them.
        raise RequestError(HTTPStatus.UNPROCESSABLE_ENTITY, str(error)) from error


def run_project(
    document: dict[str, Any],
    *,
    progress: Callable[[Progress], None] | None = None,
) -> dict[str, Any]:
    """Build the graph a project document describes, run it, and reduce the results.

    The whole of what the server does that is worth testing, separated from the
    HTTP that carries it so that it can be tested without a socket.

    ``progress`` is handed straight to :meth:`Graph.run`. It is called from this
    thread while the run is in flight, which is the only way a caller learns
    anything before the run is over.
    """
    graph = _build(document)
    results = _execute(graph, progress)
    try:
        encoded = encode_results(results)
    except EncodingError as error:
        raise RequestError(HTTPStatus.INTERNAL_SERVER_ERROR, str(error)) from error

    return {
        "results": encoded,
        "context": _context(graph),
        "ui": ui_from_dict(document),
    }


#: How many sweep points the server runs at once. A browser is holding a
#: connection open for the whole of a sweep, which is the case parallelism was
#: built for — and the numbers do not depend on it, so this is a speed knob and
#: not a behaviour one.
#:
#: Capped rather than one per core. The box is running an interactive tool and
#: very likely the editor the graph was drawn in; taking every core for a curve
#: somebody asked for by clicking a button is not a trade a design tool gets to
#: make on its own. Past four workers a split-step sweep is memory-bound anyway
#: and the fifth buys almost nothing.
SWEEP_WORKERS = 4

#: Shortest gap between two progress lines, in seconds. Twenty a second is
#: already past what anybody reads off a moving bar, and a split step can report
#: thousands of times in that window.
PROGRESS_INTERVAL = 0.05

#: Most points one sweep may ask for. A curve is read, not counted: past a
#: couple of hundred the line stops gaining shape and starts costing minutes.
MAX_SWEEP_POINTS = 256

#: Most repeated runs per point. Repeats are how a noisy measurement becomes a
#: distribution rather than one sample, and the cost is multiplied by the point
#: count, so the product is bounded too.
MAX_SWEEP_RUNS = 64

#: And the product of the two, which is what actually decides how long a browser
#: sits waiting.
MAX_SWEEP_TOTAL = 1024


def run_spectrum(request: dict[str, Any]) -> dict[str, Any]:
    """One block's scattering matrix across a window: the studio's S-matrix pane.

    The request carries a project node -- ``{id, type, config, params}``, as the
    studio holds it -- and optionally ``from_nm``, ``to_nm``, ``points`` and
    ``polarization``; the answer is every non-zero entry as power, phase and
    group delay. It builds the block through
    :func:`maiman.project.component_from_dict` and calls its
    :meth:`~maiman.components.photonic.ScatteringDevice.spectrum`, which is all it
    does: a script gets the same numbers from those two calls.
    """
    if not isinstance(request, dict) or not isinstance(request.get("node"), dict):
        raise RequestError(HTTPStatus.BAD_REQUEST, "expected {'node': {...}} describing one block")
    try:
        component = component_from_dict(request["node"])
    except (ProjectError, UnknownComponentError) as error:
        raise RequestError(HTTPStatus.UNPROCESSABLE_ENTITY, str(error)) from error
    spectrum_of = getattr(component, "spectrum", None)
    if not type(component).spectral or spectrum_of is None:
        raise RequestError(
            HTTPStatus.BAD_REQUEST,
            f"{request['node'].get('type')} is not a scattering device and has no spectrum",
            "Pick a grating, a ring, a coupler or another photonic block.",
        )

    def nanometres(key: str) -> float | None:
        value = request.get(key)
        if value is None:
            return None
        try:
            return float(value) * 1e-9
        except (TypeError, ValueError):
            raise RequestError(HTTPStatus.BAD_REQUEST, f"{key} must be a number") from None

    try:
        spectrum = spectrum_of(
            nanometres("from_nm"),
            nanometres("to_nm"),
            points=int(request.get("points", 801)),
            polarization=str(request.get("polarization", "te")),
        )
    except (TypeError, ValueError) as error:
        raise RequestError(HTTPStatus.BAD_REQUEST, str(error)) from error

    traces = []
    for to, source in spectrum.pairs():
        traces.append(
            {
                "to": to,
                "from": source,
                "power_db": spectrum.power_db(to, source).tolist(),
                "phase_rad": spectrum.phase(to, source).tolist(),
                # Undefined where the entry is too small to have a phase; JSON
                # has no NaN, so those points travel as null and the plot
                # leaves a gap there.
                "group_delay_ps": [
                    None if not np.isfinite(value) else value
                    for value in (spectrum.group_delay(to, source) * 1e12).tolist()
                ],
            }
        )
    return {
        "node": request["node"].get("id"),
        "type": request["node"].get("type"),
        "ports": list(spectrum.ports),
        "wavelength_nm": (spectrum.wavelengths * 1e9).tolist(),
        "traces": traces,
    }


def _project_of(request: Any) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise RequestError(HTTPStatus.BAD_REQUEST, "the request body must be a JSON object")
    document = request.get("project")
    if not isinstance(document, dict):
        raise RequestError(HTTPStatus.BAD_REQUEST, "no 'project' in the request")
    return document


def _target(graph: Graph, node: Any, parameter: Any) -> tuple[str, str]:
    """A ``(label, parameter)`` the graph has, or a refusal naming what it does have."""
    if not isinstance(node, str) or not isinstance(parameter, str):
        raise RequestError(HTTPStatus.BAD_REQUEST, "an axis needs a 'node' and a 'parameter'")
    target = next((c for c in graph.components if c.label == node), None)
    if target is None:
        raise RequestError(
            HTTPStatus.BAD_REQUEST,
            f"no block labelled {node!r} in this project",
            f"blocks are: {', '.join(sorted(c.label for c in graph.components))}",
        )
    if parameter not in type(target).param_specs():
        raise RequestError(
            HTTPStatus.BAD_REQUEST,
            f"{node} has no parameter {parameter!r}",
            f"its parameters are: {', '.join(sorted(type(target).param_specs()))}",
        )
    return node, parameter


def _numbers_of(values: Any, what: str) -> list[float]:
    if not isinstance(values, list) or not values:
        raise RequestError(HTTPStatus.BAD_REQUEST, f"{what} needs a non-empty 'values' list")
    if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in values):
        raise RequestError(HTTPStatus.BAD_REQUEST, f"{what} values must be numbers")
    return [float(v) for v in values]


def run_sweep(request: dict[str, Any]) -> dict[str, Any]:
    """Run one or two parameters over a range and return the numbers at each point.

    ``{"project": {...}, "axis": {"node": "tx", "parameter": "power",
    "values": [...]}, "runs": 1}`` for a curve, or ``"axes": [{...}, {...}]``
    for a surface -- the cartesian product, the last axis varying fastest, as
    :func:`maiman.sweep` orders it. Two axes at most, because that is what a
    heatmap can show; :func:`maiman.sweep` takes any number, so a script that
    wants more still has them.

    Each point carries ``value`` (the first axis's) and ``values``, every axis
    keyed ``"label.parameter"``. Only the scalar results come back -- see
    :func:`maiman.encoding.scalars`.
    """
    document = _project_of(request)
    raw_axes = request.get("axes")
    if raw_axes is None:
        axis = request.get("axis")
        if not isinstance(axis, dict):
            raise RequestError(HTTPStatus.BAD_REQUEST, "no 'axis' in the request")
        raw_axes = [axis]
    if not isinstance(raw_axes, list) or not 1 <= len(raw_axes) <= 2:
        raise RequestError(HTTPStatus.BAD_REQUEST, "'axes' must list one or two axes")
    if not all(isinstance(a, dict) for a in raw_axes):
        raise RequestError(HTTPStatus.BAD_REQUEST, "each axis must be an object")
    axis_values = [_numbers_of(a.get("values"), "the axis") for a in raw_axes]
    count = int(np.prod([len(v) for v in axis_values]))
    if count > MAX_SWEEP_POINTS:
        raise RequestError(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            f"{count} points exceeds the server limit of {MAX_SWEEP_POINTS}",
        )

    try:
        runs = int(request.get("runs", 1))
    except (TypeError, ValueError) as error:
        raise RequestError(HTTPStatus.BAD_REQUEST, "'runs' must be a whole number") from error
    if runs < 1 or runs > MAX_SWEEP_RUNS:
        raise RequestError(
            HTTPStatus.BAD_REQUEST, f"'runs' must be between 1 and {MAX_SWEEP_RUNS}, got {runs}"
        )
    if count * runs > MAX_SWEEP_TOTAL:
        raise RequestError(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            f"{count} points x {runs} runs is {count * runs} simulations, "
            f"over the server limit of {MAX_SWEEP_TOTAL}",
            "Run it from Python, where nothing is holding a browser open while it works.",
        )

    graph = _build(document)
    targets = [_target(graph, a.get("node"), a.get("parameter")) for a in raw_axes]
    if len(set(targets)) != len(targets):
        raise RequestError(HTTPStatus.BAD_REQUEST, "the two axes are the same parameter")

    try:
        result = sweep(
            graph,
            {target: values for target, values in zip(targets, axis_values, strict=True)},
            runs=runs,
            workers=SWEEP_WORKERS,
        )
    except GraphError as error:
        raise RequestError(HTTPStatus.UNPROCESSABLE_ENTITY, str(error)) from error
    except (ValueError, TypeError) as error:
        raise RequestError(HTTPStatus.UNPROCESSABLE_ENTITY, str(error)) from error

    keys = [f"{node}.{parameter}" for node, parameter in targets]
    points = [
        {
            "index": point.index,
            "value": point.values[keys[0]],
            "values": {key: point.values[key] for key in keys},
            "runs": [
                {
                    f"{label}.{port}": scalars(encode(signal))
                    for (label, port), signal in run.items()
                }
                for run in point.runs
            ],
        }
        for point in result.points
    ]
    axes = [
        {"node": node, "parameter": parameter, "values": values}
        for (node, parameter), values in zip(targets, axis_values, strict=True)
    ]
    return {
        "axis": axes[0],
        "axes": axes,
        "runs": runs,
        "points": points,
        "context": _context(graph),
    }


#: Most runs one goal seek may take. A golden-section search shrinks its bracket
#: by 0.618 a run, so 24 runs narrow it ten-thousandfold.
MAX_GOAL_EVALUATIONS = 24


def _metric(results: Results, metric: str) -> float:
    """One scalar from a run, named ``"label.port.field"``."""
    label, port, field = [*metric.split(".", 2), "", ""][:3]
    for (each_label, each_port), signal in results.items():
        if each_label == label and each_port == port:
            value = scalars(encode(signal)).get(field)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise RequestError(
                    HTTPStatus.UNPROCESSABLE_ENTITY, f"{metric} is not a number in this run"
                )
            return float(value)
    raise RequestError(HTTPStatus.BAD_REQUEST, f"no port {label}.{port} in this run")


def run_goal_seek(request: dict[str, Any]) -> dict[str, Any]:
    """Search one parameter for the value that maximises, minimises or reaches a metric.

    ``{"project": {...}, "axis": {"node", "parameter", "low", "high"},
    "metric": "label.port.field", "goal": "max" | "min" | number,
    "tolerance": optional}``. A wrapper over :func:`maiman.sweep.goal_seek`,
    returning the value it settled on and the path of points it ran.
    """
    document = _project_of(request)
    axis = request.get("axis")
    if not isinstance(axis, dict):
        raise RequestError(HTTPStatus.BAD_REQUEST, "no 'axis' in the request")
    low, high = axis.get("low"), axis.get("high")
    if not (
        isinstance(low, int | float)
        and isinstance(high, int | float)
        and not isinstance(low, bool)
        and not isinstance(high, bool)
    ):
        raise RequestError(HTTPStatus.BAD_REQUEST, "the axis needs numeric 'low' and 'high'")
    metric = request.get("metric")
    if not isinstance(metric, str) or metric.count(".") < 2:
        raise RequestError(HTTPStatus.BAD_REQUEST, "'metric' must be 'label.port.field'")
    goal = request.get("goal", "max")
    if not (
        goal in ("max", "min") or (isinstance(goal, int | float) and not isinstance(goal, bool))
    ):
        raise RequestError(HTTPStatus.BAD_REQUEST, "'goal' must be 'max', 'min' or a number")
    tolerance = request.get("tolerance")
    if tolerance is not None and not isinstance(tolerance, int | float):
        raise RequestError(HTTPStatus.BAD_REQUEST, "'tolerance' must be a number")

    graph = _build(document)
    target = _target(graph, axis.get("node"), axis.get("parameter"))
    try:
        found = goal_seek(
            graph,
            target,
            lambda results: _metric(results, metric),
            low=float(low),
            high=float(high),
            goal=goal,
            tolerance=None if tolerance is None else float(tolerance),
            max_evaluations=MAX_GOAL_EVALUATIONS,
        )
    except GraphError as error:
        raise RequestError(HTTPStatus.UNPROCESSABLE_ENTITY, str(error)) from error
    except (ValueError, TypeError) as error:
        raise RequestError(HTTPStatus.UNPROCESSABLE_ENTITY, str(error)) from error
    return {
        "axis": {"node": target[0], "parameter": target[1], "low": low, "high": high},
        "metric": metric,
        "goal": goal,
        "value": found.value,
        "measured": found.metric,
        "converged": found.converged,
        "path": [{"value": x, "metric": y} for x, y in found.path],
    }


def run_theory(request: dict[str, Any]) -> dict[str, Any]:
    """Closed-form BER for a format at each of a list of operating points.

    ``{"format": "16qam", "x": "snr_db", "values": [...]}``, with ``x`` one of
    ``q``, ``snr_db`` or ``osnr_db`` (the last also needing ``symbol_rate`` and,
    optionally, ``polarizations``). The curve a sweep is read against comes from
    :func:`maiman.analysis.theoretical_ber`, never from the page.
    """
    if not isinstance(request, dict):
        raise RequestError(HTTPStatus.BAD_REQUEST, "the request body must be a JSON object")
    fmt = request.get("format")
    x = request.get("x")
    if not isinstance(fmt, str):
        raise RequestError(HTTPStatus.BAD_REQUEST, "no 'format' in the request")
    if x not in ("q", "snr_db", "osnr_db"):
        raise RequestError(HTTPStatus.BAD_REQUEST, "'x' must be 'q', 'snr_db' or 'osnr_db'")
    raw = request.get("values")
    if not isinstance(raw, list) or len(raw) > 4096:
        raise RequestError(HTTPStatus.BAD_REQUEST, "'values' must be a list of at most 4096")
    symbol_rate = request.get("symbol_rate")
    polarizations = request.get("polarizations", 2)
    ber: list[float | None] = []
    try:
        for value in raw:
            if value is None or isinstance(value, bool) or not isinstance(value, int | float):
                ber.append(None)
                continue
            ber.append(
                theoretical_ber(
                    fmt,
                    **{x: float(value)},
                    symbol_rate=None if symbol_rate is None else float(symbol_rate),
                    polarizations=int(polarizations),
                )
            )
    except (ValueError, TypeError) as error:
        raise RequestError(HTTPStatus.BAD_REQUEST, str(error)) from error
    return {"format": fmt, "x": x, "values": raw, "ber": ber}


def export_python(document: dict[str, Any]) -> dict[str, Any]:
    """The project as a runnable script: :func:`maiman.project.to_python`."""
    if not isinstance(document, dict):
        raise RequestError(HTTPStatus.BAD_REQUEST, "the request body must be a JSON object")
    _build(document)  # refused here, in the same words as a run, if it would not load
    return {"source": to_python(document)}


class StudioHandler(BaseHTTPRequestHandler):
    """Routes. Deliberately few."""

    server_version = "maiman"
    sys_version = ""

    #: http.server speaks HTTP/1.0 unless told otherwise, which costs a fresh
    #: connection per request and leaves cache directives on weaker footing than
    #: they should be — `Cache-Control: no-store` is an HTTP/1.1 header, and the
    #: page is edited between reloads constantly. Every response here already
    #: carries an accurate Content-Length, which is what 1.1 requires to keep a
    #: connection open, so this is an unset switch rather than a change.
    protocol_version = "HTTP/1.1"

    # -- plumbing ---------------------------------------------------------

    def _send(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self._unread():
            # The body this request declared was never read, so where the next
            # request starts is lost: on a kept-alive connection its first bytes
            # would be the tail of this one. Say so, and hang up after the reply.
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)
        if self.close_connection and self._unread():
            self._linger()

    def _unread(self) -> bool:
        """Whether the request declared a body that has not been read."""
        if getattr(self, "_body_read", False):
            return False
        try:
            return int(self.headers.get("Content-Length", "0")) > 0
        except ValueError:
            return False

    def _linger(self) -> None:
        """Hang up without a reset: finish the reply, then drain what the client is still sending.

        Closing a socket with unread data in its buffer sends a reset, and a reset can
        reach the client before the reply does -- it sees the connection aborted, not the
        413. So the write side is shut first, which sends the reply and an end of stream,
        and what arrives after is read and thrown away, for a short while and up to a
        limit, until the client closes its end.
        """
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(0.5)
            deadline = time.monotonic() + 0.5
            drained = 0
            while drained < 1 << 20 and time.monotonic() < deadline:
                chunk = self.connection.recv(65536)
                if not chunk:
                    break
                drained += len(chunk)
        except OSError:
            pass

    def _fail(self, error: RequestError) -> None:
        payload: dict[str, Any] = {"error": error.message}
        if error.detail:
            payload["detail"] = error.detail
        self._send(error.status, payload)

    def _body(self) -> Any:
        """The decoded request body, whatever JSON type it turned out to be.

        Deliberately not annotated ``dict``: a body of ``[1, 2, 3]`` is valid
        JSON and an invalid request, and claiming here that it is a dictionary
        would move that check somewhere it cannot be made. :func:`run_project`
        is where the shape is decided, and it answers with a 400.
        """
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise RequestError(HTTPStatus.BAD_REQUEST, "malformed Content-Length") from error
        if length <= 0:
            raise RequestError(HTTPStatus.BAD_REQUEST, "empty request body")
        if length > MAX_BODY:
            raise RequestError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"request body of {length} bytes exceeds the limit of {MAX_BODY}",
            )
        raw = self.rfile.read(length)
        self._body_read = True
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RequestError(
                HTTPStatus.BAD_REQUEST, f"body is not valid JSON: {error}"
            ) from error

    def log_message(self, format: str, *args: Any) -> None:
        # One line per request, to stderr, without the default's double
        # timestamp. Quiet enough to leave running in a terminal beside the work.
        sys.stderr.write(f"  {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}\n")

    # -- routes -----------------------------------------------------------

    def do_GET(self) -> None:
        route = self.path.split("?", 1)[0].rstrip("/") or "/"
        try:
            if route == "/api/health":
                # The version is here rather than baked into the page because the
                # page is a file and the engine is what is running. Help > About
                # reads it from this, so it cannot report the version the studio
                # was built against instead of the one answering the request.
                self._send(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "components": len(manifests()),
                        "version": __version__,
                    },
                )
            elif route == "/api/manifests":
                self._send(HTTPStatus.OK, {"manifests": manifests()})
            elif route in ("/", "/index.html"):
                self._studio()
            else:
                raise RequestError(HTTPStatus.NOT_FOUND, f"no route {route!r}")
        except RequestError as error:
            self._fail(error)

    def _stream_run(self, document: dict[str, Any]) -> None:
        """A run reported as it happens: NDJSON, one object per line.

        Chunked rather than one JSON body, because the point is to say something
        before the run is over and a Content-Length cannot be known then. Each
        line is a complete object — ``{"progress": ...}`` any number of times and
        then exactly one ``{"result": ...}`` or ``{"error": ...}`` — so a reader
        that splits on newlines never has to buffer a partial parse.

        The status line goes out **before** the graph is built, which means a run
        that turns out to be unrunnable reports 200 with an ``error`` line rather
        than the 4xx the unstreamed route gives. That is the price of saying
        anything early, and it is why /api/run still exists unchanged: the error
        contract there is worth keeping for anything that is not a browser
        drawing a progress bar.
        """
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def line(obj: dict[str, Any]) -> None:
            body = (json.dumps(obj, allow_nan=False) + "\n").encode("utf-8")
            self.wfile.write(b"%x\r\n" % len(body) + body + b"\r\n")
            self.wfile.flush()

        # A fiber reports after every split step, which on a long span is tens of
        # thousands of times. Sending each one would spend more time writing
        # about the run than running it, and no eye reads faster than this.
        last = 0.0

        def emit(report: Progress) -> None:
            nonlocal last
            now = time.monotonic()
            if now - last < PROGRESS_INTERVAL and report.index < report.total:
                return
            last = now
            line(
                {
                    "progress": {
                        "label": report.label,
                        "index": report.index,
                        "total": report.total,
                        "fraction": report.fraction,
                    }
                }
            )

        try:
            line({"result": run_project(document, progress=emit)})
        except RequestError as error:
            line({"error": error.message, "status": int(error.status)})
        except Exception as error:
            traceback.print_exc()
            line(
                {
                    "error": f"{type(error).__name__}: {error}",
                    "status": int(HTTPStatus.INTERNAL_SERVER_ERROR),
                }
            )
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_POST(self) -> None:
        self._body_read = False
        route = self.path.split("?", 1)[0].rstrip("/")
        try:
            if route == "/api/run":
                self._send(HTTPStatus.OK, run_project(self._body()))
            elif route == "/api/run/stream":
                self._stream_run(self._body())
            elif route == "/api/sweep":
                self._send(HTTPStatus.OK, run_sweep(self._body()))
            elif route == "/api/spectrum":
                self._send(HTTPStatus.OK, run_spectrum(self._body()))
            elif route == "/api/goal-seek":
                self._send(HTTPStatus.OK, run_goal_seek(self._body()))
            elif route == "/api/theory":
                self._send(HTTPStatus.OK, run_theory(self._body()))
            elif route == "/api/export/python":
                self._send(HTTPStatus.OK, export_python(self._body()))
            else:
                raise RequestError(HTTPStatus.NOT_FOUND, f"no route {route!r}")
        except RequestError as error:
            self._fail(error)
        except Exception as error:
            # A component failing in a way nobody anticipated is the server's
            # problem, not the caller's, and the traceback belongs in the
            # server's log rather than in the browser.
            traceback.print_exc()
            self._fail(
                RequestError(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    f"the run failed unexpectedly: {type(error).__name__}: {error}",
                    "The full traceback is in the server's terminal.",
                )
            )

    def _studio(self) -> None:
        if not STUDIO.is_file():
            raise RequestError(
                HTTPStatus.NOT_FOUND,
                "the studio page is not present",
                f"expected it at {STUDIO}, inside the package — an installation "
                "missing it is incomplete. Serving the API alone still works; "
                "point a client at /api/manifests and /api/run.",
            )
        body = STUDIO.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def serve(
    host: str = "127.0.0.1", port: int = 8765, *, ready: Callable[[str], None] | None = None
) -> ThreadingHTTPServer:
    """Start the session server and return it, still running.

    Returns rather than blocks so that a test can start one, call it, and shut
    it down; :func:`main` is what blocks.
    """
    httpd = ThreadingHTTPServer((host, port), StudioHandler)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, name="maiman-session", daemon=True)
    thread.start()
    if ready is not None:
        ready(f"http://{host}:{httpd.server_address[1]}/")
    return httpd


def add_serve_arguments(parser: argparse.ArgumentParser) -> None:
    """Declare the options :func:`serve_from_args` reads.

    Split out because two front doors lead here — ``maiman serve`` and
    ``python -m maiman.server`` — and a flag that exists on one of them and not
    the other is a bug waiting to be reported as a documentation error.
    """
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Interface to bind. Defaults to loopback; read maiman/server.py's "
        "docstring before changing it: /api/run executes the graph it is given.",
    )


def serve_from_args(args: argparse.Namespace) -> int:
    """Start the server on the parsed options and block until interrupted."""
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"  warning: binding {args.host}, not loopback. /api/run executes the graph\n"
            f"  it is given, and nothing here authenticates the caller.",
            file=sys.stderr,
        )

    httpd = serve(args.host, args.port)
    url = f"http://{args.host}:{httpd.server_address[1]}/"
    # Flushed because the desktop shell reads this line from a pipe to learn
    # the port, and a pipe is block-buffered: unflushed, the URL sits in a
    # buffer while the window waits for it.
    print(f"Maiman Studio session server\n  {len(manifests())} components\n  {url}\n", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        httpd.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m maiman.server", description="Run the Maiman Studio session server."
    )
    add_serve_arguments(parser)
    return serve_from_args(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
