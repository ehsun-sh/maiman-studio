"""The ``.maiman`` project file: a graph, saved.

The format is versioned JSON, chosen so a project is readable, diffable, and
usable without this library — a schematic that can only be opened by the program
that wrote it is not a durable record of an experiment.

Three rules shape it:

* **Semantic data and UI data are separate.** Node positions live under ``ui``,
  so a diff shows what changed about the *physics* without a hundred lines of
  moved boxes on top of it.
* **Only explicitly-set parameters are stored.** A file records the choices its
  author made, not the defaults they accepted, which keeps files small and
  diffs legible. The trade-off is real and worth stating: if a model's default
  changes in a later release, a file that never overrode it will simulate
  slightly differently. ``maiman_version`` is recorded so that is diagnosable.
* **Names are looked up, never imported.** See :mod:`maiman.registry`.

Two optional sections carry teaching material and nothing else: ``notes``, the
lesson the studio opens beside the canvas (``{"title", "body"}``, the body
Markdown with TeX between dollar signs), and ``annotations``, the sticky notes,
frames and arrows drawn over the schematic. The engine never reads either, so
a project with them runs exactly as it would without.

A project file is always runnable headless: nothing here requires a GUI, and
the ``ui`` section is optional.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .component import Component
from .context import SimulationContext
from .graph import Graph, GraphError
from .registry import lookup

#: Bumped whenever the on-disk structure changes incompatibly.
SCHEMA_VERSION = 1

_CONTEXT_FIELDS = ("bit_rate", "samples_per_symbol", "sequence_length", "seed", "precision")


class ProjectError(Exception):
    """A project file could not be read."""


def graph_to_dict(
    graph: Graph,
    *,
    ui: dict[str, dict[str, float]] | None = None,
    notes: dict[str, str] | None = None,
    annotations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Serialise a graph to a JSON-compatible dictionary.

    ``notes`` and ``annotations`` are written only when given, so a project
    without teaching material is byte-for-byte what it was before they existed.
    """
    from . import __version__

    positions = ui or {}
    nodes = []
    for component in graph.components:
        node: dict[str, Any] = {
            "id": component.label,
            "type": component.type_name(),
            "params": dict(component._values),
        }
        config = component.structural_config()
        if config:
            node["config"] = config
        if component.label in positions:
            node["ui"] = positions[component.label]
        nodes.append(node)

    edges = [
        {"from": [source.component.label, source.name], "to": [dst_label, dst_port]}
        for (dst_label, dst_port), source in sorted(graph.edges.items())
    ]

    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "maiman_version": __version__,
        "context": {field: getattr(graph.ctx, field) for field in _CONTEXT_FIELDS},
        "nodes": nodes,
        "edges": edges,
    }
    if notes:
        document["notes"] = dict(notes)
    if annotations:
        document["annotations"] = [dict(a) for a in annotations]
    return document


def component_from_dict(node: dict[str, Any]) -> Component:
    """One node of a project -- ``{id, type, config, params}`` -- as the component it names.

    What :func:`graph_from_dict` does for every node, available for one: the
    studio builds a single block this way to plot its spectrum, and doing it
    through the same function is what keeps a retired parameter or a bad value
    treated the same there as in a run.
    """
    for field in ("id", "type"):
        if field not in node:
            raise ProjectError(f"node is missing {field!r}: {node}")
    component_class = lookup(node["type"])
    config = node.get("config", {})
    params = node.get("params", {})
    # Parameters the component has since retired are dropped rather than
    # refused. They were removed because they had stopped affecting the
    # model, so a project carrying one describes the same link either way.
    retired = component_class.retired_parameters
    if retired:
        params = {k: v for k, v in params.items() if k not in retired}
    try:
        return component_class(label=node["id"], **config, **params)
    except (TypeError, ValueError) as exc:
        raise ProjectError(f"cannot build node {node['id']!r}: {exc}") from None


def graph_from_dict(data: dict[str, Any]) -> Graph:
    """Rebuild a graph from a dictionary produced by :func:`graph_to_dict`."""
    version = data.get("schema_version")
    if version is None:
        raise ProjectError("not an maiman project: no schema_version")
    if version != SCHEMA_VERSION:
        raise ProjectError(
            f"project uses schema version {version}, this build reads version {SCHEMA_VERSION}"
        )

    try:
        context = SimulationContext(**data["context"])
    except KeyError as exc:
        raise ProjectError(f"project is missing {exc.args[0]!r}") from None
    except TypeError as exc:
        raise ProjectError(f"invalid context: {exc}") from None

    graph = Graph(context)
    for node in data.get("nodes", []):
        graph.add(component_from_dict(node))

    by_label = {c.label: c for c in graph.components}
    for edge in data.get("edges", []):
        try:
            (src_label, src_port), (dst_label, dst_port) = edge["from"], edge["to"]
        except (KeyError, ValueError) as exc:
            raise ProjectError(f"malformed edge {edge}: {exc}") from None
        for label in (src_label, dst_label):
            if label not in by_label:
                raise ProjectError(f"edge refers to unknown node {label!r}")
        try:
            graph.connect(by_label[src_label][src_port], by_label[dst_label][dst_port])
        except (GraphError, KeyError) as exc:
            raise ProjectError(f"cannot connect {edge}: {exc}") from None

    return graph


def ui_from_dict(data: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Node positions from a project dictionary, if it carries any."""
    return {node["id"]: node["ui"] for node in data.get("nodes", []) if "ui" in node}


def save(
    graph: Graph,
    path: str | Path,
    *,
    ui: dict[str, dict[str, float]] | None = None,
    notes: dict[str, str] | None = None,
    annotations: list[dict[str, Any]] | None = None,
) -> Path:
    """Write ``graph`` to ``path`` as a ``.maiman`` file."""
    destination = Path(path)
    document = graph_to_dict(graph, ui=ui, notes=notes, annotations=annotations)
    destination.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return destination


def load(path: str | Path) -> Graph:
    """Read a ``.maiman`` file back into a runnable graph."""
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProjectError(f"{source} is not valid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise ProjectError(f"{source} does not contain a project object")
    return graph_from_dict(data)


def _identifier(label: str, taken: set[str]) -> str:
    """A Python name for a block label: ``fib``, ``tx_2``, ``n_3db`` for ``3db``."""
    import keyword

    name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in label) or "block"
    if name[0].isdigit():
        name = "n_" + name
    if keyword.iskeyword(name):
        name += "_"
    candidate, suffix = name, 2
    while candidate in taken:
        candidate, suffix = f"{name}_{suffix}", suffix + 1
    taken.add(candidate)
    return candidate


def to_python(document: dict[str, Any]) -> str:
    """The script that builds and runs the link a project document describes.

    Readable rather than clever: one variable per block, named after its label,
    the parameters it was given in the units the project stores them in, one
    ``connect`` per wire with its real port names, a run, and a print of every
    measurement port's numbers. It is the same graph :func:`graph_from_dict`
    would build -- the project is validated by building it first, so a script
    is never written for a document that would not load -- and running it gives
    the same numbers the studio showed, because it is the same engine.

    Only explicitly-set parameters are written, as in the file itself, and
    parameters a component has retired are dropped the way loading drops them.
    """
    from .component import PortType

    graph = graph_from_dict(document)
    by_label = {component.label: component for component in graph.components}

    taken = {"maiman", "SimulationContext", "Graph", "encode", "scalars", "link", "results"}
    imports: dict[tuple[str, str], str] = {}
    names: dict[str, str] = {}
    for component in graph.components:
        cls = type(component)
        key = (cls.__module__, cls.__qualname__)
        if key not in imports:
            alias = cls.__qualname__
            if alias in taken:
                alias = _identifier(
                    f"{cls.__qualname__}_{cls.__module__.rsplit('.', 1)[-1]}", taken
                )
            else:
                taken.add(alias)
            imports[key] = alias
    for component in graph.components:
        names[component.label] = _identifier(component.label, taken)

    title = (
        document.get("notes", {}).get("title") if isinstance(document.get("notes"), dict) else None
    )
    lines = [
        '"""' + (title or "A link exported from Maiman Studio") + ".",
        "",
        "Generated from a .maiman project. Run it with the same version of maiman",
        "and it reproduces the studio's numbers: it is the same graph on the same engine.",
        '"""',
        "",
        "from maiman import Graph, SimulationContext",
        "from maiman.encoding import encode, scalars",
    ]
    by_module: dict[str, list[str]] = {}
    for (module, qualname), alias in sorted(imports.items()):
        by_module.setdefault(module, []).append(
            qualname if alias == qualname else f"{qualname} as {alias}"
        )
    for module, members in sorted(by_module.items()):
        lines.append(f"from {module} import {', '.join(sorted(members))}")

    context = {field: getattr(graph.ctx, field) for field in _CONTEXT_FIELDS}
    lines += ["", "link = Graph(SimulationContext("]
    lines += [f"    {field}={value!r}," for field, value in context.items()]
    lines += ["))", ""]

    for node in document.get("nodes", []):
        component = by_label[node["id"]]
        cls = type(component)
        retired = cls.retired_parameters
        arguments = [f"label={component.label!r}"]
        arguments += [f"{k}={v!r}" for k, v in node.get("config", {}).items()]
        arguments += [
            f"{k}={v!r}"
            for k, v in node.get("params", {}).items()
            if not retired or k not in retired
        ]
        call = f"{names[component.label]} = link.add({imports[(cls.__module__, cls.__qualname__)]}("
        single = call + ", ".join(arguments) + "))"
        if len(single) <= 96:
            lines.append(single)
        else:
            lines.append(call)
            lines += [f"    {argument}," for argument in arguments]
            lines.append("))")

    lines.append("")
    # In the document's order, which is the order its author drew them in.
    for edge in document.get("edges", []):
        (src_label, src_port), (dst_label, dst_port) = edge["from"], edge["to"]
        lines.append(
            f"link.connect({names[src_label]}[{src_port!r}], {names[dst_label]}[{dst_port!r}])"
        )

    lines += ["", "results = link.run()", ""]
    for component in graph.components:
        for port, kind in component.outputs.items():
            if kind is PortType.METRIC:
                lines.append(
                    f"print({component.label + '.' + port!r}, "
                    f"scalars(encode(results.port({names[component.label]}, {port!r}))))"
                )
    return "\n".join(lines) + "\n"
