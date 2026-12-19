"""The studio page, where it makes claims the engine has to back.

The page is a single file with its data baked in, which is what lets it be
opened from a checkout with nothing running. The cost of that is a copy, and a
copy can go stale — twice in one afternoon it did: once carrying a palette two
components short, once missing the project document entirely. Nothing noticed
either time, because nothing was looking.

These are the things that must stay true of it, checked from the file rather
than from a browser: what it draws is a real graph, that graph runs, and every
block on it has somewhere to be drawn.
"""

from __future__ import annotations

import base64
import bisect
import itertools
import json
import math
import re
import threading
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

from maiman import manifests, registered_names
from maiman.server import run_project

ROOT = Path(__file__).resolve().parent.parent
STUDIO = ROOT / "src" / "maiman" / "studio" / "index.html"
EXPORT = ROOT / "examples" / "python" / "ui_data.json"
PROJECTS = ROOT / "examples" / "maiman"
DATA_TAG = '<script id="maiman-data" type="application/json">'


def embedded() -> Any:
    """The JSON the page carries, parsed the way the page parses it."""
    text = STUDIO.read_text(encoding="utf-8")
    start = text.index(DATA_TAG) + len(DATA_TAG)
    end = text.index("</script>", start)
    return json.loads(text[start:end])


def test_the_page_carries_the_current_export() -> None:
    """The baked-in copy and the file it was baked from must agree.

    They are the same bytes on purpose: `examples/python/export_ui_data.py` writes the
    JSON and it is spliced in verbatim, so any difference means the splice was
    not done after the export was regenerated.
    """
    assert embedded() == json.loads(EXPORT.read_text(encoding="utf-8")), (
        "the studio page carries a stale copy of examples/python/ui_data.json. "
        "Re-run the export and splice the result back into the page."
    )


def test_the_palette_is_the_whole_library() -> None:
    """It is generated from the registry, so it cannot quietly lose a component."""
    assert set(embedded()["manifests"]) == set(registered_names())


def test_the_baked_manifests_are_the_live_ones() -> None:
    """Every parameter of every component, not just the list of components.

    The palette test above compares *names*, and the export test compares the
    page against the file it was spliced from — so a parameter added to a
    component after the last export slips past both: the file and the page agree
    with each other and neither agrees with the library. Adding ``rin`` to the
    laser did exactly that, and the whole suite stayed green.

    This closes it against the registry itself, which is the only copy that
    cannot be stale.
    """
    assert embedded()["manifests"] == manifests(), (
        "the baked manifests no longer match the library — a parameter was added "
        "or changed since the last export. Re-run examples/python/export_ui_data.py and "
        "splice the result back into the page."
    )


def js_table(name: str, pattern: str) -> set[str]:
    """The strings in one of the page's small lookup tables."""
    text = STUDIO.read_text(encoding="utf-8")
    start = text.index(f"const {name} = ")
    end = text.index("];" if "[" in text[start : start + 40] else "};", start)
    return set(re.findall(pattern, text[start:end]))


def test_every_category_has_a_place_in_the_palette_and_a_colour() -> None:
    """A category the page has never heard of does not error — it misfiles itself.

    ``indexOf`` returns -1 for an unknown category, which sorts it above every
    known one, and the colour lookup returns undefined and falls back to the
    binary swatch. So a new family of components appears at the top of the
    palette in the wrong colour and nothing says why. It did, the first time a
    photonic block was registered.
    """
    categories = {manifest["category"] for manifest in embedded()["manifests"].values()}
    ordered = js_table("CATEGORY_ORDER", r'"([^"]+)"')
    coloured = js_table("CATEGORY_PORT", r'"([^"]+)":')

    assert categories <= ordered, f"no position in the palette: {sorted(categories - ordered)}"
    assert categories <= coloured, f"no swatch colour: {sorted(categories - coloured)}"


def test_the_schematic_on_the_canvas_is_a_graph_that_runs() -> None:
    """The strongest claim the page makes, and the cheapest one to break.

    The canvas draws `DATA.project` and Run posts it back unchanged. So if this
    document does not run, the page shows a link that cannot exist — which is
    the one thing PRODUCT.md says must never happen.
    """
    payload = run_project(embedded()["project"])
    assert payload["results"], "the schematic produced no results at all"


def test_the_numbers_printed_beside_the_plots_come_from_that_graph() -> None:
    """The dock's reference figures must be this graph's, not an older one's.

    The page shows EVM, SNR and BER before anything has been run, from the
    bundled reference. Running the bundled project has to reproduce them, or
    the page is quoting a number no graph on screen produces.
    """
    data = embedded()
    results = run_project(data["project"])["results"]
    measured = results["vsa"]["out"]
    stated = data["measurement"]

    assert measured["evm"] == pytest.approx(stated["evm"], rel=1e-9, abs=0.0)
    assert measured["snr_db"] == pytest.approx(stated["snr_db"], rel=1e-9, abs=0.0)
    assert measured["symbols_evaluated"] == stated["symbols"]
    # One analyser reports both now; it used to take the error count from a
    # second one downstream of the differential decoder.
    assert results["vsa"]["out"]["symbol_errors"] == stated["symbol_errors"]


def layout_ids() -> set[str]:
    """Block ids the page has a position for, read out of its LAYOUT table."""
    text = STUDIO.read_text(encoding="utf-8")
    start = text.index("const LAYOUT = {")
    end = text.index("};", start)
    return set(re.findall(r"(\w+):\s*\{\s*x:", text[start:end]))


def test_every_block_in_the_project_has_somewhere_to_be_drawn() -> None:
    """A block with no entry falls back to the top-left corner, silently.

    Layout is the one thing the page still owns — the engine has no opinion
    about where a block sits — so it is also the one thing that can fall out of
    step with the project without anything else noticing.
    """
    project_ids = {node["id"] for node in embedded()["project"]["nodes"]}
    assert layout_ids() == project_ids, (
        f"positions without a block: {sorted(layout_ids() - project_ids)}; "
        f"blocks with no position: {sorted(project_ids - layout_ids())}"
    )


def test_the_page_still_works_without_a_server() -> None:
    """Opened from disk it must fall back, not fail.

    The README tells people they can open the file directly, so the reference
    data has to be sufficient on its own: everything the page draws before a run
    comes from the embedded payload, and the API is only consulted when the page
    was served over http.
    """
    data = embedded()
    for key in ("manifests", "project", "constellation", "eye", "sensitivity", "measurement"):
        assert key in data, f"the page cannot render offline without {key!r}"

    text = STUDIO.read_text(encoding="utf-8")
    assert 'location.protocol === "http:"' in text, (
        "the page must decide whether it has a server from the protocol it was "
        "loaded over, not assume one"
    )


def test_the_canvas_marks_up_what_can_be_edited() -> None:
    """The editor hangs one handler on the SVG and reads the target's markup.

    That is what lets it keep working across the redraw that every edit causes —
    per-element listeners would have to be rebuilt each time. It also means a
    redraw that stops emitting these attributes breaks dragging, wiring and
    selection *silently*: nothing errors, the canvas simply stops responding.
    """
    text = STUDIO.read_text(encoding="utf-8")
    # Both halves of each pair: what the canvas writes, and what the handler
    # reads. Checking only that an attribute appears somewhere is satisfied by
    # any one of its uses, which is no guard at all — dropping it from just the
    # inputs would leave every "data-dir" in the file and break every drop.
    for emitted, read in (
        ('"data-dir": "in"', 'dataset.dir === "in"'),
        ('"data-dir": "out"', 'dataset.dir === "out"'),
        # Tied to the block group specifically. The same literal also appears on
        # every port, so a bare presence check passes while dragging a block by
        # its body is broken — which is exactly what happened when this was
        # written loosely.
        ('role: "button", "data-node": n.id', "[data-node]"),
        ('"data-port": name', "[data-port]"),
        ('"data-edge": index', "[data-edge]"),
    ):
        assert emitted in text, f"the canvas no longer emits {emitted}"
        assert read in text, f"nothing reads {read} any more"


def test_an_input_can_only_have_one_source() -> None:
    """The rule the editor enforces while wiring, pinned against the engine.

    The editor refuses a second wire into an input and says which port already
    has a source. It is not inventing that rule — the engine holds it too, and
    raises. What the editor adds is the timing: the same refusal arrives while
    the wire is being dragged rather than when Run is pressed, which is the
    difference between a rule you can feel and one you discover.
    """
    from maiman import Graph, GraphError, SimulationContext
    from maiman.components import CWLaser, Fiber

    ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=4, sequence_length=16, seed=1)
    graph = Graph(ctx)
    first = graph.add(CWLaser(label="a"))
    second = graph.add(CWLaser(label="b"))
    fiber = graph.add(Fiber(label="span"))
    graph.connect(first, fiber["in"])
    with pytest.raises(GraphError, match="exactly one connection"):
        graph.connect(second, fiber["in"])
    assert len(graph.edges) == 1


def test_the_sweep_form_offers_the_axis_the_server_expects() -> None:
    """The form's fields and the endpoint's request must be the same shape.

    The page builds ``{"node", "parameter", "values"}`` and the server reads
    exactly those three. They are in different languages in different files, so
    nothing but a test connects them, and a rename on either side would be
    answered as a 400 that looks like the user's fault.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "axis: { node, parameter, values }" in text
    for field in ("sw-node", "sw-param", "sw-from", "sw-to", "sw-steps", "sw-runs", "sw-run"):
        assert f'id="{field}"' in text, f"the sweep form lost {field}"


def test_a_saved_project_is_one_the_engine_can_open() -> None:
    """What Save writes has to be what load() reads — it is one format, not two.

    The page adds ``ui`` positions to each node, which is what the format
    provides for and what ``ui_from_dict`` reads back. This checks the engine
    accepts a document shaped that way rather than merely tolerating it.
    """
    from maiman.project import graph_to_dict, ui_from_dict

    positions = {"tx": {"x": 10.0, "y": 20.0}, "span": {"x": 30.0, "y": 40.0}}
    saved = graph_to_dict(_simple_graph(), ui=positions)
    assert ui_from_dict(saved) == positions
    payload = run_project(saved)
    assert payload["ui"] == positions
    assert payload["results"]


def _simple_graph():  # type: ignore[no-untyped-def]
    from maiman import Graph, SimulationContext
    from maiman.components import CWLaser, Fiber, PowerMeter

    ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=4, sequence_length=32, seed=3)
    graph = Graph(ctx)
    laser = graph.add(CWLaser(power=5.0, label="tx"))
    fiber = graph.add(Fiber(length=100.0, attenuation=0.25, label="span"))
    meter = graph.add(PowerMeter(label="pm"))
    graph.connect(laser, fiber["in"])
    graph.connect(fiber, meter["in"])
    return graph


def test_opening_a_project_does_not_reach_the_server() -> None:
    """A file is chosen in the operating system's picker and read locally.

    A server that opened or wrote a path it was handed would be a different and
    much worse program. Nothing in the page posts a project to be read, and
    there is no route that would accept one — both halves are pinned here,
    because either alone would leave the other free to drift.
    """
    from maiman import server

    text = STUDIO.read_text(encoding="utf-8")
    assert 'type="file"' in text, "opening must go through the file picker"
    assert "readAsText" in text, "the file is read in the browser"

    source = Path(server.__file__).read_text(encoding="utf-8")
    for route in ("/api/open", "/api/load", "/api/save"):
        assert f'route == "{route}"' not in source, f"the server should have no {route} route"


def test_hidden_actually_hides() -> None:
    """The page must declare it, because the browser's own rule is not enough.

    A browser hides ``[hidden]`` through its user-agent stylesheet, and *any*
    author declaration of ``display`` beats that entire sheet regardless of
    specificity. So one rule like ``.menu-pop { display: flex }`` un-hides
    every element of that class that carries the attribute — silently, with
    ``element.hidden`` still reading true.

    That is exactly what happened to the File menu: the logic was right, every
    test that asked the DOM said hidden, and the menu sat open on screen. It
    shipped in the README screenshot that way. A test that reads the flag
    cannot see it; this one checks that the page declares the rule that makes
    the flag mean something.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "[hidden] { display: none !important; }" in text, (
        "the page needs a global [hidden] rule that outranks its own display "
        "declarations, or any hidden element with a display rule stays visible"
    )


def test_the_format_is_edited_link_wide() -> None:
    """Bits per symbol is a property of the signal, not of a block.

    Three blocks in the shipped graph each carry it — the mapper, the reference
    mapper, and the generator whose only use for it is knowing how many bits to
    emit — and no unequal setting of them runs. The page edits them together;
    this pins the engine behaviour that makes that the only sensible choice.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert 'LINK_WIDE = new Set(["bits_per_symbol"])' in text

    carriers = {
        name
        for name, manifest in __import__("maiman").manifests().items()
        if "bits_per_symbol" in manifest["parameters"]
    }
    assert carriers == {"FECEncoder", "PRBSGenerator", "QAMMapper", "SoftFECEncoder"}, (
        f"a new component carries bits_per_symbol: {sorted(carriers)}. The editor "
        "spreads the value to every block that has it, so this is a note that the "
        "set grew, not necessarily a fault."
    )

    document_ = embedded()["project"]
    for node in document_["nodes"]:
        if node["type"] in carriers:
            node["params"]["bits_per_symbol"] = 2.0
    assert run_project(document_)["results"], "a link-wide format change must run"


def test_the_constellation_in_the_dock_is_produced_by_a_block_on_the_canvas() -> None:
    """What the interface draws must be something the schematic contains."""
    project = embedded()["project"]
    assert "ConstellationDiagram" in {node["type"] for node in project["nodes"]}
    results = run_project(project)["results"]
    kinds = {value["kind"] for ports in results.values() for value in ports.values()}
    assert "constellation" in kinds


def test_the_coherent_link_has_no_eye_and_does_not_pretend_to() -> None:
    """A coherent receiver has no eye, so the shipped graph has no Eye Diagram.

    The rails only mean something relative to a recovered carrier phase, and the
    constellation arrives rotated by whatever two free-running lasers happen to
    differ by — measured at 35 to 45 degrees, and drifting. Folding either rail
    gives a smear. An EyeDiagram wired there would draw one, and it would be
    meaningless, which is worse than an empty panel.
    """
    project = embedded()["project"]
    assert "EyeDiagram" not in {node["type"] for node in project["nodes"]}

    text = STUDIO.read_text(encoding="utf-8")
    assert 'const canProduce = PROJECT.nodes.some((n) => n.type === "EyeDiagram");' in text, (
        "the eye pane must show the reference only while the graph on canvas could produce one"
    )


def test_the_dock_draws_the_run_s_plots_and_not_the_bundled_ones() -> None:
    """Both halves: the page takes a plot off the run, and the plot reads it.

    Same shape of guard as the canvas markup. A run's results reaching
    ``SESSION.plots`` and the drawing code reading them are in different parts
    of one file, and severing either leaves the dock showing the reference run
    for ever, silently, under a badge that says live. That is what the eye did
    before there was a block behind it.
    """
    text = STUDIO.read_text(encoding="utf-8")
    # Every analyser of a kind is kept, not the first one found: a graph with
    # three spectrum analysers has three things to say, and which one used to
    # win depended on the order the engine returned its results in.
    for kind in ("constellation", "eye", "spectrum"):
        stored = f'SESSION.plots.{kind} = tracesOfKind("{kind}")'
        assert stored in text, f"a run's plots no longer reach: {stored}"
    assert "function visibleTraces(kind) {" in text, "nothing draws from them"
    assert 'visibleTraces("eye")' in text and 'visibleTraces("constellation")' in text

    # And the pane says so rather than drawing the reference, when a run
    # produced no plot of that kind at all.
    assert "No eye in this run" in text


def eye_openness(counts: list[list[int]]) -> float:
    """Fraction of the histogram's central column that no trace crosses.

    What "is the eye open" means, measured without assuming how many levels the
    format has. A first attempt split the samples into equal groups by value and
    compared their spreads; it scored a *noiseless* four-level signal worse than
    a noisy one, and everything it had measured was thrown away.
    """
    column = [row[len(row) // 2] for row in counts]
    return sum(1 for value in column if value == 0) / len(column)


def test_the_shipped_eye_is_an_open_one() -> None:
    """The panel exists to show what an eye looks like, so it must show one.

    Around 83 per cent of the central column crossed by nothing. The coherent
    rails that used to feed this panel scored 24 per cent, which is what a
    closed eye looks like.
    """
    assert eye_openness(embedded()["eye"]["counts"]) > 0.7


def test_the_shipped_eye_comes_from_the_project_beside_it() -> None:
    """And that project opens, runs, and produces exactly that eye.

    The reference is no longer the graph on the canvas — it cannot be, since
    that link has no eye — so it ships with the project it did come from, which
    anyone can open from the Examples menu and take further.
    """
    project = json.loads((PROJECTS / "ook_eye.maiman").read_text(encoding="utf-8"))
    assert "EyeDiagram" in {node["type"] for node in project["nodes"]}
    assert all("ui" in node for node in project["nodes"]), "it should open laid out"

    results = run_project(project)["results"]
    live = next(v for ports in results.values() for v in ports.values() if v["kind"] == "eye")
    assert live["counts"] == embedded()["eye"]["counts"]
    assert eye_openness(live["counts"]) > 0.7


def test_a_two_point_alphabet_passes_through_the_differential_decoder() -> None:
    """BPSK has no quadrants, so there is nothing to undo, so it is the identity.

    Not the block declining to work: QAMMapper refuses to differentially encode
    BPSK at all, so nothing was encoded, and undoing nothing is a pass-through.
    A link built for a higher format keeps running when someone drops it to
    BPSK to see what happens.
    """
    import numpy as np

    from maiman import SimulationContext
    from maiman.components import DifferentialDecoder
    from maiman.modulation import qam_constellation
    from maiman.signals import SymbolSignal

    ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=4, sequence_length=8, seed=1)
    points = qam_constellation(1)
    symbols = points[np.array([0, 1, 1, 0, 1, 0, 0, 1])]
    signal = SymbolSignal(symbols=symbols, symbol_rate=10e9, constellation=points)

    out = DifferentialDecoder(label="dec").run(ctx, {"in": signal})["out"]
    assert np.array_equal(np.asarray(out.symbols), symbols)
    assert np.array_equal(np.asarray(out.constellation), points)


def test_the_dock_reads_the_analyser_that_is_measuring_the_signal() -> None:
    """A link may hold two constellation analysers and they are not alike.

    One on the recovered symbols measures modulation quality. One after a
    *decision* device sees points sitting exactly on the constellation and
    reports an EVM of zero however bad the link is. Taking whichever came first
    put that zero in the dock under a badge reading live.

    The shipped link no longer has two — resolving the quadrant with pilots
    decides nothing, so one analyser reports both numbers — but the page's
    defence still matters, because nothing stops a user wiring an analyser after
    a :class:`DifferentialDecoder` on a canvas of their own. So the page
    behaviour is asserted directly, and the zero-EVM case is built here rather
    than borrowed from the shipped graph.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert 'allOfKind("constellation_measurement")' in text
    assert "m.evm > best.evm" in text, "the dock must pick the analyser with a real EVM"

    results = run_project(embedded()["project"])["results"]
    evms = [
        value["evm"]
        for ports in results.values()
        for value in ports.values()
        if value["kind"] == "constellation_measurement"
    ]
    assert len(evms) == 1, f"the shipped link should have one analyser now, got {len(evms)}"
    assert evms[0] > 1e-6, "and it should be measuring the signal, not decisions"


def test_the_dock_is_cleared_before_a_run_writes_to_it() -> None:
    """A field the new run says nothing about must not keep the last one's answer.

    Opening a direct-detection link over a coherent one left EVM, SNR and BER
    reading the coherent link's values, and the error count reading
    "undefined / undefined" — that one at least was visible.
    """
    text = STUDIO.read_text(encoding="utf-8")
    clear = text.split("function clearReadouts()", 1)[1].split(chr(10) + "  }", 1)[0]
    assert 'for (const id of ["c-fmt", "c-rate", "c-rx"' in clear
    assert "renderMetricStrip(metricStrip(null))" in clear, "the strip keeps the last run's numbers"
    # And the headings are the measurement's own, so a Q never sits under "SNR".
    strip = text.split("function metricStrip(", 1)[1].split(chr(10) + "  }", 1)[0]
    assert 'add("Q", ' in strip and 'add("SNR", ' in strip


def test_the_page_only_reads_dispersion_fields_the_engine_sends() -> None:
    """Every ``value.x`` in the compensator's log line has to be a key of the encoding.

    The compensator learned to search for its own value, which added three fields
    to what it reports and a branch in the page that reads two of them. A field
    renamed on one side of that and not the other prints "undefined" in a log
    whose whole claim is that every line is a fact from the response — and it
    would print it only on runs with the search switched on, which is exactly the
    run nobody re-tests by hand.
    """
    from maiman.components.dsp import DispersionDiagnostics
    from maiman.encoding import encode

    text = STUDIO.read_text(encoding="utf-8")
    start = text.index('case "dispersion":')
    # To the next case at the same indentation, whichever that turns out to be.
    # An earlier version ended the slice at `case "opaque"` because that was the
    # one which happened to follow; four cases were later inserted between them
    # and the slice swallowed all four.
    end = re.search('\n      case "', text[start + 1 :])
    assert end, "the dispersion case is the last one; the slice has nothing to stop at"
    body = text[start : start + 1 + end.start()]
    read = set(re.findall(r"value\.([A-Za-z_][A-Za-z0-9_]*)", body))

    sent = set(
        encode(
            DispersionDiagnostics(
                accumulated_dispersion=1.36,
                removed_symbols=13.4,
                estimated=True,
                declared=1.30,
                contrast=31.8,
            )
        )
    )
    assert read, "the dispersion branch reads nothing; the parse is wrong, not the page"
    assert read <= sent, f"the page reads {sorted(read - sent)}, which the engine never sends"
    # And the branch that only runs with the search on is present at all.
    assert "estimated" in read


def test_the_coherent_link_has_no_spectrum_and_does_not_pretend_to() -> None:
    """One channel and nothing to look at it with, so the pane says so.

    Same guard as the eye, for a plainer reason: the shipped graph has no
    Optical Spectrum Analyzer on it, so there is nothing for the pane to draw
    and the bundled trace belongs to a different link. Drawing it anyway under
    a badge reading live is the mistake the dock already made once.
    """
    project = embedded()["project"]
    assert "OpticalSpectrumAnalyzer" not in {node["type"] for node in project["nodes"]}

    text = STUDIO.read_text(encoding="utf-8")
    assert (
        '(n) => n.type === "OpticalSpectrumAnalyzer" || n.type === "ElectricalSpectrumAnalyzer");'
        in text
    ), "the spectrum pane must show the reference only while the graph could produce one"
    assert 'visibleTraces("spectrum")' in text
    assert "No spectrum in this run" in text


def test_the_dock_draws_the_run_s_spectrum_and_not_the_bundled_one() -> None:
    """The run's trace has to reach the pane, and the pane has to read it."""
    text = STUDIO.read_text(encoding="utf-8")
    assert 'SESSION.plots.spectrum = tracesOfKind("spectrum")' in text, (
        "a run's spectrum no longer reaches the dock"
    )
    assert 'visibleTraces("spectrum")' in text, "nothing draws from it"


def test_the_readings_are_cleared_with_the_trace_they_describe() -> None:
    """A pane that has just said there is no spectrum must not list one's numbers.

    The plot and the panel beside it are written by different code, and leaving
    the bundled readings up next to an empty plot tells exactly the lie the
    empty plot was careful not to.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert text.count("clearSpectrumPanel(); drawNoSpectrum(ctx, w, h); return;") == 2, (
        "both refusals must clear the readings before drawing the empty state"
    )


def test_the_shipped_spectrum_comes_from_the_project_beside_it() -> None:
    """And that project opens, runs, and produces exactly that trace.

    Bundled reduced — wavelength and displayed level — because those are the two
    arrays the plot reads. A live run sends four, so the reduction is redone here
    from the run's own numbers and has to land on the shipped ones.
    """
    project = json.loads((PROJECTS / "wdm_osa.maiman").read_text(encoding="utf-8"))
    assert "OpticalSpectrumAnalyzer" in {node["type"] for node in project["nodes"]}
    assert all("ui" in node for node in project["nodes"]), "it should open laid out"

    results = run_project(project)["results"]
    live = next(v for ports in results.values() for v in ports.values() if v["kind"] == "spectrum")
    shipped = embedded()["spectrum"]

    assert live["wavelengths_nm"] == pytest.approx(shipped["wavelengths_nm"], abs=1e-4)
    assert live["resolution_bandwidth"] / 1e9 == pytest.approx(shipped["resolution_bandwidth_ghz"])
    displayed = [
        max(10.0 * math.log10(max(w, 1e-18) * 1e3), -90.0) for w in live["power_per_resolution_w"]
    ]
    assert displayed == pytest.approx(shipped["dbm"], abs=1e-3)


def test_the_shipped_spectrum_shows_a_comb_standing_over_a_floor() -> None:
    """The pane exists to show what a spectrum looks like, so it must show one.

    Four channels on the 100 GHz grid and an ASE floor beneath them, which is
    the whole reason the reference link is amplified. A trace with no floor
    teaches nothing about resolution bandwidth, and one with no channels is not
    a spectrum anybody would recognise.
    """
    shipped = embedded()["spectrum"]
    dbm = shipped["dbm"]
    peak = max(dbm)
    floor = sorted(dbm)[len(dbm) // 2]
    assert peak - floor > 15.0, "the comb has to stand clear of the noise it sits on"

    # Four channels, counted as maxima within 3 dB of the peak rather than
    # assumed from the project: if the grid or the span changes, this changes
    # with it instead of going quietly wrong.
    tops = [
        i
        for i in range(1, len(dbm) - 1)
        if dbm[i] >= dbm[i - 1] and dbm[i] > dbm[i + 1] and dbm[i] > peak - 3.0
    ]
    assert len(tops) == 4, f"expected four channels, found {len(tops)}"


def test_the_spectrum_is_read_in_the_bandwidth_it_was_measured_in() -> None:
    """The axis is labelled per resolution bandwidth, because the trace is.

    An OSA reports power within its own resolution, which is why a carrier and a
    noise floor answer the setting differently. A trace labelled in bare dBm
    would be a number nobody could act on.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert said("dBm / {rbw} GHz") in text
    assert "power_per_resolution_w" in text, "the plot must draw what an instrument displays"


def test_the_page_carries_the_current_mark() -> None:
    """The tab icon is the artwork in assets/, byte for byte.

    Inlined because the page has to open straight off disk with nothing running
    — the server hands out `/` and nothing else — and the cost of that is the
    same copy the bundled JSON already pays for. Re-export the mark and the page
    keeps the old one, silently, which is exactly how the palette in this file
    once went two components short.
    """
    text = STUDIO.read_text(encoding="utf-8")
    for name, size in (("icon-32.png", "32x32"), ("icon-192.png", "192x192")):
        expected = base64.b64encode((ROOT / "assets" / name).read_bytes()).decode("ascii")
        link = (
            f'<link rel="icon" type="image/png" sizes="{size}" '
            f'href="data:image/png;base64,{expected}">'
        )
        assert link in text, (
            f"the studio page carries a stale copy of assets/{name}. "
            f'Re-inline it as a data URI on the <link rel="icon"> for {size}.'
        )


def test_the_menubar_wears_the_mark() -> None:
    """And it is the tight crop, not the padded app icon.

    Two different pieces of artwork for two different jobs. The icon is squared
    and padded because an operating system draws it in a tile of its own; the
    menubar sets it beside type, where that padding reads as the mark having
    drifted away from the words. Picking either one for both is the mistake this
    guards.
    """
    text = STUDIO.read_text(encoding="utf-8")
    expected = base64.b64encode((ROOT / "assets" / "logo-mark-tight.png").read_bytes()).decode(
        "ascii"
    )
    assert (
        f'class="brand-mark" alt="" aria-hidden="true" src="data:image/png;base64,{expected}"'
        in text
    ), (
        "the menubar carries a stale copy of assets/logo-mark-tight.png. "
        "Re-inline it as the .brand-mark data URI."
    )
    # Decorative: the name is right beside it in text, so announcing the mark
    # too would have a screen reader say the product twice.
    assert 'class="brand-mark" alt="" aria-hidden="true"' in text


def test_every_kind_the_engine_can_send_has_a_line_to_print() -> None:
    """No encoded result may reach the log as the bare word for its own type.

    ``describe()`` ends in a ``default`` that returns ``value.kind``, so a kind
    with no case of its own logs as "electrical" or "optical" — true, useless,
    and silent about it. Four did: the raw signals, whose payloads carried rms,
    sample rate, band powers and noise bins the whole time.

    Enumerated from the encoder rather than listed here, so adding a kind to
    ``encoding.py`` and forgetting the page fails on the next run instead of
    shipping a log line nobody can act on.
    """
    encoder = (ROOT / "src" / "maiman" / "encoding.py").read_text(encoding="utf-8")
    kinds = set(re.findall(r'"kind": "([a-z_]+)"', encoder))
    assert kinds, "no kinds found — has the encoder's shape changed?"

    text = STUDIO.read_text(encoding="utf-8")
    handled = set(re.findall(r'case "([a-z_]+)":', text))
    missing = sorted(kinds - handled)
    assert not missing, (
        f"the log has no case for {missing}, so each falls through to `default` "
        f"and prints its own kind back. Give it the fact the payload carries."
    )


def test_the_dock_shows_a_run_it_cannot_see_the_end_of() -> None:
    """The bar is drawn from the engine's fraction, never from a timer.

    A bar that fills on a clock is a lie with a progress indicator's authority:
    it says 90 % at a moment nothing knows anything about, and it has to be
    walked back or left stuck. What makes this one honest is that every width it
    takes is a fraction the engine has already reported.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "/api/run/stream" in text, "the page no longer asks for progress"
    assert "function showProgress" in text
    assert "report.fraction" in text, "the bar must be drawn from the engine's own fraction"
    # And it can still run against a server that has no such route.
    assert "streamError.status !== 404" in text, "no fallback to the unstreamed route"


def test_stop_stops_something() -> None:
    """The button was enabled for the whole of every run and wired to nothing.

    Which is the same class of claim as a plot drawn from the wrong run: the
    interface offering an action it does not perform. It now aborts the
    response, and the log says exactly that much — the engine is left to finish,
    because block-mode execution has no safe place to stop halfway.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert 'stopBtn.addEventListener("click"' in text, "Stop is still wired to nothing"
    assert "RUN.controller.abort()" in text
    assert 'error.name === "AbortError"' in text, "an abort would be reported as a failure"


def test_every_menu_row_runs_something() -> None:
    """The rule this menubar broke for four of its five labels.

    Edit, Simulate, View and Help were bare buttons with no menu behind them —
    a control the interface could not back, which is the one thing
    ``PRODUCT.md`` says a polished result must never be. They have menus now, and
    this is what stops the next row from being added without one.

    Matching is on the id: every ``role="menuitem"`` in the page must be named by
    an ``onMenu(...)`` call, which is the single place a row is wired. A row that
    is bound some other way still fails here, and should — one way to wire a menu
    row is the point.
    """
    text = STUDIO.read_text(encoding="utf-8")
    rows = set(re.findall(r'role="menuitem" id="([a-z0-9-]+)"', text))
    assert len(rows) >= 20, f"only {len(rows)} menu rows found; has the markup changed shape?"

    wired = set(re.findall(r'onMenu\(\s*[`"\']([a-z0-9${}+-]+)', text))
    # Rows wired in a loop are named by template: onMenu(`view-pane-${key}`).
    # A template's literal prefix covers every row starting with it, which is
    # general rather than a list of whichever loops happen to exist today.
    prefixes = {name.split("$", 1)[0] for name in wired if "$" in name}
    wired = {name for name in wired if "$" not in name}
    for row in rows:
        if any(prefix and row.startswith(prefix) for prefix in prefixes):
            wired.add(row)

    unbacked = sorted(rows - wired)
    assert not unbacked, (
        f"these menu rows are drawn but nothing runs them: {unbacked}. "
        f"Wire them with onMenu(), or take them out of the menu."
    )


def test_the_shortcut_panel_is_the_table_the_page_obeys() -> None:
    """One list, so the keys a user reads are the keys that work.

    A hand-written shortcut panel is a second copy of the key bindings, and a
    second copy is a copy that goes stale — usually in the direction of promising
    a shortcut that was renamed. ``showShortcuts`` renders ``SHORTCUTS`` and the
    keydown handler dispatches from it, so there is nowhere for the two to
    disagree.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "const SHORTCUTS = [" in text
    assert "for (const [, , binding] of SHORTCUTS)" in text, (
        "the keydown handler no longer dispatches from SHORTCUTS; the printed "
        "panel and the working keys can now drift"
    )
    assert "SHORTCUTS.map(" in text, "Help no longer prints the table the handler uses"


def test_the_menubar_reports_the_engine_version_rather_than_its_own() -> None:
    """About must name the engine that answered, not the page's own build.

    They are the same in a release and differ the moment somebody runs a checkout
    of the studio against an installed engine — which is exactly when being told
    would matter. The page reads it from ``/api/health``; this pins that the
    endpoint still sends it.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "SESSION.engineVersion = health.version" in text

    results = run_project(embedded()["project"])
    assert results is not None

    from maiman import __version__
    from maiman.server import serve

    httpd = serve("127.0.0.1", 0)
    try:
        import json
        import urllib.request

        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health") as response:
            health = json.load(response)
    finally:
        httpd.shutdown()

    assert health["version"] == __version__


def test_no_pane_shows_the_bundled_reference_after_a_run() -> None:
    """The bug a user hit: run a link with a laser on it, get a 16-QAM cloud.

    Two panes fell back to the reference data baked into the page whenever the
    run produced nothing for them. Before any run that is correct and the dock
    badge labels it; *after* one it is a result claimed for a link that did not
    produce it, which reads exactly like the previous project's numbers left on
    screen. The eye already refused; the constellation and the sensitivity plot
    did not.
    """
    text = STUDIO.read_text(encoding="utf-8")
    for guard in (
        "if (!shown.length && SESSION.hasRun) { drawNoEye(ctx, w, h); return; }",
        "if (!shown.length && SESSION.hasRun) {" + chr(10) + "      clearSpectrumPanel();",
        "if ((SESSION.hasRun || !SESSION.reference) && !SWEEP.points) {",
    ):
        assert guard in text, f"a pane lost its post-run guard: {guard}"
    # The constellation's is the one that was missing and caused the bug.
    assert "if (!SESSION.hasRun && !shown.length) {" in text
    assert "No constellation in this run" in text

    assert "function drawNothing(" in text, "the shared empty state is gone"
    # And New repaints, because clearing the data a canvas reads does not clear
    # the canvas.
    new_project = text.split("function newProject()", 1)[1].split("\n  }", 1)[0]
    assert "redrawActivePlot()" in new_project, "New leaves the old plots painted"


def test_opening_or_starting_a_project_leaves_no_instrument_reading() -> None:
    """Load a project after a run and the spectrum pane showed a trace anyway.

    Opening a project set ``hasRun`` back to false, and before any run every
    pane falls back to the reference baked into the page, which is a trace of
    the demo link, not of the project now open. Load and New now end the
    reference, empty every reading in the dock, and repaint the open pane.
    """
    text = STUDIO.read_text(encoding="utf-8")
    load = text.split("function loadProject(", 1)[1].split("\n  }", 1)[0]
    new = text.split("function newProject()", 1)[1].split("\n  }", 1)[0]
    for body in (load, new):
        assert "SESSION.reference = false;" in body
        assert "clearReadouts();" in body
        assert "redrawActivePlot()" in body
        for kind in ("constellation", "eye", "spectrum", "scope"):
            assert f"SESSION.plots.{kind} = [];" in body
    for pane in ("eye", "constellation", "spectrum"):
        assert f'drawNotRun(ctx, w, h, "{pane}")' in text


def test_the_canvas_can_be_dragged_and_says_so() -> None:
    """A schematic larger than the window was unreachable past its edges.

    The grid carries `cursor: grab` so the affordance is visible before it is
    tried, the pan offset and the zoom are written into one transform so they
    cannot disagree, and Reset view puts both back — a reset that fixed the zoom
    and left the canvas off-screen would not have fixed anything.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "#graph { cursor: grab; }" in text
    assert "#canvas-wrap.panning" in text
    assert "const view = { x: 0, y: 0 };" in text
    assert "const resetView = () => {" in text
    # Panning must not eat the selection; a plain click on the bed still clears it.
    assert "if (!wasDrag && event.target" in text, (
        "the click-clears-selection path was lost when panning took over the bed"
    )


def test_the_canvas_has_no_edges_to_lose_a_block_behind() -> None:
    """The bug: a block dragged below the viewBox simply stopped being drawn.

    An SVG clips to its viewBox. With that box fixed at 1000x530, a block at
    y=600 was not rendered — and zooming *out*, which is the one gesture for
    "show me more", scaled the element down and revealed exactly nothing,
    because the clip is in user units and moved with it.

    The viewport is the viewBox now: pan and zoom set its origin and its size, so
    the box is the window rather than the page and there is nothing outside it to
    clip. This pins that, because reverting to a CSS transform would look right
    on the shipped project — whose blocks all fit — and lose every block anyone
    dragged past the edge.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert 'svg.setAttribute("viewBox"' in text, "the viewport is no longer the viewBox"
    assert "${VIEW_W / z} ${VIEW_H / z}" in text, "zooming no longer resizes the window"
    assert "svg.style.transform" not in text, (
        "a CSS transform is back on the canvas; it clips at the viewBox and hides "
        "anything dragged outside it"
    )


def test_the_wheel_zooms_about_the_pointer_and_the_view_is_remembered() -> None:
    """Two things a user asked for, and the trap in each.

    The wheel must zoom rather than scroll — there is nothing to scroll to — and
    it must keep what is under the pointer under the pointer, which is done by
    measuring the same point before and after rather than by arithmetic over the
    box dimensions, where `preserveAspectRatio` gets a second chance to be wrong.

    The view is kept in sessionStorage, where the ground already is: a refresh
    should not throw away where you were looking. Restored values are validated
    because a NaN in a viewBox makes the entire canvas vanish.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert 'svg.addEventListener("wheel"' in text
    assert "{ passive: false }" in text, "a wheel handler that cannot preventDefault scrolls"
    assert "const before = svgPoint(event);" in text and "const after = svgPoint(event);" in text

    assert 'const VIEW_KEY = "maiman-view";' in text
    assert "sessionStorage.setItem(VIEW_KEY" in text
    assert "Number.isFinite(saved.zoom)" in text, "an unvalidated restore can empty the canvas"
    # A fresh document gets a fresh window onto it.
    for opener in ("function newProject()", "function loadProject("):
        body = text.split(opener, 1)[1].split(chr(10) + "  }", 1)[0]
        assert "resetView()" in body, f"{opener} keeps the previous project's viewport"


def test_every_analyser_of_a_kind_reaches_its_pane() -> None:
    """A graph with three spectrum analysers used to show one of them.

    `firstOfKind` returned the first match and dropped the rest, and *which* one
    that was depended on the order the engine happened to return its results in
    — so adding an unrelated block could silently change which trace you were
    looking at. Every one is kept now, tiled, captioned with the block it came
    from, and each has a checkbox.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "firstOfKind" not in text, "a pane is back to showing only the first analyser"
    assert "function tilesFor(" in text and "function drawTiles(" in text
    assert "function traceBar(" in text, "nothing renders the checkboxes"
    for kind in ("constellation", "eye", "spectrum"):
        assert 'traceBar("' in text
        assert f'visibleTraces("{kind}")' in text, f"{kind} does not filter by the checkboxes"

    # The bar is a view of the run, never a list kept alongside it.
    bar = text.split("function traceBar(", 1)[1].split(chr(10) + "  }", 1)[0]
    assert "replaceChildren()" in bar, "the bar accumulates instead of being rebuilt"
    assert "SESSION.hidden[kind]" in bar

    # A deleted analyser must not leave a hidden ghost that would silently hide
    # a later block of the same name.
    assert "if (!live.has(label)) SESSION.hidden[kind].delete(label);" in text


def test_more_than_one_block_can_be_selected() -> None:
    """Align needs it, and the always-hand cursor was hiding that it was missing.

    The selection is a set; `selected` stays the one the inspector shows, and the
    two are kept in step by helpers rather than by hand. Delete takes the whole
    group in one snapshot, so undo brings all of them back in one step — which is
    what "I deleted those four" means.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "const selection = new Set([" in text
    for helper in ("function selectOnly(", "function selectAlso(", "function clearSelection("):
        assert helper in text, f"{helper} is gone; the two selections can now disagree"
    assert "picked: [...selection]" in text, "undo no longer restores the whole selection"
    assert 'class="rubber"' in text or ".rubber {" in text

    # One snapshot for a group delete, not one per block.
    body = text.split("function deleteSelection()", 1)[1].split(chr(10) + "  }", 1)[0]
    assert body.count("snapshot()") == 1, "a group delete takes more than one undo to reverse"


def test_the_canvas_has_a_tool_and_the_cursor_names_it() -> None:
    """The hand used to be on the grid always, which said the bed could only be
    pushed around — and it was, because a drag there could not select. Now a
    drag draws a selection box, so the arrow is the truth and the hand appears
    only when a drag would pan.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "#graph { cursor: default; }" in text
    assert '#canvas-wrap[data-tool="pan"] #graph { cursor: grab; }' in text
    assert 'let tool = "select";' in text
    assert 'const panningNow = () => tool === "pan" || spaceHeld;' in text
    assert '$("#tool-select")' in text and '$("#tool-pan")' in text, "the toolbar is unwired"
    # Space is a momentary pan whatever the tool is, and must not stick.
    assert 'window.addEventListener("blur"' in text, "space can stick after alt-tab"


def test_spectra_share_one_pair_of_axes() -> None:
    """Tiled, each spectrum fitted its own wavelength range.

    Two analysers looking at different channels then came out as two plots whose
    axes did not match, which is the opposite of what putting them side by side
    was for — and with the window fitted to each trace, a channel outside it was
    simply not on the plot. They share axes now and are told apart by colour,
    the way two traces on an optical spectrum analyser are.

    The eye and the constellation stay tiled on purpose: they are 2-D
    histograms, and two of those on one axis is mud rather than a comparison.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "function drawSpectrumOverlay(" in text
    assert "const SERIES = [" in text and "seriesColour" in text
    # The range runs over every trace, not the one being drawn.
    body = text.split("function drawSpectrumOverlay(", 1)[1].split(chr(10) + "  }", 1)[0]
    assert "for (const trace of traces) {" in body
    assert 'drawTiles(ctx, w, h, [...shown, ...pinnedTiles("eye")], drawEyeInto)' in text, (
        "the eye stopped tiling"
    )
    assert (
        'drawTiles(ctx, w, h, [...shown, ...pinnedTiles("constellation")], drawConstellationInto)'
        in text
    )


def test_the_wavelength_window_can_be_set_by_hand() -> None:
    """Fitting is right until two channels are a nanometre apart and both become
    a spike. A window typed in is the difference between a plot and a picture.

    While fitting, the boxes show what the fit chose, so turning the tick off
    hands you the current window rather than a stale one; and a peak outside the
    window is not marked, because a marker pinned to the edge claims a reading
    that is not there.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "const AXIS = { manual: false" in text
    assert 'id="axis-auto"' in text and 'id="axis-centre"' in text and 'id="axis-span"' in text
    assert "if (AXIS.manual && AXIS.span > 0) {" in text
    assert "if (!(pn >= nm0 && pn <= nm1)) continue;" in text, (
        "a peak outside the window would be marked on the axis edge"
    )
    # Typing "1" on the way to "1550" must not jump the axis.
    assert "if (Number.isFinite(centre) && centre > 0) AXIS.centre = centre;" in text


def test_the_canvas_pans_with_the_right_button_too() -> None:
    """Asked for, and it costs nothing now that the canvas has a menu of its own:
    a right-*drag* pans and a right-*click* opens the canvas menu, decided on
    release. The browser's menu is suppressed on the canvas alone — the palette,
    inspector and log are text and copying from them is reasonable.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "if (event.button === 1 || event.button === 2) {" in text
    assert 'svg.addEventListener("contextmenu", (event) => event.preventDefault());' in text


def test_align_is_reachable_from_a_menu_and_not_only_an_icon() -> None:
    """It was an unlabelled toolbar icon, which is findable once you know it is
    there and not before. The menu is where someone looks for a thing they have
    not found yet.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert 'id="edit-align"' in text
    assert 'onMenu("edit-align"' in text
    assert 'setRow("edit-align", { enabled: selection.size >= 2 });' in text

    # And the eight operations are on the toolbar as well, each with its own
    # button, disabled until there is a selection to act on — which is how
    # somebody finds out they need one without it being written down.
    for how in ("left", "centre", "right", "top", "middle", "bottom", "dist-h", "dist-v"):
        assert f'id="tb-align-{how}"' in text, f"the toolbar lost its {how} button"
    assert "const alignAllowed = (how) =>" in text, "two places, two rules for when it applies"
    assert "refreshAlignButtons();" in text
    # Kept in step from the one function every selection change goes through.
    draw = text.split("function drawGraph(", 1)[1].split(chr(10) + "  }", 1)[0]
    assert "refreshAlignButtons()" in draw, "the buttons can fall out of step with the selection"


def test_the_plot_area_fits_the_box_that_holds_it() -> None:
    """A regression the trace bar caused, and the reason it only appeared then.

    ``.plot-wrap`` was a flex item in a *row*, where it stretched to the
    container's height. Putting the trace bar above it made it an item in a
    *column*, and a column flex item defaults to ``min-height: auto`` — it
    refuses to shrink below its content. The content is a canvas at
    ``height: 100%``, which then resolves against the canvas's own attribute
    height, so the wrap grew past the box holding it: measured, 205px of plot
    inside a 189px column, on every pane at once.
    """
    text = STUDIO.read_text(encoding="utf-8")
    wrap = text.split(".plot-wrap {", 1)[1].split("}", 1)[0]
    assert "min-height: 0" in wrap, (
        "the plot area can grow past its container again; every pane gets taller "
        "than the dock that holds it"
    )
    # The column it sits in needs the same, for the same reason.
    col = text.split(".plot-col {", 1)[1].split("}", 1)[0]
    assert "min-height: 0" in col


def test_the_inspector_greys_a_parameter_the_engine_will_not_read() -> None:
    """A box that is quietly ignored is a control the interface cannot back.

    The condition comes from the manifest — `applies_when` on the Param — so the
    page never decides for itself which boxes matter. A table maintained beside
    the editor would go stale the first time a flag was renamed, three files away
    from anything that would notice.

    Greyed rather than hidden, and with the reason: a box that disappears takes
    the knowledge that it exists with it, and one that is simply grey leaves you
    guessing which switch owns it.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "function applies(spec, manifest, values) {" in text
    assert "spec.applies_when" in text
    assert 'condition.startsWith("!")' in text, "the negated form is not handled"
    assert "no effect while" in text, "the reason is not shown"
    assert ".field.inert label" in text, "the row does not read as inactive"

    # Toggling a flag has to rebuild the panel, since it owns other rows.
    assert "function gatesSomething(type, flag) {" in text
    assert "if (gatesSomething(node.type, name)) {" in text

    # The manifests the page ships with carry the conditions, so this works
    # before the first call to /api/manifests returns.
    baked = embedded()["manifests"]
    assert baked["EDFA"]["parameters"]["saturation_power"]["applies_when"] == "saturate"
    assert baked["OpticalSpectrumAnalyzer"]["parameters"]["span"]["applies_when"] == "!auto_span"


def test_the_page_keeps_no_list_of_which_parameters_are_gated() -> None:
    """The one way this feature can rot, closed off.

    Every condition is read from the manifest at render time. A hard-coded pair
    here would work until somebody renamed a flag in the engine, and then grey
    out the wrong box for as long as it took anyone to notice.
    """
    text = STUDIO.read_text(encoding="utf-8")
    # The baked manifests are in a script tag of their own and are *full* of
    # these names -- they are the declaration. What must not name them is the
    # code that renders the panel.
    script = re.sub(r'<script id="maiman-data".*?</script>', "", text, flags=re.S).split(
        "<script>", 1
    )[1]
    for flag, gated in (
        ("saturate", "saturation_power"),
        ("auto_span", "center_wavelength"),
        ("thermal_noise", "load_resistance"),
        ("matched_filter", "roll_off"),
    ):
        pair = f'"{flag}"' in script and f'"{gated}"' in script
        assert not pair, (
            f"the page names both {flag!r} and {gated!r}; if that is a hard-coded "
            f"dependency, delete it and let the manifest say so"
        )


def test_a_small_scalar_is_not_rounded_to_zero() -> None:
    """A converged residual of 8e-6 printed to four decimals reads 0, which it is not."""
    text = STUDIO.read_text(encoding="utf-8")
    assert "toFixed(4)))" not in text and "value.toFixed(2)))" not in text
    assert text.count("scalarText(") >= 3


def test_a_loop_control_is_captioned_and_warns_until_it_converges() -> None:
    """Feedback's number is on ``residual``, not ``out``, and infinity is its first answer."""
    text = STUDIO.read_text(encoding="utf-8")
    assert 'node.type !== "Feedback"' in text
    assert 'at(node.id, "residual")' in text
    assert "has not converged" in text
    assert "Feedback" in embedded()["manifests"]


#: Each template, and the project file the script beside it writes.
TEMPLATE_FILES = {
    "laser-meters": "laser_meters.maiman",
    "loss-budget": "loss_budget.maiman",
    "mzm-curve": "mzm_curve.maiman",
    "pulse-spreading": "pulse_spreading.maiman",
    "chirp-compression": "chirp_compression.maiman",
    "soliton": "soliton.maiman",
    "splitters": "splitters.maiman",
    "ook-eye": "ook_eye.maiman",
    "receiver-sensitivity": "receiver_sensitivity.maiman",
    "dml-reach": "dml_reach.maiman",
    "mode-partition": "mode_partition.maiman",
    "pam4-lane": "pam4_lane.maiman",
    "cwdm4": "cwdm4.maiman",
    "gpon": "gpon.maiman",
    "edfa-basics": "edfa_basics.maiman",
    "amplified-chain": "amplified_chain.maiman",
    "wdm-osa": "wdm_osa.maiman",
    "dwdm-link": "dwdm_link.maiman",
    "launch-power": "launch_power.maiman",
    "fwm-dsf": "fwm_dsf.maiman",
    "roadm": "roadm.maiman",
    "raman": "raman.maiman",
    "qpsk-b2b": "qpsk_b2b.maiman",
    "coherent-sdfec": "coherent_sdfec.maiman",
    "dualpol": "dualpol.maiman",
    "acquisition": "acquisition.maiman",
    "zr400": "zr400.maiman",
    "zr800": "zr800.maiman",
    "loop": "loop.maiman",
    "pcs": "pcs.maiman",
    "coupler-length": "coupler_length.maiman",
    "mzi": "mzi.maiman",
    "ring": "ring.maiman",
    "birefringent-ring": "birefringent_ring.maiman",
    "chip-couplers": "chip_couplers.maiman",
    "pdk-splitter": "pdk_splitter.maiman",
    "fbg-strain": "fbg_strain.maiman",
    "fbg-drop": "fbg_drop.maiman",
    "tilted-grating": "tilted_grating.maiman",
    "lpg-pair": "lpg_pair.maiman",
    "otdr": "otdr.maiman",
    "metro-ring": "metro_ring.maiman",
    "submarine": "submarine.maiman",
    "zr-dwdm": "zr_dwdm.maiman",
    "rof": "rof.maiman",
    "free-space": "free_space.maiman",
    "lidar": "lidar.maiman",
    "qkd": "qkd.maiman",
}


def test_every_template_row_is_a_project_the_page_carries() -> None:
    """A row with no project behind it is a control the page cannot back."""
    text = STUDIO.read_text(encoding="utf-8")
    rows = set(re.findall(r'id="example-([a-z0-9-]+)"', text))
    assert rows == set(embedded()["templates"]) == set(TEMPLATE_FILES)


def test_the_examples_menu_is_in_roadmap_order() -> None:
    """Each row's number is the roadmap's, and the rows run in that order."""
    text = STUDIO.read_text(encoding="utf-8")
    menu = text[text.index('id="examples-menu"') :]
    menu = menu[: menu.index("</div>\n    </div>")]
    # Two rows may share a roadmap number, told apart by a letter: 4.6a, 4.6b.
    numbers = re.findall(r'role="menuitem" id="examples?-[a-z0-9-]+">(\d+)\.(\d+)([a-z]?) ', menu)
    order = [(int(a), int(b), c) for a, b, c in numbers]
    assert len(order) == len(TEMPLATE_FILES) + 1, "a row lost its number, or the flagship its row"
    assert order == sorted(order)
    assert len(set(order)) == len(order), "two rows share a number with nothing to tell them apart"
    for key, template in embedded()["templates"].items():
        row = re.search(rf'id="example-{key}">([^<]+)<', menu)
        assert row and row.group(1) == template["title"], key


def test_every_template_is_the_file_beside_its_script() -> None:
    """What the menu opens is the file a user could open by hand, not a copy of it."""
    for key, name in TEMPLATE_FILES.items():
        on_disk = json.loads((PROJECTS / name).read_text(encoding="utf-8"))
        assert embedded()["templates"][key]["project"] == on_disk, key


@pytest.mark.parametrize("key", sorted(TEMPLATE_FILES))
def test_every_template_runs(key: str) -> None:
    payload = run_project(embedded()["templates"][key]["project"])
    assert payload["results"], f"the {key} template produced no results"


def test_a_template_opens_as_a_copy() -> None:
    """Editing the canvas must not edit the template it came from."""
    text = STUDIO.read_text(encoding="utf-8")
    assert "structuredClone(TEMPLATES[key].project)" in text


# ---------------------------------------------------------------------------
# Teaching: the lesson panel and the marks on the canvas


def test_every_project_the_page_opens_carries_a_lesson() -> None:
    """The page's own project and every template open with their notes beside them."""
    data = embedded()
    projects = {"(the page's own)": data["project"]}
    projects.update({key: t["project"] for key, t in data["templates"].items()})
    for key, project in projects.items():
        notes = project.get("notes") or {}
        assert notes.get("title") and notes.get("body"), f"{key} has no lesson"
        labels = {node["id"] for node in project["nodes"]}
        # `[[run]]` is an action (Phase 4), not a block; the actions are checked
        # in test_every_lesson_action_names_a_block_and_a_parameter_that_exist.
        named = set(re.findall(r"\[\[([A-Za-z0-9_\-]+)\]\]", notes["body"])) - {"run"}
        assert named, f"the {key} lesson never points at a block"
        assert named <= labels, f"the {key} lesson names {sorted(named - labels)}"


def test_every_template_mark_is_a_kind_the_page_draws() -> None:
    text = STUDIO.read_text(encoding="utf-8")
    kinds = set(re.findall(r"(\w+): \"\w+\"", text[text.index("const ANN_KINDS") :][:200]))
    for key, template in embedded()["templates"].items():
        marks = template["project"].get("annotations", [])
        assert marks, f"{key} has no marks on its canvas"
        assert len({m["id"] for m in marks}) == len(marks), f"{key} repeats a mark id"
        for mark in marks:
            assert mark["kind"] in kinds, (key, mark)
            fields = ("x1", "y1", "x2", "y2") if mark["kind"] == "arrow" else ("x", "y", "w", "h")
            assert all(math.isfinite(mark[f]) for f in fields), (key, mark)


def test_formulas_are_drawn_without_fetching_anything() -> None:
    """The page opens off disk with no network, so maths cannot come from a CDN.

    TeX is turned into MathML in the page and the browser draws it. A script or
    stylesheet tag pointing anywhere would be the first thing this file fetched.
    """
    text = STUDIO.read_text(encoding="utf-8")
    assert "function texToMathML(" in text
    assert not re.search(r"<script[^>]+src=", text), "the page loads a script from somewhere"
    assert not re.search(r"<link[^>]+stylesheet", text), "the page loads a stylesheet"


def test_teaching_material_is_saved_and_reopened() -> None:
    """What the canvas holds is what Save writes and what Open reads back."""
    text = STUDIO.read_text(encoding="utf-8")
    assert "PROJECT.annotations = cleanAnnotations(document_.annotations)" in text
    assert "const notes = cleanNotes(document_.notes)" in text
    assert "annotations: PROJECT.annotations, notes: PROJECT.notes" in text, (
        "undo no longer covers the marks and the lesson"
    )


# ---------------------------------------------------------------------------
# The editor you can trust (docs/ux-plan.md, phase 1)


def studio_text() -> str:
    return STUDIO.read_text(encoding="utf-8")


def function_body(name: str) -> str:
    """One top-level function of the page, from its name to its closing brace.

    The page's functions are indented two spaces inside one closure, so the
    first line that is exactly two spaces and a brace closes the function. The
    other tests slice the page the same way.
    """
    text = studio_text()
    assert f"function {name}(" in text, f"the page has no function {name}"
    rest = text.split(f"function {name}(", 1)[1].split(chr(10) + "  }", 1)[0]
    return f"function {name}({rest}{chr(10)}  }}"


#: What the subcircuit helpers read that is not a function: the type name and
#: the stack of open subcircuits.
SUB_PRELUDE = 'const SUBCIRCUIT = "Subcircuit"; const SUBSTACK = [];'


def run_js(names: list[str], expression: str, prelude: str = "", **globals_: Any) -> Any:
    """Evaluate the page's own functions under Node, with the globals they read.

    Pure functions only: a rule such as "copy keeps only the wires inside the
    selection" is checked by running the code that applies it, not a copy of it
    written here. Skipped where there is no Node, which is not the CI runners.
    """
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node to run the page's functions")
    lines = [f"const {key} = {json.dumps(value)};" for key, value in globals_.items()]
    # The page's words: most functions say something, through t().
    if "const STRINGS" not in prelude and "t" not in names:
        lines += [js_const("STRINGS"), function_body("t"), function_body("counted")]
    elif "t" in names and "const STRINGS" not in prelude:
        lines += [js_const("STRINGS")]
    lines += [prelude]
    lines += [function_body(name) for name in names]
    lines.append(f"process.stdout.write(JSON.stringify({expression}));")
    # On stdin, not -e: with the string table and a catalogue the program is
    # longer than a command line may be.
    done = subprocess.run(
        [node], input=chr(10).join(lines), capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_page_asks_before_discarding_unsaved_work() -> None:
    """Nothing the user does may silently lose work.

    One flag, set from the two places every edit already passes through —
    ``snapshot()``, which each undoable edit takes, and ``afterEdit()`` — rather
    than at each of the thirty call sites, where the one that forgets is the
    one that loses an afternoon. Closing the tab asks while it is set; New,
    an example and a file ask before replacing the document.
    """
    text = studio_text()
    assert 'window.addEventListener("beforeunload"' in text
    assert "if (!dirty) return;" in text.split('"beforeunload"', 1)[1][:200]
    assert "markDirty()" in function_body("afterEdit")
    assert "markDirty()" in function_body("snapshot")
    # Edits that take one snapshot for many changes say so themselves.
    assert "markDirty()" in function_body("bindFields")
    assert "markDirty()" in function_body("editLesson")

    assert "if (!confirmDiscard()) return;" in function_body("newProject")
    confirm = function_body("confirmDiscard")
    assert "if (!dirty) return true;" in confirm and "window.confirm(" in confirm
    # The examples and the flagship ask too, and a file asks once it is read.
    assert text.count("if (!confirmDiscard()) return;") >= 5

    # And a save, a load or New is what makes the document clean again.
    for name in ("loadProject", "newProject"):
        assert "markClean()" in function_body(name), name
    assert "markClean()" in function_body("saved")
    # The marker is in the title bar and the tab both.
    title = function_body("showTitle")
    assert "document.title" in title and "#project-name" in title


def test_an_unsaved_project_survives_a_reload() -> None:
    """The document goes to localStorage half a second after the last edit."""
    text = studio_text()
    assert 'const AUTOSAVE_KEY = "maiman-autosave";' in text
    assert "scheduleAutosave()" in function_body("markDirty")
    schedule = function_body("scheduleAutosave")
    assert "clearTimeout(autosaveTimer)" in schedule, "the write is not debounced"
    assert "setTimeout(writeAutosave, AUTOSAVE_DELAY)" in schedule
    assert "const AUTOSAVE_DELAY = 500;" in text

    write = function_body("writeAutosave")
    assert "try {" in write, "a private window throws on storage and would take the page down"
    assert "!document_.nodes.length" in write, "an empty canvas would overwrite real work"

    # Offered on load, reachable later from the menu, gone after a save.
    assert "offerRecovery();" in text
    assert 'onMenu("file-recover", recoverAutosave)' in text
    assert 'setRow("file-recover", { enabled: Boolean(readAutosave()) })' in text
    assert "dropAutosave()" in function_body("saved")


def test_save_writes_in_place_where_the_browser_allows_and_downloads_otherwise() -> None:
    """Feature-detected, never sniffed; and the download path is still there."""
    text = studio_text()
    assert 'typeof window.showSaveFilePicker === "function"' in text
    assert "window.showOpenFilePicker" in text
    assert "link.download" in function_body("downloadText")
    save = function_body("saveProject")
    assert "writeToHandle(fileHandle, text)" in save
    assert "saved(" + said("written in place") in save and "saved(" + said("downloaded") in save
    # A fresh document is not the file the last one came from.
    assert "fileHandle = null;" in function_body("newProject")
    assert "fileHandle = null;" in function_body("loadProject")
    # Still nothing posted anywhere.
    for name in ("saveProject", "saveProjectAs", "openFileDialog"):
        assert "fetch(" not in function_body(name), name


def test_zoom_to_fit_is_reachable_from_the_menu_the_toolbar_and_the_keyboard() -> None:
    text = studio_text()
    assert 'id="view-zoom-fit"' in text and 'onMenu("view-zoom-fit"' in text
    assert 'id="zoom-fit"' in text and '$("#zoom-fit").addEventListener("click"' in text
    assert '["shift+1", ' + said("Zoom to fit everything on the canvas") in text
    assert 'code: "Digit1"' in text
    assert 'svg.addEventListener("dblclick"' in text
    # Every project now opens framed, not only the ones with a lesson.
    assert "requestAnimationFrame(fitContent);" in function_body("loadProject")
    assert "if (notes) requestAnimationFrame(fitContent)" not in text


def test_a_copied_subgraph_keeps_only_the_wires_inside_it() -> None:
    """A wire with one end outside the copy has nowhere to land in the paste."""
    project = {
        "nodes": [{"id": i, "type": "Fiber", "params": {"length": 1}} for i in "abcd"],
        "edges": [
            {"from": ["a", "out"], "to": ["b", "in"]},
            {"from": ["b", "out"], "to": ["c", "in"]},
            {"from": ["c", "out"], "to": ["d", "in"]},
        ],
        "annotations": [{"id": "a1", "kind": "note", "x": 0, "y": 0, "w": 9, "h": 9}],
    }
    layout = {i: {"x": 10 * n, "y": 5} for n, i in enumerate("abcd")}
    clip = run_js(
        ["clipboardFrom"],
        'clipboardFrom(PROJECT, LAYOUT, ["a", "b", "c"], ["a1"])',
        PROJECT=project,
        LAYOUT=layout,
    )
    assert clip["maiman-clipboard"] == 1, "a paste elsewhere could not tell it from text"
    assert [n["id"] for n in clip["nodes"]] == ["a", "b", "c"]
    assert [(e["from"][0], e["to"][0]) for e in clip["edges"]] == [("a", "b"), ("b", "c")]
    assert [a["id"] for a in clip["annotations"]] == ["a1"]
    assert set(clip["layout"]) == {"a", "b", "c"}

    # And Duplicate with wires is the same rule, not a second one.
    assert "selectionClip()" in function_body("duplicateWithWires")
    assert "clipboardFrom(PROJECT, LAYOUT" in function_body("selectionClip")


def test_paste_assigns_fresh_labels_and_one_undo_step() -> None:
    clip = {
        "maiman-clipboard": 1,
        "nodes": [
            {"id": "f", "type": "Fiber", "params": {}},
            {"id": "f2", "type": "Fiber", "params": {}},
        ],
        "edges": [{"from": ["f", "out"], "to": ["f2", "in"]}],
        "annotations": [
            {
                "id": "a1",
                "kind": "note",
                "x": 0,
                "y": 0,
                "w": 9,
                "h": 9,
                "text": "see [[f]] and [[elsewhere]]",
            }
        ],
        "layout": {"f": {"x": 0, "y": 0}, "f2": {"x": 140, "y": 0}},
    }
    plan = run_js(
        ["pastePlan", "labelFor", "isSub", "renameInside"],
        'pastePlan(CLIP, ["f", "f2", "f3"], ["a1"], 24, 24)',
        prelude=SUB_PRELUDE,
        CLIP=clip,
    )
    labels = [n["id"] for n in plan["nodes"]]
    assert len(set(labels)) == 2 and not set(labels) & {"f", "f2", "f3"}, labels
    rename = plan["rename"]
    assert plan["edges"] == [{"from": [rename["f"], "out"], "to": [rename["f2"], "in"]}]
    assert plan["layout"][rename["f2"]] == {"x": 164, "y": 24}
    assert plan["annotations"][0]["id"] != "a1"
    assert plan["annotations"][0]["text"] == f"see [[{rename['f']}]] and [[elsewhere]]"

    paste = function_body("pasteClip")
    assert paste.count("snapshot()") == 1, "a paste must come back in one undo"
    # The clipboard keys are the browser's own events, so a paste from another
    # window needs no permission, and inside a text field they are left alone.
    text = studio_text()
    for event in ("copy", "cut", "paste"):
        assert f'document.addEventListener("{event}"' in text
    assert "if (binding.native) return;" in text


def test_the_canvas_has_a_context_menu_and_every_row_runs_something() -> None:
    """The same rule as the menubar: every row is wired through ``onMenu``.

    ``test_every_menu_row_runs_something`` already scans every
    ``role="menuitem"`` in the page, which now includes these. This pins that
    the menu exists, has its four groups, and decides on release.
    """
    text = studio_text()
    menu = text[text.index('id="ctx-menu"') :]
    menu = menu[: menu.index("<!-- ===== Status bar")]
    assert {g for g in re.findall(r'data-ctx="(\w+)"', menu)} == {"node", "wire", "ann", "bed"}
    rows = set(re.findall(r'role="menuitem" id="(ctx-[a-z0-9-]+)"', menu))
    assert len(rows) >= 15
    for row in rows:
        assert f'onMenu("{row}"' in text, f"{row} runs nothing"
    # Opened on release, not on the press, so a right-drag can still pan.
    assert "const rightClick = !wasDrag && panning.button === 2;" in text
    assert "const CTX_SLOP = 3;" in text
    assert '"shift+F10"' in text and 'event.key === "ContextMenu"' in text


def test_the_canvas_is_reachable_from_the_keyboard() -> None:
    text = studio_text()
    assert text.startswith('<html lang="en">')
    graph = text[text.index('<svg id="graph"') :][:400]
    assert 'tabindex="0"' in graph
    for keys in ('"arrows"', '"shift+arrows"', '"tab"', '"shift+tab"', '"enter"'):
        assert f"[{keys}, " in text, f"{keys} is not in SHORTCUTS"
    # One undo step per burst of arrow presses.
    nudge = function_body("nudge")
    assert "if (!nudging) { snapshot(); nudging = true; }" in nudge
    # A run's end is said aloud as well as drawn.
    assert "flashHint(" + said("run complete in {value} s") in text
    hint = text[text.index('<div id="canvas-hint"') :][:120]
    assert 'aria-live="polite"' in hint


def test_the_side_panels_can_be_hidden_and_the_narrow_note_is_gone() -> None:
    text = studio_text()
    assert "narrow-note" not in text, "the note promising overlays is still there"
    assert "[`${MOD}+B`, " + said("Show or hide the palette") in text
    assert "[`${MOD}+shift+B`, " + said("Show or hide the inspector") in text
    assert 'onMenu("view-palette"' in text and 'onMenu("view-inspector"' in text
    assert 'const PANEL_KEY = "maiman-panels";' in text
    assert '.body[data-palette="closed"]' in text
    # Below 940 px they open over the canvas instead of being dropped.
    narrow = text.split("@media (max-width: 940px) {", 1)[1].split(chr(10) + "  }", 1)[0]
    assert "position: absolute" in narrow and "display: none" not in narrow
    # And hiding one does not move the view under the hand.
    assert "fitContent" not in function_body("togglePanel")


def test_the_port_legend_is_in_the_status_bar() -> None:
    text = studio_text()
    assert "canvas-badge" not in text, "the legend is back on the canvas"
    bar = text[text.index('<div class="statusbar">') :]
    assert 'id="sb-legend"' in bar[: bar.index("</div>\n</div>")]
    assert "PORT_TYPES.map(" in function_body("buildLegend")
    assert 'onMenu("view-legend", toggleLegend)' in text
    # Every port type the engine has is in the list the legend is drawn from.
    types = set()
    for manifest in embedded()["manifests"].values():
        types |= set(manifest["ports"]["inputs"].values())
        types |= set(manifest["ports"]["outputs"].values())
    listed = set(re.findall(r'"(\w+)"', text.split("const PORT_TYPES = [", 1)[1].split("]", 1)[0]))
    assert types <= listed, f"no colour for {sorted(types - listed)}"
    # And each has a token in both grounds.
    for type_ in listed:
        assert text.count(f"--{type_}: #") == 3, f"--{type_} is not defined on every ground"


def test_the_run_button_counts_the_inputs_the_engine_will_refuse() -> None:
    """The hollow-port rule, counted where the hand is about to go."""
    text = studio_text()
    assert 'id="run-problems"' in text
    assert "showProblems(graphProblems());" in function_body("drawGraph")
    problems = run_js(
        ["graphProblems", "manifestOf", "isSub", "subManifest", "resolvePort"],
        "graphProblems()",
        prelude=SUB_PRELUDE,
        PROJECT={
            "nodes": [
                {"id": "tx", "type": "CWLaser", "params": {}},
                {"id": "fib", "type": "Fiber", "params": {}},
                {"id": "pm", "type": "PowerMeter", "params": {}},
            ],
            "edges": [{"from": ["tx", "out"], "to": ["fib", "in"]}],
        },
        DATA={"manifests": embedded()["manifests"]},
    )
    assert [p["message"] for p in problems] == ["pm.in has no source"]
    # The engine refuses the same graph, which is what the count promises.
    project = {
        "schema_version": 1,
        "context": embedded()["project"]["context"],
        "nodes": [
            {"id": "tx", "type": "CWLaser", "params": {}},
            {"id": "fib", "type": "Fiber", "params": {}},
            {"id": "pm", "type": "PowerMeter", "params": {}},
        ],
        "edges": [{"from": ["tx", "out"], "to": ["fib", "in"]}],
    }
    with pytest.raises(Exception, match=r"pm|in"):
        run_project(project)
    # Run is never disabled by it: the engine's refusal is the authority.
    assert "runBtn.disabled" not in function_body("showProblems")


def test_the_metric_strip_shows_only_what_the_graph_measures() -> None:
    """A WDM link has no constellation analyser, so it has no EVM cell at all."""
    project = json.loads((PROJECTS / "wdm_osa.maiman").read_text(encoding="utf-8"))
    results = run_project(project)["results"]
    kinds = {value["kind"] for ports in results.values() for value in ports.values()}
    assert "constellation_measurement" not in kinds and "eye_measurement" not in kinds

    osnr = next(
        value["value"]
        for node in project["nodes"]
        if node["type"] == "OSNRMeter"
        for value in results[node["id"]].values()
        if value["kind"] == "scalar"
    )
    power = [
        value
        for node in project["nodes"]
        if node["type"] == "PowerMeter"
        for value in results[node["id"]].values()
        if value["kind"] == "power"
    ][-1]
    bare = {"nodes": [{"id": n["id"], "type": n["type"]} for n in project["nodes"]]}
    measured = {"soft": None, "hard": None, "osnr": osnr, "power": power}
    after = run_js(["metricStrip"], "metricStrip(MEASURED)", PROJECT=bare, MEASURED=measured)
    before = run_js(["metricStrip"], "metricStrip(null)", PROJECT=bare)
    assert [c["label"] for c in after] == ["OSNR", "POWER"]
    assert [c["label"] for c in before] == ["OSNR", "POWER"], "before a run it names the same"
    assert all(c["value"] == "—" for c in before)
    assert after[0]["value"] == f"{osnr:.2f} dB"

    # An on-off-keyed link with a BER analyser shows what it will measure.
    ook = {"nodes": [{"id": "ber", "type": "BERAnalyzer"}, {"id": "pm", "type": "PowerMeter"}]}
    labels = [c["label"] for c in run_js(["metricStrip"], "metricStrip(null)", PROJECT=ook)]
    assert labels == ["Q", "Q dB", "BER", "BIT ERR"], "four is the cap, in priority order"


def test_the_sensitivity_readouts_are_cleared_with_the_reference_they_describe() -> None:
    """The plot said "No sweep in this session" beside a QPSK threshold.

    The summary was written once at load from the bundled curves and never
    taken down. It now follows the same rule as the plot it sits beside.
    """
    text = studio_text()
    summary = function_body("fillReferenceSummary")
    assert "if (!SESSION.reference || SESSION.hasRun || SWEEP.points) return;" in summary
    assert said("{name} at 1e-3") in summary
    assert text.count(said("{name} at 1e-3")) == 1, "a second writer of the reference summary"
    clear = function_body("clearReadouts")
    assert 'if (!SWEEP.points) $("#s-summary").innerHTML = "";' in clear
    # clearReadouts is what a run, New and every load already call.
    for name in ("applyRun", "newProject", "loadProject"):
        assert "clearReadouts();" in function_body(name), name
    # And in the order that lets it: the sweep is forgotten before the clear.
    for name in ("newProject", "loadProject"):
        body = function_body(name)
        assert body.index("SWEEP.points = null;") < body.index("clearReadouts();"), name


# --------------------------------------------------------------------------
# Phase 2: the inspector and the parameter loop
# --------------------------------------------------------------------------

#: The page's own definitions these tests run, which are arrows rather than
#: functions and so cannot be sliced out by name.
INSPECTOR_PRELUDE = """
const MIXED = Symbol("mixed");
const sameValue = (spec, a, b) =>
  spec.type === "bool" ? Boolean(a) === Boolean(b) : Number(a) === Number(b);
"""


def test_the_inspector_groups_what_the_manifest_groups() -> None:
    """Headings come from `group` on the Param, never from a table in the page."""
    text = studio_text()
    body = function_body("groupedFields")
    assert "spec.group" in body
    assert 'g === "Advanced" ? 2' in body, "Advanced is not sorted last"
    assert 'group !== "Advanced"' in function_body("groupOpen"), "Advanced does not start folded"
    assert 'GROUPS_KEY = "maiman-groups"' in text
    assert "sessionStorage.setItem(GROUPS_KEY" in function_body("setGroupOpen")
    assert "groupedFields(m, values" in function_body("renderInspector")
    # The page and the manifest agree that groups exist at all.
    assert embedded()["manifests"]["Fiber"]["parameters"]["dispersion"]["group"] == "Dispersion"


def test_the_page_keeps_no_table_of_parameter_groups() -> None:
    """The same rot as a table of gated parameters, closed off the same way.

    `Advanced` is named because it means something to the page (folded, last);
    any other group name in the script would be a copy of the engine's filing.
    """
    text = studio_text()
    script = re.sub(r'<script id="maiman-data".*?</script>', "", text, flags=re.S).split(
        "<script>", 1
    )[1]
    groups = {
        spec["group"]
        for manifest in embedded()["manifests"].values()
        for spec in manifest["parameters"].values()
        if spec.get("group")
    }
    named = sorted(g for g in groups - {"Advanced"} if f'"{g}"' in script)
    assert not named, f"the page names parameter groups itself: {named}"


def test_a_collapsed_group_says_when_it_hides_an_edit() -> None:
    """A folded group with a changed value in it counts them on its header."""
    text = studio_text()
    body = function_body("groupedFields")
    assert "changed" in body and "group-changed" in body
    assert '.insp-group:not([data-closed="true"]) .group-changed { display: none; }' in text
    assert ".group-changed" in function_body("refreshChanged"), "the count goes stale after an edit"
    # The rebuild after a flag keeps the panel where it was scrolled to.
    assert "inspector.scrollTop = scroll" in text


def test_a_parameter_can_be_stepped_from_the_keyboard() -> None:
    """Arrows step, shift by ten, alt by a tenth; the wheel only on a focused box."""
    steps = run_js(["stepFor"], "[80, 0.2, 1550, 0, -3, 0.005].map(stepFor)")
    assert steps == pytest.approx([1, 0.01, 100, 1, 0.1, 0.0001])

    text = studio_text()
    shortcuts = text.split("const SHORTCUTS = [", 1)[1].split("\n  ];", 1)[0]
    assert "stepField(event, 1)" in shortcuts
    assert "stepField(event, 10)" in shortcuts
    assert "stepField(event, 0.1)" in shortcuts
    assert "nextField(event)" in shortcuts, "Enter does not move to the next field"
    bind = function_body("bindFields")
    assert "FIELD_ACTIONS.set(input" in bind
    assert "document.activeElement !== input" in bind, "the wheel steps a box it is only over"
    assert said("{name} cannot go {limit} {next}{value}") in bind, "a clamp is silent"
    assert 'inputmode="decimal"' in function_body("fieldFor")
    # The keydown handler lets the inspector's own rows through while typing.
    assert 'if (typing && event.key !== "Escape" && !binding.inField) continue;' in text


def test_an_edited_parameter_shows_that_it_was_edited() -> None:
    """A dot, a reset to the declared default, and a count in the header."""
    changed = run_js(
        ["isChanged"],
        "[isChanged(S, 0.2), isChanged(S, 0.3), isChanged(S, undefined), isChanged(S, MIXED),"
        " isChanged(B, true), isChanged(B, false)]",
        prelude=INSPECTOR_PRELUDE,
        S={"type": "float", "default": 0.2},
        B={"type": "bool", "default": True},
    )
    assert changed == [False, True, False, True, False, True]
    field = function_body("fieldFor")
    assert 'changed ? " changed" : ""' in field
    assert said("Reset to default ({value})") in field
    assert "insp-changed" in function_body("renderInspector")
    bind = function_body("bindFields")
    assert "commit({ value: spec.default })" in bind, "reset bypasses the edit path"
    assert "snapshot()" in bind, "a parameter edit is not undoable"


def test_run_after_edit_coalesces_and_never_stacks_runs() -> None:
    """Five quick edits are one run; edits during a run queue one more, never two."""
    prelude = """
let clock = 0, nextId = 1, clicks = 0;
const timers = new Map();
const setTimeout = (fn, ms) => {
  const id = nextId++;
  timers.set(id, { fn, at: clock + ms });
  return id;
};
const clearTimeout = (id) => { timers.delete(id); };
function advance(ms) {
  clock += ms;
  for (const [id, t] of [...timers]) if (t.at <= clock) { timers.delete(id); t.fn(); }
}
const AUTORUN = { on: true, timer: null, queued: false };
const AUTORUN_DELAY = 300;
const SESSION = { api: true, running: false };
const runBtn = { click() { clicks += 1; SESSION.running = true; } };
"""
    result = run_js(
        ["scheduleAutorun", "autorunNow", "autorunAfterRun"],
        """(() => {
          for (let i = 0; i < 5; i += 1) { scheduleAutorun(); advance(100); }
          advance(300);
          const first = clicks;
          scheduleAutorun(); advance(300); scheduleAutorun(); advance(300);
          const during = clicks;
          SESSION.running = false; autorunAfterRun(); advance(300);
          return [first, during, clicks, AUTORUN.queued];
        })()""",
        prelude=prelude,
    )
    assert result == [1, 1, 2, False]
    text = studio_text()
    assert "autorunAfterRun()" in function_body("setBusy"), "a queued run is never started"
    assert 'id="sim-autorun"' in text and 'onMenu("sim-autorun", toggleAutorun)' in text
    assert 'AUTORUN_KEY = "maiman-autorun"' in text
    assert 'id="run-auto"' in text
    # Structural edits never start one: only the parameter paths schedule it.
    assert "scheduleAutorun()" not in function_body("addComponent")
    assert "scheduleAutorun()" not in function_body("afterEdit")


def test_the_field_text_says_only_what_it_needs_to() -> None:
    """No doc that repeats the name, no "range 0 … ∞" line under every box."""
    doc = run_js(
        ["docLine"],
        '[docLine("attenuation", {doc: "Attenuation"}), docLine("length", {doc: ""}),'
        ' docLine("gain", {doc: "Small-signal power gain"})]',
    )
    assert doc == ["", "", "Small-signal power gain"]
    ranges = run_js(
        ["rangeText"],
        "[rangeText({min: 0}), rangeText({min: 0, max: 1}), rangeText({}),"
        " rangeText({min: 1, choices: [1, 2]})]",
    )
    assert ranges[0] == {"line": "", "inline": "≥ 0"}
    assert ranges[1] == {"line": "0 … 1", "inline": ""}
    assert ranges[2] == {"line": "", "inline": ""}
    assert ranges[3] == {"line": "", "inline": ""}


def test_the_inspector_links_to_the_reference_and_explains_ports() -> None:
    """A Docs link per block and a sentence per port type, both from one place."""
    text = studio_text()
    render = function_body("renderInspector")
    assert "${DOCS_URL}/components/" in render
    assert "openExternal(docs)" in render
    assert "m.class" in render, "the chip does not carry the class path"
    nav = (ROOT / "docs" / "nav.yml").read_text(encoding="utf-8")
    assert "components/<Class>.md at /docs/components/<Class>" in nav
    for name in embedded()["manifests"]:
        assert (ROOT / "docs" / "components" / f"{name}.md").exists(), f"no reference page {name}"
    declared = re.search(r"const PORT_TYPES = \[([^\]]*)\]", text)
    assert declared
    described = text.split("const PORT_DESCRIPTION = {", 1)[1].split("};", 1)[0]
    for port in re.findall(r'"(\w+)"', declared.group(1)):
        assert f"{port}:" in described, f"no description for {port} ports"
    assert "portTitle(name, type" in text, "the canvas ports do not use it"


def test_a_sweep_can_be_started_from_the_parameter_it_varies() -> None:
    """⇅ beside a number opens the sweep of that parameter, seeded from its value."""
    text = studio_text()
    assert "field-sweep" in function_body("fieldFor")
    assert "sweepParameter(node.id, name)" in function_body("bindFields")
    sweep = function_body("sweepParameter")
    assert "fillSweepForm(id, name)" in sweep
    assert "seedSweepRange({ steps: true })" in sweep
    assert '$("#sw-from")' in sweep
    assert "rangeFor(" in function_body("seedSweepRange")
    seed = function_body("rangeFor")
    assert "v / 2" in seed and "2 * v" in seed and "10 * stepFor(0)" in seed
    # The form is a row across the top of the pane, with a table under the plot.
    assert 'class="sweep-form sweep-bar"' in text
    assert 'id="sw-table"' in text and 'id="sw-copy"' in text
    assert "fillSweepTable()" in function_body("fillSweepSummary")


def test_blocks_of_one_type_can_be_edited_together() -> None:
    """One form for several blocks of one type; one undo step for the edit."""
    text = studio_text()
    show = text.split("const showNode = (n) => {", 1)[1].split("\n  };", 1)[0]
    assert "MIXED" in show and "renderMixedSelection(many)" in show
    bind = function_body("bindFields")
    assert bind.count("snapshot()") == 1, "an edit of several blocks takes several snapshots"
    assert "for (const each of nodes)" in bind
    assert 'placeholder="${' + said("mixed") + ')}"' in function_body("fieldFor")
    mixed = function_body("renderMixedSelection")
    for action in ("duplicateWithWires", "deleteSelection", "alignSelection"):
        assert action in mixed, f"a mixed selection cannot {action}"


def test_the_palette_explains_a_block_before_it_is_added() -> None:
    """A tooltip from the docstring, a Recent section, and search by port type."""
    from maiman import manifests

    for name, manifest in manifests().items():
        assert manifest["summary"], f"{name} has no docstring sentence for its tooltip"
        assert "\n" not in manifest["summary"]
    text = studio_text()
    assert "m.summary" in function_body("showPaletteTip")
    assert "TIP_DELAY = 400" in text
    assert 'RECENT_KEY = "maiman-recent-types"' in text
    assert "rememberRecent(type)" in function_body("addComponent")
    assert "m.ports.inputs" in function_body("paletteWords")


# ---------------------------------------------------------------------------
# Phase 3: results you can keep, compare and take away
# ---------------------------------------------------------------------------


def test_every_run_is_kept_and_can_be_told_from_the_next() -> None:
    """History keeps twenty runs, never the pinned one's place, each with a name.

    ``recordRun`` is run here as the page runs it, over twenty-five runs with
    the first one pinned: the oldest unpinned runs go, the pinned one stays, and
    every entry carries its own document and a label saying which run it was.
    """
    prelude = (
        "const SESSION = { history: [], runCount: 0, pinned: 1, captions: {},"
        " plots: { constellation: [], eye: [], spectrum: [], scope: [] } };"
        "const HISTORY_RUNS = 20;"
        "const HISTORY_CHARS = 16e6;"
        "let edits = 0;"
        "function currentDocument() { edits += 1; return { nodes: [], n: edits }; }"
        "function paneOpen() { return false; }"
        "function renderHistory() {}"
    )
    kept = run_js(
        ["recordRun"],
        "(() => { for (let i = 0; i < 25; i += 1) recordRun({ results: {}, context: {} }, 0.5);"
        " return SESSION.history.map((e) => [e.id, e.label, e.document.n]); })()",
        prelude,
    )
    assert len(kept) == 20
    assert kept[0][0] == 1, "the pinned run was dropped to make room"
    assert [entry[0] for entry in kept[1:]] == list(range(7, 26))
    assert kept[-1][1] == "run 25 · 0.50 s"
    assert len({entry[2] for entry in kept}) == 20, "two runs share one document snapshot"

    # And a budget: runs too large to keep twenty of keep as many as fit, never
    # the pinned one's place or the run just made.
    big = run_js(
        ["recordRun"],
        "(() => { for (let i = 0; i < 6; i += 1) recordRun({ results: { x: 'y'.repeat(5e6) },"
        " context: {} }, 1); return SESSION.history.map((e) => e.id); })()",
        prelude,
    )
    assert big == [1, 5, 6], big

    text = studio_text()
    assert 'data-pane="hist"' in text and 'id="view-pane-hist"' in text
    assert "recordRun(payload, seconds)" in text, "a run is not recorded"
    assert said("history — run {viewing}") in function_body("markProvenance")
    restore = function_body("restoreRun")
    assert "snapshot()" in restore, "restoring a run cannot be undone"
    assert "resetView" not in restore, "restoring a run must not move the view"
    new = function_body("newProject")
    assert "window.confirm(" in new and "clearHistory()" in new


def test_a_document_diff_names_what_changed() -> None:
    """The pure diff behind History's Diff, run on fixtures."""
    manifests = {
        "Fiber": {"parameters": {"length": {"default": 80.0, "unit": "km"}}},
        "PowerMeter": {"parameters": {}},
    }
    before = {
        "context": {"sequence_length": 4096},
        "nodes": [
            {"id": "fib", "type": "Fiber", "params": {"length": 80.0}},
            {"id": "pm", "type": "PowerMeter", "params": {}},
            {"id": "old", "type": "PowerMeter", "params": {}},
        ],
        "edges": [{"from": ["fib", "out"], "to": ["pm", "in"]}],
    }
    after = {
        "context": {"sequence_length": 8192},
        "nodes": [
            {"id": "fib", "type": "Fiber", "params": {"length": 120.0}},
            {"id": "pm", "type": "PowerMeter", "params": {}},
            {"id": "pm2", "type": "PowerMeter", "params": {}},
        ],
        "edges": [{"from": ["fib", "out"], "to": ["pm2", "in"]}],
    }
    changes = run_js(
        ["diffDocuments"],
        "diffDocuments(before, after, manifests).map((c) => c.text)",
        before=before,
        after=after,
        manifests=manifests,
    )
    assert "fib.length: 80 → 120 km" in changes
    assert "context.sequence_length: 4096 → 8192" in changes
    minus = "\u2212"
    assert "+ pm2 (PowerMeter)" in changes and f"{minus} old (PowerMeter)" in changes
    assert "+ wire fib.out → pm2.in" in changes and f"{minus} wire fib.out → pm.in" in changes

    # Setting a parameter to its default is no change: a missing one means it.
    same = run_js(
        ["diffDocuments"],
        "diffDocuments({nodes: [{id: 'f', type: 'Fiber', params: {}}], edges: []},"
        " {nodes: [{id: 'f', type: 'Fiber', params: {length: 80}}], edges: []}, manifests)",
        manifests=manifests,
    )
    assert same == []


def test_a_pinned_run_is_drawn_beside_or_under_the_live_one_but_never_mixed() -> None:
    """Lines overlay, densities tile (§8e); the strip shows each figure's change."""
    text = studio_text()
    # Histograms: the pinned run is a tile of its own, passed through drawTiles.
    assert '[...shown, ...pinnedTiles("eye")]' in function_body("drawEye")
    assert '[...shown, ...pinnedTiles("constellation")]' in function_body("drawConstellation")
    assert "pinnedTiles" not in function_body("drawEyeInto")
    assert "pinnedTiles" not in function_body("drawConstellationInto")
    # Curves: under the live traces, dashed, in the quietest ink.
    spectrum = function_body("drawSpectrum")
    assert 'pinnedTiles("spectrum")' in spectrum and 'tok("--ink-4")' in spectrum
    assert "[...pinned, ...traces]" in spectrum, "the pinned trace must be drawn first, under"
    assert "trace.pinned ? [4, 3] : []" in function_body("drawSpectrumOverlay")
    scope = function_body("drawScope")
    assert "[...pinnedScope, ...shown]" in scope and "s_.pinned ? [4, 3] : []" in scope
    assert "trace-pinned" in function_body("traceBar")
    assert 'id="view-compare"' in text and "setCompare(!SESSION.compare)" in text

    assert 'const LOWER_IS_BETTER = new Set(["EVM", "BER", "SYM ERR", "BIT ERR"]);' in text
    deltas = run_js(
        ["metricDelta", "fmt"],
        "[metricDelta({label: 'EVM', value: '7.39 %', num: 7.39}, {label: 'EVM', num: 7.18}),"
        " metricDelta({label: 'Q', value: '6.50', num: 6.5}, {label: 'Q', num: 7.0}),"
        " metricDelta({label: 'SNR', value: '22.6 dB', num: 22.6},"
        " {label: 'SNR', num: 22.6000001}),"
        " metricDelta({label: 'POWER', num: -3}, {label: 'POWER', num: null})]",
        "const LOWER_IS_BETTER = new Set(['EVM', 'BER', 'SYM ERR', 'BIT ERR']);",
    )
    assert deltas[0] == {"text": "+0.21", "verdict": "worse"}
    assert deltas[1] == {"text": "\u22120.5", "verdict": "worse"}
    assert deltas[2]["verdict"] == "same"
    assert deltas[3] is None


def ctx_calls(name: str) -> set[str]:
    """Every ``ctx.<member>`` a draw function uses."""
    return set(re.findall(r"\bctx\.([A-Za-z]+)", function_body(name)))


def test_the_plots_use_only_what_the_svg_writer_implements() -> None:
    """The SVG export draws with the same functions as the screen.

    So every member of the 2-D context a plot touches must exist on the SVG
    writer, or an export silently loses part of the plot. Listed from the draw
    functions themselves, so a new call in a plot fails here first.
    """
    drawers = [
        "drawTiles",
        "drawNothing",
        "drawNotRun",
        "drawNoEye",
        "drawEye",
        "drawEyeInto",
        "drawConstellation",
        "drawConstellationInto",
        "drawScope",
        "drawNoSpectrum",
        "drawSpectrum",
        "drawSpectrumOverlay",
        "drawSens",
        "drawSmatrix",
        "drawSweep",
        "drawHeatmap",
        "drawGoalPath",
    ]
    used = set().union(*(ctx_calls(name) for name in drawers))
    writer = function_body("svgContext")
    implemented = set(re.findall(r"^      (?:get |set )?([A-Za-z]+)\(", writer, re.MULTILINE))
    missing = sorted(used - implemented)
    assert not missing, f"the plots call {missing}, which the SVG writer does not implement"
    assert {"fillRect", "lineTo", "fillText", "clip", "arc", "setLineDash"} <= used

    svg = run_js(
        ["svgContext"],
        "(() => { const c = svgContext(100, 50); c.fillStyle = '#ffffff';"
        " c.fillRect(0, 0, 100, 50);"
        " c.save(); c.beginPath(); c.rect(5, 5, 90, 40); c.clip(); c.strokeStyle = '#000000';"
        " c.setLineDash([4, 3]); c.beginPath(); c.moveTo(0, 0); c.lineTo(10, 10); c.stroke();"
        " c.restore(); c.save(); c.translate(11, 25); c.rotate(-Math.PI / 2);"
        " c.textAlign = 'center';"
        " c.fillText('a < b', 0, 0); c.restore(); return c.toSVG('project · osa'); })()",
    )
    assert svg.startswith('<?xml version="1.0" encoding="UTF-8"?>')
    assert "<desc>project · osa</desc>" in svg
    assert svg.count("<g ") == svg.count("</g>") == 1
    assert 'stroke-dasharray="4 3"' in svg and "a &lt; b" in svg
    assert 'transform="matrix(0 -1 1 0 11 25)"' in svg
    # Paper unless asked: the export switches the ground and puts it back.
    onto = function_body("drawPaneOnto")
    assert '"light"' in onto and "export-ground" in onto and "finally" in onto
    name = run_js(
        ["exportName"],
        "exportName('wdm osa', 'osa', 'osa/1', new Date(2026, 11, 18, 9, 5), 'svg')",
    )
    assert name == "wdm_osa-osa-osa_1-20261218-0905.svg"


def test_every_pane_can_leave_as_a_file() -> None:
    """Each plot pane has Export, and each kind of pane has a writer."""
    text = studio_text()
    for pane in ("con", "eye", "osa", "scope", "sens", "smx"):
        assert f'data-export="{pane}"' in text, f"the {pane} pane has no Export"
    for row in ("export-svg", "export-png", "export-copy-png", "export-csv", "export-json"):
        assert f'id="{row}"' in text and f'onMenu("{row}"' in text
    table = function_body("paneTable")
    for pane in ("osa", "scope", "smx", "sens", "eye"):
        assert f'pane === "{pane}"' in table
    assert "power_dbm_per_" in table, "a spectrum's column must name its resolution bandwidth"
    assert "SWEEP.points" in function_body("paneJson") and "SMX.data" in function_body("paneJson")
    # The whole run, the script, and the strip.
    assert 'onMenu("file-export-results", exportRunResults)' in text
    results = function_body("exportRunResults")
    for key in ("document", "context", "results", "engine_version", "at"):
        assert f"{key}:" in results
    assert 'onMenu("file-export-python", exportPython)' in text
    python = function_body("exportPython")
    assert '"/api/export/python"' in python and "py-download" in python and "py-copy" in python
    assert 'setRow("file-export-python", { enabled: Boolean(SESSION.api) })' in text
    assert 'id="metric-copy"' in text and "copied ${cells.length} metrics" in text
    csv = run_js(
        ["tableCsv"],
        "tableCsv({head: ['x', 'a, b'], rows: [['1', '2']]})",
    )
    assert csv == 'x,"a, b"\n1,2\n'


def test_the_dock_can_be_resized_and_maximised() -> None:
    text = studio_text()
    assert 'id="dock-grip"' in text and 'role="separator"' in text
    assert "height: var(--dock-h, 292px);" in text
    resize = function_body("setDockHeight")
    assert "DOCK_MIN" in resize and '"--dock-h"' in resize and '"maiman-dock"' in resize
    assert "window.innerHeight * 0.7" in text and "const DOCK_MIN = 160;" in text
    assert "new ResizeObserver(" in text, "the plots do not follow the dock's size"
    assert '.body[data-dock="max"] .dock { grid-row: 1 / -1; height: auto; }' in text
    assert "`${MOD}+shift+M`" in text and "setDockMax(!DOCK.max)" in text
    assert "if (DOCK.max) { setDockMax(false); return; }" in function_body("onEscape")
    assert 'id="view-dock-max"' in text


def test_a_plot_readout_is_the_engine_s_sample_not_an_interpolation() -> None:
    """The readout and the markers name a sample the engine sent, by index."""
    reading = run_js(
        ["nearestSample", "readoutAt"],
        "[readoutAt({xs: [1550.4, 1550.3, 1550.2], ys: [-3.5, -20.25, -40.125]}, 1550.27),"
        " nearestSample([0, null, 2, NaN, 4], 2.9), nearestSample([], 1)]",
    )
    assert reading[0] == {"index": 1, "x": 1550.3, "y": -20.25}
    assert reading[1] == 2
    assert reading[2] == -1
    overlay = function_body("drawOverlay")
    assert "readoutAt(series" in overlay
    for name in ("drawOverlay", "readoutAt", "nearestSample", "fillMarkerBox"):
        body = function_body(name)
        assert "interpolat" not in body.replace("never an interpolation", "")
    # The keys live in the one table.
    assert said("Move the active plot marker one sample (plot focused)") in text_of_shortcuts()
    for pane in ("spectrum", "scope", "smatrix", "sweep"):
        name = {
            "spectrum": "drawSpectrumOverlay",
            "scope": "drawScope",
            "smatrix": "drawSmatrix",
            "sweep": "drawSweep",
        }[pane]
        assert "recordPlot(" in function_body(name), f"the {pane} plot records no readout map"


def text_of_shortcuts() -> str:
    text = studio_text()
    return text.split("const SHORTCUTS = [", 1)[1].split("\n  ];", 1)[0]


def test_the_eye_panel_reads_the_engine_s_opening() -> None:
    """Height and width come from the BER analyser's own result fields."""
    body = function_body("fillEyeEngine")
    assert "hard.eye_height" in body and "hard.eye_width_ui" in body
    assert "mean_one" not in body and "std_one" not in body, "the page derived the opening"
    assert "fillEyeEngine(hard, payload.context)" in function_body("applyRun")
    assert "eyeCursorDefaults(map)" in function_body("drawEyeCursors")


def test_the_theory_curve_is_asked_of_the_engine() -> None:
    """A BER curve's closed form comes from /api/theory, at measured points."""
    text = studio_text()
    request = function_body("requestTheory")
    assert '"/api/theory"' in request
    plan = function_body("theoryPlan")
    assert "q_factor" in plan and "snr_db" in plan
    script = text.split('<script>\n(() => {\n  "use strict";', 1)[1]
    own = re.search(r"function (erfc?|qFunction|berFrom\w*|theoreticalBer)\(", script)
    assert own is None, "the page computes an error rate of its own"
    assert 'id="sw-theory"' in text


def test_a_surface_and_a_goal_seek_are_the_engine_s() -> None:
    text = studio_text()
    run = function_body("runSweep")
    assert "axes" in run and "axis2Request()" in run
    assert "SWEEP.axes = payload.axes || [payload.axis]" in function_body("applySweep")
    heat = function_body("heatColour")
    assert 'tok("--ink-4")' in heat and 'tok("--optical")' in heat
    assert "--eye-" not in function_body("drawHeatmap"), "a measurement drawn in the density ramp"
    assert 'id="sim-goal-seek"' in text and 'onMenu("sim-goal-seek", openGoalSeek)' in text
    seek = function_body("runGoalSeek")
    assert '"/api/goal-seek"' in seek and "applyParamEdit(node, parameter, value)" in seek
    assert "snapshot()" in function_body("applyParamEdit"), "the found value cannot be undone"
    order = run_js(
        ["gridOf"],
        "gridOf('m.out.v').cells",
        "const SWEEP = { axes: [{node: 'a', parameter: 'x', values: [1, 2]},"
        " {node: 'b', parameter: 'y', values: [10, 20, 30]}],"
        " points: [0, 1, 2, 3, 4, 5].map((i) => ({ index: i })) };"
        "function sweepSeries() { return SWEEP.points.map((p) => ({ y: p.index })); }",
    )
    assert order == [[0, 1, 2], [3, 4, 5]], "the last axis must vary fastest, as the engine runs it"


# ---------------------------------------------------------------------------
# Phase 4: first run, glyphs, wires, arrange, lessons that act, subcircuits


def js_const(name: str) -> str:
    """One of the page's object literals, ``const NAME = {...};``, as JavaScript."""
    text = studio_text()
    start = text.index(f"  const {name} = {{")
    end = text.index(chr(10) + "  };", start) + len(chr(10) + "  };")
    return text[start:end]


def test_every_template_has_a_thumbnail_small_enough_to_carry() -> None:
    """The Welcome panel shows every example as a picture of its schematic.

    The pictures are baked into the page with the templates, so each one costs
    every visitor its bytes whether they open the panel or not.
    """
    for key, template in embedded()["templates"].items():
        thumb = template["thumb"]
        assert thumb.startswith("<svg") and thumb.endswith("</svg>"), key
        assert len(thumb.encode()) <= 2048, f"{key}'s thumbnail is {len(thumb)} bytes"
        assert "#" not in thumb, f"{key}'s thumbnail has a colour that is not a token"


def test_the_page_draws_a_thumbnail_the_way_the_exporter_does() -> None:
    """The flagship's picture is drawn in the page; it must match the exported ones."""
    from export_ui_data import thumbnail

    data = embedded()
    for key in ("ook-eye", "cwdm4", "zr-dwdm"):
        project = data["templates"][key]["project"]
        drawn = run_js(
            ["roundEven", "thumbnailSvg"],
            "thumbnailSvg(PROJECT_, MANIFESTS)",
            "const NODE_W = 116, NODE_H = 52;",
            PROJECT_=project,
            MANIFESTS=data["manifests"],
        )
        assert drawn == thumbnail(project, data["manifests"]), key


def test_the_tour_ends_on_a_number_the_engine_produces() -> None:
    """The closing card quotes the meter, so it is only as right as the run it read."""
    data = embedded()
    project = {
        "schema_version": 1,
        "context": data["templates"]["laser-meters"]["project"]["context"],
        "nodes": [
            {"id": "laser", "type": "CWLaser", "params": {}},
            {"id": "fiber", "type": "Fiber", "params": {}},
            {"id": "meter", "type": "PowerMeter", "params": {}},
        ],
        "edges": [
            {"from": ["laser", "out"], "to": ["fiber", "in"]},
            {"from": ["fiber", "out"], "to": ["meter", "in"]},
        ],
    }
    results = run_project(project)["results"]
    reading = results["meter"]["out"]["power_dbm"]
    text = run_js(
        ["t", "fmt", "valueOrDefault", "tourClosing"],
        "tourClosing()",
        js_const("STRINGS") + " const TOUR_KM = 80, TOUR_ALPHA = 0.2;"
        " const firstOf = (type) => PROJECT.nodes.find((n) => n.type === type);"
        " const SESSION = { results: RESULTS };",
        PROJECT=project,
        RESULTS=results,
        DATA={"manifests": data["manifests"]},
    )
    assert f"{reading:.2f}".replace("-", "\u2212") + " dBm" in text
    assert "80 km at 0.2 dB/km costs 16 dB" in text
    assert round(reading, 2) == -16.0, "the default laser, fibre and loss no longer add up"


def test_every_category_has_a_glyph() -> None:
    categories = {manifest["category"] for manifest in embedded()["manifests"].values()}
    drawn = js_table("GLYPHS", r'"([^"]+)":')
    assert categories <= drawn, f"no glyph: {sorted(categories - drawn)}"
    assert "Subcircuit" in drawn


def test_a_long_name_takes_two_lines_and_a_taller_card() -> None:
    lines = run_js(
        ["wrapTitle"],
        "[wrapTitle('Fiber'), wrapTitle('Mach-Zehnder Modulator'),"
        " wrapTitle('Optical Spectrum Analyzer With A Long Tail'),"
        " wrapTitle('Supercalifragilistic')]",
    )
    assert lines[0] == ["Fiber"]
    assert lines[1] == ["Mach-Zehnder", "Modulator"]
    assert len(lines[2]) == 2 and lines[2][1].endswith("\u2026") and len(lines[2][1]) <= 14
    assert lines[3] == ["Supercalifragi", "listic"]
    tall = run_js(
        ["wrapTitle", "nodeHeight"],
        "[nodeHeight({type: 'Fiber'}), nodeHeight({type: 'MachZehnderModulator'})]",
        "const NODE_H = 52, TALL_H = 64;"
        " const manifestOf = (n) => ({Fiber: {name: 'Fiber'},"
        " MachZehnderModulator: {name: 'Mach-Zehnder Modulator'}})[n.type];",
    )
    assert tall == [52, 64]
    assert "nodeHeight(" in function_body("portPos"), "wires would miss the dots on a tall card"


def test_the_card_sheds_detail_as_the_canvas_zooms_out() -> None:
    levels = run_js(
        ["lodLevel"],
        "[100, 60, 55, 54, 35, 34, 20].map((z) => lodLevel(z))",
        "const LOD_CAPTION = 55, LOD_TITLE = 35;",
    )
    assert levels == [2, 2, 2, 1, 1, 0, 0]
    assert "const LOD_CAPTION = 55, LOD_TITLE = 35;" in studio_text()


def test_an_orthogonal_wire_bends_at_right_angles_and_bridges_what_it_crosses() -> None:
    routes = run_js(
        ["orthogonalPoints"],
        "[orthogonalPoints({x: 0, y: 10}, {x: 100, y: 10}, 40),"
        " orthogonalPoints({x: 0, y: 10}, {x: 100, y: 50}, 80),"
        " orthogonalPoints({x: 200, y: 10}, {x: 0, y: 90}, 120)]",
    )
    straight, step, back = routes
    assert straight == [{"x": 0, "y": 10}, {"x": 100, "y": 10}]
    assert [p["x"] for p in step] == [0, 50, 50, 100]
    for route in routes:
        for p, q in itertools.pairwise(route):
            assert p["x"] == q["x"] or p["y"] == q["y"], "a diagonal segment"
    assert max(p["y"] for p in back) > 120, "a backward wire must pass under the cards"
    path = run_js(
        ["orthogonalPath"],
        "[orthogonalPath([{x: 0, y: 10}, {x: 100, y: 10}], [[{x: 50, y: 0}, {x: 50, y: 30}]]),"
        " orthogonalPath([{x: 0, y: 10}, {x: 100, y: 10}], []),"
        " orthogonalPath([{x: 0, y: 10}, {x: 50, y: 10}, {x: 50, y: 60}, {x: 100, y: 60}])]",
    )
    bridged, plain, bent = path
    assert bridged.count(" A") == 1 and "L44 10 A6 6 0 0 1 56 10" in bridged
    assert " A" not in plain
    assert bent.count(" Q") == 2, "each bend is a rounded corner"


def test_arrange_places_every_block_and_keeps_every_wire() -> None:
    """Arrange moves blocks and nothing else; on the flagship, no two share a place."""
    data = embedded()
    flagship = data["project"]
    looped = flagship["edges"] + [
        {"from": [flagship["nodes"][-1]["id"], "x"], "to": [flagship["nodes"][0]["id"], "y"]}
    ]
    for edges in (flagship["edges"], looped):
        placed = run_js(
            ["arrangeLayout"],
            "arrangeLayout(NODES, EDGES, {})",
            "const ARRANGE_X = 160, ARRANGE_Y = 80;",
            NODES=flagship["nodes"],
            EDGES=edges,
        )
        assert set(placed) == {n["id"] for n in flagship["nodes"]}
        spots = {(p["x"], p["y"]) for p in placed.values()}
        assert len(spots) == len(placed), "two blocks arranged onto one spot"
        for edge in flagship["edges"]:
            assert placed[edge["from"][0]]["x"] < placed[edge["to"][0]]["x"], edge
    arrange = function_body("arrangeByFlow")
    assert "Object.assign(LAYOUT, arrangeLayout(" in arrange
    assert "PROJECT.edges =" not in arrange and "snapshot()" in arrange, "arrange is undoable"


def lesson_actions(project: dict[str, Any]) -> list[str]:
    body = (project.get("notes") or {}).get("body", "")
    return [a for a in re.findall(r"\[\[([^\]]+)\]\]", body) if a == "run" or "=" in a]


def test_every_lesson_action_names_a_block_and_a_parameter_that_exist() -> None:
    """A lesson button that names a block the project does not have does nothing.

    Parsed by the page's own parser, then checked against the project it sits in
    and the live manifests: the block exists, the parameter is one of its own,
    and the value is the parameter's kind and inside its range.
    """
    data = embedded()
    projects = {"(the page's own)": data["project"]}
    projects.update({key: t["project"] for key, t in data["templates"].items()})
    raw = sorted({a for p in projects.values() for a in lesson_actions(p)})
    readings = run_js(["parseLessonAction"], "RAW.map(parseLessonAction)", RAW=raw)
    parsed = dict(zip(raw, readings, strict=True))
    catalogue = manifests()
    seen = 0
    for key, project in projects.items():
        types = {node["id"]: node["type"] for node in project["nodes"]}
        for text in lesson_actions(project):
            action = parsed[text]
            assert action is not None, f"{key}: [[{text}]] is not an action the page reads"
            seen += 1
            if action["kind"] == "run":
                continue
            assert action["label"] in types, f"{key}: [[{text}]] names no block"
            spec = catalogue[types[action["label"]]]["parameters"].get(action["param"])
            assert spec is not None, f"{key}: [[{text}]] names no parameter"
            if action["kind"] == "set":
                values = [action["value"]]
            else:
                values = [action["from"], action["to"]]
            for value in values:
                assert isinstance(value, bool) == (spec["type"] == "bool"), f"{key}: [[{text}]]"
                if isinstance(value, bool):
                    continue
                low, high = spec.get("min"), spec.get("max")
                assert low is None or value >= low, f"{key}: [[{text}]] is under {low}"
                assert high is None or value <= high, f"{key}: [[{text}]] is over {high}"
    assert seen > 30


def test_the_early_lessons_act_rather_than_describe() -> None:
    """Phases 1 and 2 are where a reader learns by doing; each says how, in buttons."""
    for key, template in embedded()["templates"].items():
        if template["title"].split(".")[0] not in {"1", "2"}:
            continue
        actions = lesson_actions(template["project"])
        assert actions, f"{key}'s lesson has nothing to press"
        assert "run" in actions, f"{key}'s lesson never says to run it again"


def test_what_s_new_is_this_version_s_notes() -> None:
    from export_ui_data import whats_new

    import maiman

    notes = embedded()["whatsNew"]
    assert notes["version"] == maiman.__version__
    assert notes == whats_new()
    assert notes["body"], f"docs/releases.md has no section for {maiman.__version__}"
    assert "pip install" not in notes["body"]


# ---------------------------------------------------------------------------
# The string table: every sentence the interface shows goes through t()


def js_string_tokens(code: str) -> list[tuple[int, str, str]]:
    """Every string and template literal of `code`, with where it sits.

    A small lexer, enough for the page: comments, the three kinds of quote,
    templates with nested `${}` (which can hold templates of their own), and
    regular expression literals told from division by what precedes them.
    Each token is (offset, text, call): a template's text is its quasis joined
    with NUL where an expression stood, and call is the name of the innermost
    function call the literal is an argument of ("" if none).
    """
    out: list[tuple[int, str, str]] = []
    n = len(code)
    calls: list[str] = []  # one entry per open bracket: the callee's name, or ""
    state = {"last": ""}  # the last significant character outside strings
    word = re.compile(r"[\w$]+")
    word_before = re.compile(r"[A-Za-z_$][\w$]*$")
    keywords = {"return", "typeof", "case", "in", "of", "else", "do", "yield", "await"}

    def callee(at: int) -> str:
        j = at
        while j > 0 and code[j - 1] in " \t\n":
            j -= 1
        m = word_before.search(code, max(0, j - 40), j)
        return m.group(0) if m else ""

    def skip_regex(j: int) -> int:
        k, in_class = j + 1, False
        while k < n and code[k] != "\n":
            if code[k] == "\\":
                k += 2
                continue
            if code[k] == "[":
                in_class = True
            elif code[k] == "]":
                in_class = False
            elif code[k] == "/" and not in_class:
                break
            k += 1
        k += 1
        while k < n and code[k].isalpha():
            k += 1
        return k

    def read_template(start: int) -> tuple[int, str]:
        j, parts, buf = start + 1, [], []
        while j < n:
            c = code[j]
            if c == "\\":
                buf.append(code[j : j + 2])
                j += 2
            elif c == "`":
                parts.append("".join(buf))
                return j + 1, "\x00".join(parts)
            elif c == "$" and code[j + 1 : j + 2] == "{":
                parts.append("".join(buf))
                buf = []
                j = lex(j + 2, until_brace=True)
            else:
                buf.append(c)
                j += 1
        return n, "\x00".join(parts)

    def lex(j: int, until_brace: bool = False) -> int:
        depth = 0
        while j < n:
            c = code[j]
            if c in " \t\r\n":
                j += 1
            elif code.startswith("//", j):
                j = code.find("\n", j) if "\n" in code[j:] else n
            elif code.startswith("/*", j):
                j = code.index("*/", j + 2) + 2
            elif c in "\"'":
                k = j + 1
                while k < n and code[k] != c:
                    k += 2 if code[k] == "\\" else 1
                out.append((j, code[j + 1 : k], calls[-1] if calls else ""))
                j, state["last"] = k + 1, "a"
            elif c == "`":
                k, text = read_template(j)
                out.append((j, text, calls[-1] if calls else ""))
                j, state["last"] = k, "a"
            elif c == "/" and state["last"] in "(,=:[!&|?{};+-*%<>~^":
                j, state["last"] = skip_regex(j), "a"
            elif c.isalnum() or c in "_$":
                m = word.match(code, j)
                assert m is not None
                state["last"] = "(" if m.group(0) in keywords else "a"
                j = m.end()
            else:
                if c in "([{":
                    calls.append(callee(j) if c == "(" else "")
                    depth += c == "{"
                elif c in ")]}":
                    if c == "}" and until_brace and depth == 0:
                        return j + 1
                    depth -= c == "}"
                    if calls:
                        calls.pop()
                state["last"] = c
                j += 1
        return j

    lex(0)
    return out


def app_script() -> tuple[str, int]:
    """The page's own script, and the line it starts on."""
    text = studio_text()
    start = text.index("<script>\n(() => {") + len("<script>\n")
    return text[start : text.index("</script>", start)], text[:start].count("\n")


def strings_table() -> dict[str, str]:
    table = js_const("STRINGS")
    return {
        m.group(1): json.loads(m.group(2))
        for m in re.finditer(r'^\s*"([^"]+)":\s*("(?:[^"\\]|\\.)*")', table, re.M)
    }


def said(value: str) -> str:
    """How the page's code asks for one sentence of its string table: `t("its.key"`."""
    keys = [key for key, text in strings_table().items() if text == value]
    assert keys, f"no sentence {value!r} in STRINGS"
    return f't("{keys[0]}"'


#: A sentence: two words, at least one letter of each lower case (so "SYM ERR",
#: a metric's name, is not one).
SENTENCE = re.compile(r"\b[A-Za-z]*[a-z][A-Za-z]*,? +[A-Za-z]*[a-z][A-Za-z]*\b")


def sentences_in(text: str) -> list[str]:
    """The words of a literal a person would read: its text between tags and
    the text of its title, aria-label and placeholder attributes."""
    plain = re.sub(r"<[^>]*>", " ", text)
    plain = re.sub(r"<[a-zA-Z/][^>]*$", " ", plain)  # a tag still open where it ends
    plain = re.sub(r"^[^<>]*>", " ", plain)  # a tag closed where it starts
    plain = re.sub(r"&[a-zA-Z]+;|&#\d+;", " ", plain)
    attrs = re.findall(r'\b(?:title|aria-label|placeholder)="([^"\x00]*)"', text)
    return [x for x in [plain, *attrs] if SENTENCE.search(x)]


#: Where English may stay in the code. Log lines and the reference run's log
#: are facts a run states, like the engine's own messages (the plan allows
#: both); category names are the engine's data; the rest is code that only
#: looks like words: SVG and selectors.
ALLOWED_AREAS = {"STRINGS", "LOG", "describe", "svgContext", "thumbnailSvg"}
ALLOWED_CALLS = {"logLine", "querySelector", "querySelectorAll", "closest", "getElementById"}
ENGINE_CATEGORIES = {"Optical Sources", "Electrical Sources", "Free Space", "Signal Flow"}


def test_the_page_s_code_says_nothing_in_english_outside_the_string_table() -> None:
    """A translation is a second STRINGS table, so no sentence may live anywhere else.

    Every string and template literal of the script is read; one that holds
    two words a person would read, and is not a log line, the engine's data or
    code, is a sentence that a translation would miss.
    """
    code, base = app_script()
    starts: list[int] = []
    names: list[str] = []
    for m in re.finditer(r"^  (?:async )?function\*? (\w+)|^  (?:const|let) (\w+)", code, re.M):
        starts.append(m.start())
        names.append(m.group(1) or m.group(2))
    found = []
    for offset, text, call in js_string_tokens(code):
        i = bisect.bisect_right(starts, offset) - 1
        area = names[i] if i >= 0 else ""
        if area in ALLOWED_AREAS or call in ALLOWED_CALLS or text in ENGINE_CATEGORIES:
            continue
        if re.search(r"(class|className|cls|font)\s*[:=]\s*$", code[max(0, offset - 30) : offset]):
            continue
        if text == "use strict" or text.endswith("monospace"):
            continue
        if sentences_in(text):
            found.append(f"line {base + code[:offset].count(chr(10)) + 1} ({area}): {text[:70]!r}")
    assert not found, "English outside STRINGS:\n" + "\n".join(found)


def test_every_key_the_page_asks_for_has_a_sentence() -> None:
    """t() hands a missing key back as itself, so a typo shows on screen as a key."""
    code, _ = app_script()
    table = strings_table()
    used = set(re.findall(r'\bt\("([^"]+)"', code))
    assert used <= set(table), f"no sentence for {sorted(used - set(table))}"
    counted_nouns = set(re.findall(r'\bcounted\([^,]+, "(\w+)"\)', code))
    for noun in counted_nouns:
        assert {f"count.{noun}", f"count.{noun}.one"} <= set(table), noun
    holes = run_js(
        ["t"], "t('wire.cannot-drive', { out: 'binary', inp: 'optical' })", js_const("STRINGS")
    )
    assert holes == "binary cannot drive optical"


class MarkupText(HTMLParser):
    """The markup's text and its data-t keys, element by element."""

    SKIP = {"script", "style", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[dict[str, Any]] = []
        self.skip = 0
        self.found: list[dict[str, Any]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if tag in self.SKIP:
            self.skip += 1
        entry = {"tag": tag, "attrs": a, "texts": [], "children": 0}
        if self.stack:
            self.stack[-1]["children"] += 1
        self.found.append(entry)
        if tag not in {"input", "br", "img", "hr", "meta", "link"}:
            self.stack.append(entry)

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self.skip -= 1
        while self.stack and self.stack[-1]["tag"] != tag:
            self.stack.pop()
        if self.stack:
            self.stack.pop()

    def handle_data(self, data: str) -> None:
        if self.stack and not self.skip and data.strip():
            self.stack[-1]["texts"].append(data)


def markup_elements() -> list[dict[str, Any]]:
    text = studio_text()
    parser = MarkupText()
    parser.feed(text[text.index('<div class="app">') : text.index("<script>\n(() => {")])
    return parser.found


#: Markup text that is not the interface's: the example titles and phase
#: names (lesson content, like the lessons), shortcut keys, and placeholders
#: the script replaces on load.
PLACEHOLDERS = {"project-name", "sb-sel", "tb-seed", "sb-blocks", "sb-links", "provenance"}


def test_the_markup_s_words_are_the_string_table_s() -> None:
    """data-t names the string for an element's text; the markup keeps the same words.

    So the page reads the same with the script off, and applyStrings() puts a
    translation over every word on load. Text with no data-t would be missed by
    it; a data-t whose markup says something else would change the page.
    """
    table = strings_table()
    collapse = lambda t: re.sub(r"\s+", " ", t).strip()  # noqa: E731
    uncovered = []
    for e in markup_elements():
        a = e["attrs"]
        for attr in ("title", "aria-label", "placeholder"):
            key = a.get(f"data-t-{attr}")
            if key:
                assert table.get(key) == a[attr], (
                    f"{key}: markup {a[attr]!r}, table {table.get(key)!r}"
                )
            elif SENTENCE.search(a.get(attr, "")):
                uncovered.append(f"{attr}={a[attr]!r}")
        texts = [collapse(t) for t in e["texts"]]
        if "data-t" in a:
            assert len(texts) == 1, f"{a['data-t']} names an element with {len(texts)} texts"
            assert table.get(a["data-t"]) == texts[0], (
                a["data-t"],
                texts[0],
                table.get(a["data-t"]),
            )
        elif "data-t-html" in a:
            assert a["data-t-html"] in table
        elif texts and any(re.search(r"[A-Za-z]{2,}", t) for t in texts):
            ident, cls = a.get("id", ""), a.get("class", "")
            if ident.startswith("example-") or "menu-key" in cls or ident in PLACEHOLDERS:
                continue
            if re.match(r"^\d+(\.\d+)? ", texts[0]):
                continue
            uncovered.append(" / ".join(texts))
    assert not uncovered, "markup text outside STRINGS: " + "; ".join(uncovered)
    html_keys = re.findall(r'data-t-html="([^"]+)"', studio_text())
    for key in html_keys:
        assert key in table
    assert "applyStrings();" in studio_text()


def group_ook(ids: list[str]) -> dict[str, Any]:
    data = embedded()
    project = data["templates"]["ook-eye"]["project"]
    layout = {n["id"]: n["ui"] for n in project["nodes"] if "ui" in n}
    grouped: dict[str, Any] = run_js(
        ["isSub", "resolvePort", "subManifest", "groupNodes"],
        "groupNodes(PROJECT_.nodes, PROJECT_.edges, LAYOUT, IDS, 'sub')",
        SUB_PRELUDE,
        PROJECT_=project,
        LAYOUT=layout,
        IDS=ids,
        DATA={"manifests": data["manifests"]},
    )
    return {**project, "nodes": grouped["nodes"], "edges": grouped["edges"]}


def test_a_group_made_on_the_canvas_runs_to_the_same_numbers() -> None:
    """Grouping is a drawing change: the engine flattens it back, labels and noise intact."""
    project = embedded()["templates"]["ook-eye"]["project"]
    grouped = group_ook(["fib", "pin", "lpf"])
    sub = next(n for n in grouped["nodes"] if n["type"] == "Subcircuit")
    assert sub["ports"]["inputs"] == {"fib.in": ["fib", "in"]}
    assert sub["ports"]["outputs"] == {"lpf.out": ["lpf", "out"]}
    assert run_project(grouped)["results"] == run_project(project)["results"]


def test_an_input_left_unfed_inside_a_group_is_exposed() -> None:
    grouped = group_ook(["mzm", "fib"])
    sub = next(n for n in grouped["nodes"] if n["type"] == "Subcircuit")
    assert set(sub["ports"]["inputs"]) == {"mzm.electrical_in", "mzm.optical_in"}


def test_ungroup_puts_back_what_group_took() -> None:
    data = embedded()
    project = data["templates"]["ook-eye"]["project"]
    layout = {n["id"]: n["ui"] for n in project["nodes"]}
    back = run_js(
        ["isSub", "resolvePort", "subManifest", "groupNodes", "ungroupNode"],
        "(() => { const g = groupNodes(P.nodes, P.edges, LAYOUT, ['fib', 'pin', 'lpf'], 'sub');"
        " const layout = { ...LAYOUT, sub: g.at };"
        " return ungroupNode(g.nodes, g.edges, layout, 'sub'); })()",
        SUB_PRELUDE,
        P=project,
        LAYOUT=layout,
        DATA={"manifests": data["manifests"]},
    )

    def strip(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(({k: v for k, v in n.items() if k != "ui"} for n in nodes), key=str)

    assert strip(back["nodes"]) == strip(project["nodes"])
    assert sorted(back["edges"], key=str) == sorted(project["edges"], key=str)
    for label in ("fib", "pin", "lpf"):
        assert back["layout"][label] == {k: round(v) for k, v in layout[label].items()}


def test_a_pasted_subcircuit_gets_labels_of_its_own() -> None:
    """Labels seed the noise, so a copy that kept them would be the same noise twice."""
    sub = {
        "id": "sub",
        "type": "Subcircuit",
        "params": {},
        "subgraph": {
            "nodes": [
                {"id": "fib", "type": "Fiber", "params": {}},
                {"id": "pin", "type": "PINPhotodiode", "params": {}},
            ],
            "edges": [{"from": ["fib", "out"], "to": ["pin", "in"]}],
        },
        "ports": {"inputs": {"fib.in": ["fib", "in"]}, "outputs": {"pin.out": ["pin", "out"]}},
    }
    copy = run_js(
        ["isSub", "labelFor", "renameInside"],
        "renameInside(SUB, new Set(['sub', 'fib', 'pin']))",
        SUB_PRELUDE,
        SUB=sub,
        DATA={"manifests": manifests()},
    )
    labels = {n["id"] for n in copy["subgraph"]["nodes"]}
    assert labels.isdisjoint({"fib", "pin"})
    assert copy["ports"]["inputs"]["fib.in"][0] in labels
    assert copy["subgraph"]["edges"][0]["from"][0] in labels


def test_the_desktop_app_opens_files_through_a_narrow_bridge() -> None:
    desktop = ROOT / "desktop"
    preload = (desktop / "preload.js").read_text(encoding="utf-8")
    main = (desktop / "main.js").read_text(encoding="utf-8")
    package = json.loads((desktop / "package.json").read_text(encoding="utf-8"))
    assert 'exposeInMainWorld("maimanDesktop"' in preload
    assert 'require("fs")' not in preload, "the page must not get the filesystem itself"
    assert "contextIsolation: true" in main and "nodeIntegration: false" in main
    assert '"maiman:open-path"' in main and ".maiman" in main
    assert "confirmQuit" in main and "window.maimanStudio" in studio_text()
    assert "preload.js" in package["build"]["files"]
    assert package["build"]["fileAssociations"][0]["ext"] == "maiman"


def test_a_first_visit_opens_the_welcome_and_a_reload_restores_the_work() -> None:
    start = function_body("startupWelcome")
    assert "sessionStorage" in start and "readAutosave()" in start
    assert start.index("visited") < start.index("openWelcome()")
    assert 'if (startupWelcome() !== "restored") offerRecovery();' in studio_text()
