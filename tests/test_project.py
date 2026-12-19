"""Validation of the .maiman project file format and the component registry."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from maiman import (
    Graph,
    ProjectError,
    SimulationContext,
    UnknownComponentError,
    load,
    manifests,
    registered_names,
    save,
)
from maiman.component import Param, PortType
from maiman.components import (
    BERAnalyzer,
    Combiner,
    CWLaser,
    DirectionalCoupler,
    ElectricalFilter,
    Fiber,
    MachZehnderModulator,
    NRZDriver,
    PINPhotodiode,
    PowerMeter,
    PRBSGenerator,
)
from maiman.components.electrical import PRBS_TAPS
from maiman.modulation import QAM_FORMATS, qam_constellation
from maiman.project import SCHEMA_VERSION, graph_from_dict, graph_to_dict, ui_from_dict
from maiman.registry import lookup


def _link_graph() -> Graph:
    """A full OOK link, so the round trip covers every kind of node and edge."""
    ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=8, sequence_length=512, seed=7)
    g = Graph(ctx)
    prbs = g.add(PRBSGenerator(order=15.0, label="prbs"))
    driver = g.add(NRZDriver(v_low=4.0, v_high=0.0, label="driver"))
    laser = g.add(CWLaser(power=-18.0, wavelength=1550.0, label="laser"))
    mzm = g.add(MachZehnderModulator(v_pi=4.0, extinction_ratio=30.0, label="mzm"))
    fiber = g.add(Fiber(length=40.0, attenuation=0.2, dispersion=17.0, label="fiber"))
    pin = g.add(PINPhotodiode(responsivity=0.8, shot_noise=True, label="pin"))
    lpf = g.add(ElectricalFilter(bandwidth=7.0, label="lpf"))
    analyzer = g.add(BERAnalyzer(label="ber"))

    g.chain(prbs, driver)
    g.connect(laser, mzm["optical_in"])
    g.connect(driver, mzm["electrical_in"])
    g.chain(mzm, fiber, pin, lpf)
    g.connect(lpf, analyzer["in"])
    g.connect(prbs["out"], analyzer["reference"])
    return g


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


def test_built_in_components_are_registered_on_import() -> None:
    names = registered_names()
    assert "CWLaser" in names
    assert "MachZehnderModulator" in names
    assert lookup("Fiber") is Fiber


def test_unknown_component_names_the_problem_and_the_fix() -> None:
    with pytest.raises(UnknownComponentError, match="import that package"):
        lookup("SomeoneElsesLaser")


def test_a_project_file_cannot_name_an_arbitrary_import_path() -> None:
    """Resolving a name by importing a dotted path out of a file would make
    opening someone else's project equivalent to running their code. Only
    already-registered names resolve.
    """
    with pytest.raises(UnknownComponentError):
        lookup("os.system")
    with pytest.raises(UnknownComponentError):
        lookup("maiman.components.sources.CWLaser")


def test_manifests_cover_every_registered_component() -> None:
    """The GUI palette is generated from the classes, so it cannot drift."""
    generated = manifests()
    assert set(generated) == set(registered_names())
    assert generated["CWLaser"]["ports"] == {"inputs": {}, "outputs": {"out": "optical"}}


def test_a_configurable_port_count_is_reported_as_a_default_instance_has_it() -> None:
    """The ports a block will have when someone drops one on a canvas.

    A component whose port count is an argument binds its ports in ``__init__``,
    so the class attribute is empty for exactly the components an editor most
    needs to draw — a combiner used to report no inputs at all, and could not be
    drawn or wired. Reading them off a default instance reports the two it will
    actually have.
    """
    generated = manifests()
    assert generated["Combiner"]["ports"]["inputs"] == {"in0": "optical", "in1": "optical"}
    assert generated["Splitter"]["ports"]["outputs"] == {"out0": "optical", "out1": "optical"}


def test_structural_arguments_are_listed_apart_from_parameters() -> None:
    """They are not the same kind of thing and an editor must not treat them alike.

    A parameter changes a number and can be edited in place; changing the port
    count invalidates every wire already drawn to the block. The manifest keeps
    them in separate sections so that distinction survives into the interface.
    """
    generated = manifests()
    assert generated["Combiner"]["structural"] == {"num_inputs": 2}
    assert generated["Splitter"]["structural"] == {"num_outputs": 2}
    assert generated["CWLaser"]["structural"] == {}
    assert "num_inputs" not in generated["Combiner"]["parameters"]


def test_port_types_are_one_vocabulary_on_both_sides() -> None:
    """The editor decides whether a wire is legal by comparing these strings.

    It refuses a connection when the source's output type is not equal to the
    target's input type. That comparison is only meaningful if both sides are
    spelled from the same small vocabulary — one side emitting "PortType.OPTICAL"
    while the other emits "optical" would refuse every connection ever
    attempted, and refuse it for a reason nobody could see.
    """
    vocabulary = {kind.value for kind in PortType}
    for name, manifest in manifests().items():
        for side in ("inputs", "outputs"):
            for port, kind in manifest["ports"][side].items():
                assert kind in vocabulary, f"{name}.{port} has port type {kind!r}"


def test_a_manifest_describes_something_that_can_actually_be_built() -> None:
    """Every entry in the palette must be constructible with no arguments.

    Clicking a component adds it with its defaults, so a component that cannot
    be built that way would put an entry in the palette that fails the moment it
    is used. The manifest survives such a component — it falls back to the class
    — but the palette should not contain one unnoticed.
    """
    for name in registered_names():
        lookup(name)(label="probe")


# --------------------------------------------------------------------------
# Round trip
# --------------------------------------------------------------------------


def test_saving_and_loading_reproduces_the_results_exactly(tmp_path: Path) -> None:
    """The property that makes a project file worth having: a saved experiment
    re-run later must give the same answer, bit for bit."""
    original = _link_graph()
    before = original.run()[next(c for c in original.components if isinstance(c, BERAnalyzer))]

    reloaded = load(save(original, tmp_path / "link.maiman"))
    analyzer = next(c for c in reloaded.components if isinstance(c, BERAnalyzer))
    after = reloaded.run()[analyzer]

    assert after.q_factor == before.q_factor
    assert after.errors == before.errors
    assert after.threshold == before.threshold


def test_round_trip_preserves_structure(tmp_path: Path) -> None:
    original = _link_graph()
    reloaded = load(save(original, tmp_path / "link.maiman"))

    assert [c.label for c in reloaded.components] == [c.label for c in original.components]
    assert reloaded.edges.keys() == original.edges.keys()
    assert reloaded.ctx == original.ctx


def test_structural_config_round_trips(tmp_path: Path) -> None:
    """A combiner's port count is not a parameter — it changes the shape of the
    component — so it is stored separately and must survive the trip."""
    ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=4, sequence_length=16)
    g = Graph(ctx)
    for i in range(3):
        g.add(CWLaser(wavelength=1550.0 + i, label=f"ch{i}"))
    mux = g.add(Combiner(3, label="mux"))
    meter = g.add(PowerMeter(label="meter"))
    for i in range(3):
        g.connect(g.components[i], mux[f"in{i}"])
    g.connect(mux, meter)

    reloaded = load(save(g, tmp_path / "wdm.maiman"))
    restored = next(c for c in reloaded.components if isinstance(c, Combiner))

    assert restored.num_inputs == 3
    assert set(restored.inputs) == {"in0", "in1", "in2"}
    assert len(reloaded.run()[reloaded.components[-1]].bands) == 3


def test_the_file_is_readable_json(tmp_path: Path) -> None:
    path = save(_link_graph(), tmp_path / "link.maiman")
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["schema_version"] == SCHEMA_VERSION
    assert "maiman_version" in data
    assert data["context"]["bit_rate"] == 10e9
    assert {node["id"] for node in data["nodes"]} == {
        "prbs",
        "driver",
        "laser",
        "mzm",
        "fiber",
        "pin",
        "lpf",
        "ber",
    }
    assert {"from": ["mzm", "out"], "to": ["fiber", "in"]} in data["edges"]


def test_only_explicitly_set_parameters_are_stored() -> None:
    """A file records the choices its author made, not the defaults they
    accepted. That keeps diffs about the physics."""
    ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=4, sequence_length=16)
    g = Graph(ctx)
    laser = g.add(CWLaser(power=3.0, label="laser"))  # wavelength/linewidth left at default
    meter = g.add(PowerMeter(label="meter"))
    g.chain(laser, meter)

    node = next(n for n in graph_to_dict(g)["nodes"] if n["id"] == "laser")
    assert node["params"] == {"power": 3.0}


def test_ui_data_is_separate_from_the_physics(tmp_path: Path) -> None:
    """Node positions must not appear anywhere a physics diff would show them,
    and a project without them must still run."""
    g = _link_graph()
    positions = {"laser": {"x": 100.0, "y": 200.0}, "fiber": {"x": 300.0, "y": 200.0}}
    path = save(g, tmp_path / "link.maiman", ui=positions)
    data = json.loads(path.read_text(encoding="utf-8"))

    assert ui_from_dict(data) == positions
    for node in data["nodes"]:
        assert "x" not in node.get("params", {})

    # Strip the UI section entirely: the project still loads and still runs.
    for node in data["nodes"]:
        node.pop("ui", None)
    stripped = tmp_path / "headless.maiman"
    stripped.write_text(json.dumps(data), encoding="utf-8")

    reloaded = load(stripped)
    analyzer = next(c for c in reloaded.components if isinstance(c, BERAnalyzer))
    assert reloaded.run()[analyzer].q_factor > 0


# --------------------------------------------------------------------------
# Rejecting broken files, by name
# --------------------------------------------------------------------------


def test_a_file_without_a_schema_version_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.maiman"
    path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    with pytest.raises(ProjectError, match="no schema_version"):
        load(path)


def test_a_future_schema_version_is_rejected(tmp_path: Path) -> None:
    """Silently reading a newer file would be worse than refusing: the fields it
    means differently would be interpreted with today's meanings."""
    path = tmp_path / "future.maiman"
    path.write_text(
        json.dumps({"schema_version": SCHEMA_VERSION + 1, "context": {}, "nodes": []}),
        encoding="utf-8",
    )
    with pytest.raises(ProjectError, match="schema version"):
        load(path)


def test_malformed_json_is_reported_as_such(tmp_path: Path) -> None:
    path = tmp_path / "broken.maiman"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProjectError, match="not valid JSON"):
        load(path)


def test_an_unknown_component_type_is_reported_by_name(tmp_path: Path) -> None:
    path = tmp_path / "plugin.maiman"
    path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "context": {
                    "bit_rate": 10e9,
                    "samples_per_symbol": 4,
                    "sequence_length": 16,
                    "seed": 0,
                    "precision": "single",
                },
                "nodes": [{"id": "x", "type": "QuantumFluxLaser", "params": {}}],
                "edges": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UnknownComponentError, match="QuantumFluxLaser"):
        load(path)


def test_an_edge_to_a_missing_node_is_rejected(tmp_path: Path) -> None:
    data = graph_to_dict(_link_graph())
    data["edges"].append({"from": ["ghost", "out"], "to": ["fiber", "in"]})
    path = tmp_path / "dangling.maiman"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ProjectError, match="unknown node 'ghost'"):
        load(path)


def test_an_out_of_range_parameter_is_caught_on_load(tmp_path: Path) -> None:
    """Validation is not skipped just because the values came from a file."""
    data = graph_to_dict(_link_graph())
    next(n for n in data["nodes"] if n["id"] == "laser")["params"]["wavelength"] = 50.0
    path = tmp_path / "invalid.maiman"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ProjectError, match="below the minimum"):
        load(path)


def test_port_type_checking_still_applies_on_load(tmp_path: Path) -> None:
    data = graph_to_dict(_link_graph())
    data["edges"] = [{"from": ["prbs", "out"], "to": ["fiber", "in"]}]
    path = tmp_path / "mistyped.maiman"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ProjectError, match="port types differ"):
        load(path)


def test_a_parameter_may_declare_a_set_instead_of_a_range() -> None:
    """Some parameters are legal at a handful of values and nowhere between.

    A PRBS order is 7, 9, 11, 15, 23 or 31 — the polynomials the tap table
    holds. Declaring that as ``min=7, max=31`` said something false, and the
    editor believed it: the field read "range 7 … 31" and accepted 12, which
    only the engine knew was not a polynomial.
    """
    with pytest.raises(ValueError, match="is not one of 7, 9, 11, 15, 23, 31"):
        PRBSGenerator(order=12.0)
    assert PRBSGenerator(order=15.0).order == 15.0


def test_the_choices_come_from_the_table_that_decides_them() -> None:
    """Not restated. A second list is a list that goes stale."""
    generated = manifests()
    assert generated["PRBSGenerator"]["parameters"]["order"]["choices"] == [
        float(n) for n in sorted(PRBS_TAPS)
    ]
    assert generated["QAMMapper"]["parameters"]["bits_per_symbol"]["choices"] == list(QAM_FORMATS)


def test_every_declared_choice_actually_works() -> None:
    """The strongest form of the claim: each offered value builds a constellation.

    A list the interface offers is a promise. This runs it — an odd order above
    1 is a cross constellation nobody has implemented, so if one ever appeared
    in QAM_FORMATS the promise would be broken at the click and not before.
    """
    for bits in QAM_FORMATS:
        points = qam_constellation(int(bits))
        assert points.shape == (1 << int(bits),)


def test_a_default_outside_its_own_choices_is_refused() -> None:
    """A parameter that starts at a value it will not accept is a trap."""
    with pytest.raises(ValueError, match="not one of the declared choices"):
        Param(3.0, choices=(1.0, 2.0, 4.0))


def test_settings_that_disagree_are_caught_before_anything_runs() -> None:
    """Two parameters, each legal alone, that cannot both hold.

    Differential encoding relabels the alphabet by quadrant, and BPSK has no
    quadrants. Neither a range nor a set of choices on either parameter can see
    that, so the component says it itself — and says it during validation, so
    the run is refused rather than abandoned partway through.
    """
    from maiman.components import QAMMapper

    ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=4, sequence_length=32, seed=1)
    graph = Graph(ctx)
    prbs = graph.add(PRBSGenerator(order=7.0, bits_per_symbol=1.0, label="prbs"))
    graph.connect(
        prbs, graph.add(QAMMapper(bits_per_symbol=1.0, differential=True, label="map"))["in"]
    )

    with pytest.raises(ValueError, match="no quadrants"):
        graph.run()

    # Turning it off is the fix the message names, and it then runs.
    graph.run(overrides={("map", "differential"): False})


def test_validation_happens_before_the_first_block_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not merely before the offending block: before any of them.

    A settings problem found halfway through a run has already spent the work,
    and reports itself further from its cause than it needs to.

    Patched rather than subclassed. Defining a Component subclass registers it
    — that is how plugins work — so a throwaway one in a test stays in the
    registry for every test after it, and the palette check downstream then
    sees a component that exists nowhere else. It did.
    """
    from maiman.components import QAMMapper

    ran: list[str] = []
    original = PRBSGenerator.run

    def watched(self: PRBSGenerator, ctx: object, inputs: object) -> object:
        ran.append(self.label)
        return original(self, ctx, inputs)  # type: ignore[arg-type]

    monkeypatch.setattr(PRBSGenerator, "run", watched)

    ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=4, sequence_length=32, seed=1)
    graph = Graph(ctx)
    prbs = graph.add(PRBSGenerator(order=7.0, bits_per_symbol=1.0, label="prbs"))
    graph.connect(
        prbs, graph.add(QAMMapper(bits_per_symbol=1.0, differential=True, label="map"))["in"]
    )

    with pytest.raises(ValueError, match="no quadrants"):
        graph.run()
    assert ran == [], "a block ran before the settings were checked"


def test_a_project_carrying_a_retired_parameter_still_opens() -> None:
    """Refusing it would punish somebody for a decision made in this repository.

    ``DirectionalCoupler`` used to inherit five waveguide parameters and not one
    of them changed its matrix. Taking them off is the right call — an inspector
    knob that moves nothing is the one thing the interface is not allowed to
    show — but a project saved before the change carries them, and it describes
    the same link either way. That is what makes dropping them safe, and it is
    *only* safe because a retired parameter is one that had stopped meaning
    anything.
    """
    document = {
        "schema_version": SCHEMA_VERSION,
        "context": {"bit_rate": 1e10, "samples_per_symbol": 8, "sequence_length": 64},
        "nodes": [
            {
                "id": "dc",
                "type": "DirectionalCoupler",
                "params": {
                    "coupling": 0.3,
                    "insertion_loss": 0.2,
                    "n_eff": 2.44,
                    "n_group": 4.2,
                    "propagation_loss": 2.0,
                    "dispersion": 0.0,
                    "reference_wavelength": 1550.0,
                },
            }
        ],
        "edges": [],
    }
    graph = graph_from_dict(document)
    coupler = graph.components[0]
    assert isinstance(coupler, DirectionalCoupler)
    # The live parameters survive; the retired ones are gone, not defaulted onto
    # some attribute nobody reads.
    assert coupler.coupling == pytest.approx(0.3)
    assert coupler.insertion_loss == pytest.approx(0.2)
    assert set(type(coupler).param_specs()) == {"coupling", "insertion_loss"}


def test_a_parameter_that_was_never_declared_is_still_refused() -> None:
    """Retirement is a named list, not an amnesty on typos.

    A misspelled parameter has to keep failing loudly, or the mechanism that
    keeps old projects opening becomes the mechanism that hides new mistakes.
    """
    document = {
        "schema_version": SCHEMA_VERSION,
        "context": {"bit_rate": 1e10, "samples_per_symbol": 8, "sequence_length": 64},
        "nodes": [{"id": "dc", "type": "DirectionalCoupler", "params": {"couplng": 0.3}}],
        "edges": [],
    }
    with pytest.raises(ProjectError, match="couplng"):
        graph_from_dict(document)


def test_the_coupler_kept_only_the_parameters_that_move_it() -> None:
    """Measured, not asserted: build two and compare their matrices.

    This is the check that caught the problem in the first place, and it is the
    one that would catch the same thing happening to another block.
    """
    import numpy as np

    grid = np.array([193.4e12])
    default = DirectionalCoupler()
    for name in DirectionalCoupler.param_specs():
        # Set through _values rather than the constructor: the point is to nudge
        # whatever the class declares today, without naming any of them here.
        nudged = DirectionalCoupler()
        nudged._values = {**nudged._values, name: 0.25}
        same = np.allclose(default._matrix_factory()(grid).s, nudged._matrix_factory()(grid).s)
        assert not same, f"{name} does not change the coupler's matrix; it should not be declared"


# --------------------------------------------------------------------------
# The projects the studio ships
# --------------------------------------------------------------------------

#: Every `.maiman` file in examples/. Discovered rather than listed, so a new
#: one is covered the moment it is written instead of when somebody remembers
#: to add it here.
SHIPPED_PROJECTS = sorted(
    (Path(__file__).resolve().parent.parent / "examples" / "maiman").glob("*.maiman")
)


def test_there_are_projects_to_ship() -> None:
    """Guards the guard: a glob that matches nothing passes every test below."""
    assert len(SHIPPED_PROJECTS) >= 4, [p.name for p in SHIPPED_PROJECTS]


@pytest.mark.parametrize("path", SHIPPED_PROJECTS, ids=lambda p: p.name)
def test_every_shipped_project_still_opens_and_runs(path: Path) -> None:
    """These are the first thing a new user opens, and nothing checked them.

    A shipped project is a JSON document naming components and parameters. Rename
    a component, retire a parameter, change a port — and the file silently stops
    loading, in the File menu, for someone who has just installed the package and
    has no way to tell whether it is their fault.

    Running it as well as loading it, because a graph that builds and then raises
    on the first sample is no better from the outside.
    """
    graph = load(path)
    assert graph.components, f"{path.name} loaded with no components"
    results = graph.run()
    assert results, f"{path.name} ran and produced nothing"


@pytest.mark.parametrize("path", SHIPPED_PROJECTS, ids=lambda p: p.name)
def test_every_shipped_project_carries_its_layout(path: Path) -> None:
    """Otherwise it opens as a pile of blocks in the top-left corner.

    Layout is the one thing the engine has no opinion about, so it lives in the
    document. A project saved without it still runs, which is exactly why this
    needs asserting separately from the test above.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    positions = ui_from_dict(document)
    node_ids = {node["id"] for node in document["nodes"]}
    assert set(positions) == node_ids, (
        f"{path.name}: positions without a block "
        f"{sorted(set(positions) - node_ids)}, blocks with no position "
        f"{sorted(node_ids - set(positions))}"
    )


# --------------------------------------------------------------------------
# Teaching material: a lesson and marks on the canvas
# --------------------------------------------------------------------------

LESSON = {"title": "A lesson", "body": "Loss is $P(L) = P(0)\\,10^{-\\alpha L/10}$."}
MARKS = [
    {"id": "a1", "kind": "note", "x": 10.0, "y": 20.0, "w": 200.0, "h": 90.0, "text": "hi"},
    {"id": "a2", "kind": "arrow", "x1": 0.0, "y1": 0.0, "x2": 50.0, "y2": 10.0, "text": ""},
]


def test_a_project_without_teaching_material_is_written_as_before() -> None:
    """Absent sections are absent, not empty, so old files and new ones diff clean."""
    document = graph_to_dict(_link_graph())
    assert "notes" not in document
    assert "annotations" not in document


def test_notes_and_annotations_survive_a_save(tmp_path: Path) -> None:
    path = save(_link_graph(), tmp_path / "taught.maiman", notes=LESSON, annotations=MARKS)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["notes"] == LESSON
    assert document["annotations"] == MARKS


def test_the_engine_ignores_teaching_material() -> None:
    """A lesson changes what a reader sees, never what the link computes."""
    plain = graph_to_dict(_link_graph())
    taught = graph_to_dict(_link_graph(), notes=LESSON, annotations=MARKS)
    assert {k: v for k, v in taught.items() if k not in ("notes", "annotations")} == plain
    graph = graph_from_dict(taught)
    assert graph.run()


@pytest.mark.parametrize("path", SHIPPED_PROJECTS, ids=lambda p: p.name)
def test_a_lesson_names_only_blocks_its_project_has(path: Path) -> None:
    """`[[label]]` in a lesson is a link to a block; a dangling one goes nowhere."""
    document = json.loads(path.read_text(encoding="utf-8"))
    labels = {node["id"] for node in document["nodes"]}
    texts = [document.get("notes", {}).get("body", "")]
    texts += [mark.get("text", "") for mark in document.get("annotations", [])]
    named = {ref for text in texts for ref in re.findall(r"\[\[([A-Za-z0-9_\-]+)\]\]", text)}
    # `[[run]]` is a lesson action, not a block (the studio's test checks the actions).
    named -= {"run"}
    assert named <= labels, f"{path.name} names {sorted(named - labels)}, which it does not have"


# --------------------------------------------------------------------------
# Export as Python
# --------------------------------------------------------------------------


def test_an_exported_script_runs_and_reproduces_the_run(capsys: pytest.CaptureFixture[str]) -> None:
    """The script is the same graph on the same engine, so it prints the same numbers."""
    from maiman.encoding import encode, scalars
    from maiman.project import to_python
    from maiman.server import run_project

    path = Path(__file__).resolve().parent.parent / "examples" / "maiman" / "ook_link.maiman"
    document = json.loads(path.read_text(encoding="utf-8"))
    source = to_python(document)
    compile(source, "ook_link.py", "exec")
    assert "link.connect(" in source and "results = link.run()" in source

    namespace: dict[str, object] = {"__name__": "exported"}
    exec(source, namespace)
    printed = capsys.readouterr().out
    assert "ber.out" in printed

    served = run_project(document)["results"]
    results = namespace["results"]
    for (label, port), signal in results.items():  # type: ignore[attr-defined]
        if label not in served or port not in served[label]:
            continue
        mine, theirs = scalars(encode(signal)), scalars(served[label][port])
        for key, value in theirs.items():
            if isinstance(value, float):
                assert mine[key] == pytest.approx(value, rel=1e-9, abs=1e-12), (
                    f"{label}.{port}.{key}"
                )
            else:
                assert mine[key] == value, f"{label}.{port}.{key}"


def test_an_exported_script_names_every_block_safely() -> None:
    """Labels become identifiers: digits, keywords and collisions are all handled."""
    from maiman.project import to_python

    document = {
        "schema_version": 1,
        "context": {"bit_rate": 1e9, "samples_per_symbol": 4, "sequence_length": 64, "seed": 1},
        "nodes": [
            {"id": "3db", "type": "CWLaser", "params": {"power": 1.5}},
            {"id": "class", "type": "PowerMeter", "params": {}},
            {"id": "link", "type": "PowerMeter", "params": {}},
        ],
        "edges": [{"from": ["3db", "out"], "to": ["class", "in"]}],
    }
    source = to_python(document)
    assert "n_3db = link.add(CWLaser(label='3db', power=1.5))" in source
    assert "class_ = link.add(PowerMeter(label='class'))" in source
    assert "link_2 = link.add(PowerMeter(label='link'))" in source
    compile(source, "named.py", "exec")


def test_the_command_line_writes_the_script(tmp_path: Path) -> None:
    from maiman.cli import main

    source = Path(__file__).resolve().parent.parent / "examples" / "maiman" / "ook_link.maiman"
    out = tmp_path / "ook.py"
    assert main(["export-python", str(source), "-o", str(out)]) == 0
    assert "results = link.run()" in out.read_text(encoding="utf-8")
    assert main(["export-python", str(tmp_path / "missing.maiman")]) == 1


# --------------------------------------------------------------------------
# Subcircuits
# --------------------------------------------------------------------------


def _ook_link() -> dict:
    path = Path(__file__).resolve().parent.parent / "examples" / "maiman" / "ook_link.maiman"
    return json.loads(path.read_text(encoding="utf-8"))


def _grouped(document: dict, inside: set[str], sub_id: str = "receiver") -> dict:
    """``document`` with the blocks ``inside`` grouped into one subcircuit, by hand."""
    nodes = [n for n in document["nodes"] if n["id"] not in inside]
    inner = [n for n in document["nodes"] if n["id"] in inside]
    edges, inner_edges = [], []
    inputs: dict[str, list[str]] = {}
    outputs: dict[str, list[str]] = {}
    for edge in document["edges"]:
        src, dst = edge["from"], edge["to"]
        if src[0] in inside and dst[0] in inside:
            inner_edges.append(edge)
            continue
        if dst[0] in inside:
            name = f"{dst[0]}.{dst[1]}"
            inputs[name] = list(dst)
            dst = [sub_id, name]
        if src[0] in inside:
            name = f"{src[0]}.{src[1]}"
            outputs[name] = list(src)
            src = [sub_id, name]
        edges.append({"from": src, "to": dst})
    nodes.append(
        {
            "id": sub_id,
            "type": "Subcircuit",
            "subgraph": {"nodes": inner, "edges": inner_edges},
            "ports": {"inputs": inputs, "outputs": outputs},
            "ui": {"x": 400, "y": 200},
        }
    )
    return {**document, "nodes": nodes, "edges": edges}


def test_a_subcircuit_runs_as_its_flat_graph() -> None:
    """Grouping is a drawing: the same blocks, the same labels, the same noise, the same numbers."""
    from maiman.server import run_project

    flat = _ook_link()
    grouped = _grouped(flat, {"fiber", "pin", "lpf"})
    assert [n["id"] for n in grouped["nodes"]][-1] == "receiver"
    assert run_project(grouped)["results"] == run_project(flat)["results"]


def test_subcircuits_nest() -> None:
    from maiman.server import run_project

    flat = _ook_link()
    once = _grouped(flat, {"pin", "lpf"}, "front_end")
    twice = _grouped(once, {"fiber", "front_end"}, "receiver")
    assert run_project(twice)["results"] == run_project(flat)["results"]


def test_a_subcircuit_round_trips_through_save_and_load(tmp_path: Path) -> None:
    """The file keeps the group as drawn; loading it runs the flat graph."""
    from maiman.project import flatten_subcircuits

    grouped = _grouped(_ook_link(), {"fiber", "pin", "lpf"})
    path = tmp_path / "grouped.maiman"
    path.write_text(json.dumps(grouped, indent=2), encoding="utf-8")
    again = json.loads(path.read_text(encoding="utf-8"))
    assert again == grouped
    graph = load(path)
    assert {c.label for c in graph.components} == {n["id"] for n in _ook_link()["nodes"]}
    flat = flatten_subcircuits(again)
    assert sorted(map(json.dumps, flat["edges"])) == sorted(map(json.dumps, _ook_link()["edges"]))
    plain = _ook_link()
    assert flatten_subcircuits(plain) is plain


def test_a_subcircuit_that_does_not_add_up_is_refused() -> None:
    """A clash of labels, a port that names nothing, and a wire to no port are each named."""
    from maiman.project import ProjectError, flatten_subcircuits

    grouped = _grouped(_ook_link(), {"fiber", "pin", "lpf"})
    clash = json.loads(json.dumps(grouped))
    clash["nodes"][0]["id"] = "pin"
    with pytest.raises(ProjectError, match="labelled 'pin'"):
        flatten_subcircuits(clash)

    stray = json.loads(json.dumps(grouped))
    stray["nodes"][-1]["ports"]["inputs"]["fiber.in"] = ["nowhere", "in"]
    with pytest.raises(ProjectError, match="not inside it"):
        flatten_subcircuits(stray)

    unknown = json.loads(json.dumps(grouped))
    for edge in unknown["edges"]:
        if edge["to"][0] == "receiver":
            edge["to"] = ["receiver", "no_such_port"]
    with pytest.raises(ProjectError, match="no port 'no_such_port'"):
        flatten_subcircuits(unknown)


def test_a_grouped_project_exports_the_flat_script() -> None:
    from maiman.project import to_python

    grouped = _grouped(_ook_link(), {"fiber", "pin", "lpf"})
    source = to_python(grouped)
    assert "Subcircuit" not in source
    flat = to_python(_ook_link())
    lines = sorted(source.splitlines())
    assert lines == sorted(flat.splitlines())
    compile(source, "grouped.py", "exec")
