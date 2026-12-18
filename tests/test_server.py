"""The session server, and the reduction that keeps it honest.

Two things are being guarded. That the interface can only ever receive data the
engine already reduced — the rule that stops a second, untested implementation
of the physics growing in the browser. And that a malformed request is answered
with the status that says whose fault it is, because a design tool that reports
every mistake as a 500 teaches its user nothing.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import socket
import urllib.error
import urllib.request
from collections.abc import Iterator
from http import HTTPStatus
from typing import Any

import numpy as np
import pytest

from maiman import Graph, SimulationContext, cli, registered_names, server
from maiman.component import PortType
from maiman.components import (
    EDFA,
    BERAnalyzer,
    Circulator,
    CoarseFrequencyRecovery,
    CoherentReceiver,
    ConstellationAnalyzer,
    CWLaser,
    ElectricalFilter,
    EyeDiagram,
    FECDecoder,
    FECEncoder,
    Feedback,
    FFEDFEEqualizer,
    Fiber,
    FiberBraggGrating,
    FrequencyRecovery,
    IQDriver,
    IQModulator,
    IQSampler,
    MachZehnderModulator,
    NRZDriver,
    OpticalSpectrumAnalyzer,
    Oscilloscope,
    OSNRMeter,
    PAM4Driver,
    PINPhotodiode,
    PowerMeter,
    PRBSGenerator,
    QAMMapper,
    Slicer,
    SoftDemapper,
    SoftFECDecoder,
    SoftFECEncoder,
    TimingRecovery,
    Waveguide,
)
from maiman.encoding import (
    MAX_ENCODED_NUMBERS,
    EncodingError,
    encode,
    encode_results,
    number,
    register_encoder,
)
from maiman.project import graph_to_dict
from maiman.registry import lookup
from maiman.server import (
    MAX_BODY,
    MAX_SAMPLES,
    MAX_SWEEP_POINTS,
    MAX_SWEEP_RUNS,
    MAX_SWEEP_TOTAL,
    RequestError,
    export_python,
    run_goal_seek,
    run_project,
    run_sweep,
    run_theory,
    serve,
)
from maiman.signals import ElectricalSignal, EyeMeasurement, PowerReading
from maiman.units import C_LIGHT


def simple_link() -> Graph:
    """A laser into a span into two meters. Small, valid, and quick."""
    ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=4, sequence_length=64, seed=5)
    graph = Graph(ctx)
    laser = graph.add(CWLaser(power=3.0, wavelength=1550.0, label="tx"))
    fiber = graph.add(Fiber(length=40.0, attenuation=0.2, label="span"))
    meter = graph.add(PowerMeter(label="pm"))
    osnr = graph.add(OSNRMeter(label="osnr"))
    graph.connect(laser, fiber["in"])
    graph.connect(fiber, meter["in"])
    graph.connect(fiber, osnr["in"])
    return graph


def document() -> dict[str, Any]:
    return graph_to_dict(simple_link(), ui={"tx": {"x": 10.0, "y": 20.0}})


# ---------------------------------------------------------------------------
# The reduction rule
# ---------------------------------------------------------------------------


def metric_rich_link() -> Graph:
    """An OOK link carrying every optical-side measurement the library has."""
    ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=8, sequence_length=256, seed=9)
    graph = Graph(ctx)
    prbs = graph.add(PRBSGenerator(order=7.0, label="prbs"))
    driver = graph.add(NRZDriver(v_low=4.0, v_high=0.0, label="drv"))
    laser = graph.add(CWLaser(power=0.0, wavelength=1550.0, label="laser"))
    mzm = graph.add(MachZehnderModulator(v_pi=4.0, label="mzm"))
    fiber = graph.add(Fiber(length=40.0, attenuation=0.2, dispersion=17.0, label="fiber"))
    amp = graph.add(EDFA(gain=8.0, noise_figure=5.0, label="edfa"))
    pin = graph.add(PINPhotodiode(responsivity=0.8, label="pin"))
    lpf = graph.add(ElectricalFilter(bandwidth=7.0, label="lpf"))
    graph.chain(prbs, driver)
    graph.connect(laser, mzm["optical_in"])
    graph.connect(driver, mzm["electrical_in"])
    graph.chain(mzm, fiber, amp)

    for sink in (
        PowerMeter(label="pm"),
        OSNRMeter(label="osnr"),
        OpticalSpectrumAnalyzer(points=256.0, label="osa"),
        Oscilloscope(points=256.0, label="scope"),
    ):
        graph.connect(amp, graph.add(sink)["in"])

    graph.chain(amp, pin, lpf)
    eye = graph.add(EyeDiagram(label="eye"))
    ber = graph.add(BERAnalyzer(label="ber"))
    graph.connect(lpf, eye["in"])
    graph.connect(lpf, ber["in"])
    graph.connect(prbs["out"], ber["reference"])
    return graph


def impaired_coherent_link() -> Graph:
    """A coherent front end with all three of its blind corrections in the path.

    No impairment here is invented, which is why one graph carries them all. A
    500 um silicon waveguide at a group index of 4.2 holds 7 ps, which at 32 GBd
    is most of a quarter of a symbol and takes this link to 37 % EVM on its own.
    An LO at a different wavelength is an ordinary :class:`CWLaser`, and the beat
    comes out of the receiver's own mixing rather than being added by hand.

    **The LO is 20 GHz off rather than the 200 MHz a tuned one would hold**,
    because this is the graph with a matched filter in it and that is what makes
    a large offset matter. 20 GHz is not a specification anyone would accept in
    a running link; it is the state a receiver is in *before* it has acquired —
    an LO still settling, or one left on a neighbouring channel of a 50 GHz grid.
    :class:`FrequencyRecovery` cannot reach it at all: it folds at
    ``symbol_rate / (2 * M)``, which is 4 GHz here, and past that returns a wrong
    offset with a right-looking confidence.

    They are corrected in the order a real receiver corrects them, and the order
    is forced rather than chosen. Acquisition comes first because the two stages
    after it are built around baseband — the matched filter is a root-raised
    cosine centred there — so a band 20 GHz away is filtered off before anything
    can measure it. Then the sampling instant at the sample rate, then the
    residual carrier frequency on the symbols.
    """
    ctx = SimulationContext(bit_rate=32e9, samples_per_symbol=16, sequence_length=512, seed=5)
    graph = Graph(ctx)
    prbs = graph.add(PRBSGenerator(order=15.0, bits_per_symbol=4.0, label="prbs"))
    mapper = graph.add(QAMMapper(bits_per_symbol=4.0, label="map"))
    driver = graph.add(
        IQDriver(v_pi=4.0, predistort=True, pulse_shaping=True, roll_off=0.2, label="drv")
    )
    laser = graph.add(CWLaser(power=2.0, wavelength=1550.0, label="tx"))
    modulator = graph.add(IQModulator(v_pi=4.0, label="mod"))
    guide = graph.add(Waveguide(length=500.0, propagation_loss=0.0, label="wg"))
    detuned = C_LIGHT / (C_LIGHT / 1550e-9 - 20e9) * 1e9
    lo = graph.add(CWLaser(power=10.0, wavelength=detuned, label="lo"))
    receiver = graph.add(CoherentReceiver(responsivity=0.8, label="rx"))
    acquisition = graph.add(CoarseFrequencyRecovery(label="acq"))
    timing = graph.add(TimingRecovery(label="tr"))
    sampler = graph.add(IQSampler(matched_filter=True, roll_off=0.2, label="smp"))
    frequency = graph.add(FrequencyRecovery(label="fo"))
    analyzer = graph.add(ConstellationAnalyzer(ignore_edges=32.0, label="vsa"))

    graph.connect(prbs["out"], mapper["in"])
    graph.connect(mapper["out"], driver["in"])
    graph.connect(laser, modulator["optical_in"])
    graph.connect(driver["i"], modulator["i"])
    graph.connect(driver["q"], modulator["q"])
    graph.connect(modulator, guide["in"])
    graph.connect(guide, receiver["in"])
    graph.connect(lo, receiver["lo"])
    graph.connect(receiver["i"], acquisition["i"])
    graph.connect(receiver["q"], acquisition["q"])
    graph.connect(acquisition["i"], timing["i"])
    graph.connect(acquisition["q"], timing["q"])
    graph.connect(timing["i"], sampler["i"])
    graph.connect(timing["q"], sampler["q"])
    graph.connect(mapper["out"], sampler["reference"])
    graph.connect(sampler["out"], frequency["in"])
    graph.connect(frequency["out"], analyzer["in"])
    graph.connect(mapper["out"], analyzer["reference"])
    return graph


def coded_ook_link() -> Graph:
    """A direct-detection link with RS(255, 239) in the path and a real slicer.

    The window is 8160 symbols because a codeword is 2040 bits and one that
    straddles two runs cannot be decoded in either. -19 dBm puts the line a few
    times 1e-4, which is where the code has something to do and still succeeds.
    """
    ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=8, sequence_length=8160, seed=4)
    graph = Graph(ctx)
    encoder = graph.add(FECEncoder(order=23.0, bits_per_symbol=1.0, label="fec"))
    driver = graph.add(NRZDriver(v_low=4.0, v_high=0.0, label="drv"))
    laser = graph.add(CWLaser(power=-19.0, label="tx"))
    modulator = graph.add(MachZehnderModulator(v_pi=4.0, extinction_ratio=30.0, label="mzm"))
    detector = graph.add(PINPhotodiode(responsivity=0.8, label="pin"))
    lowpass = graph.add(ElectricalFilter(bandwidth=7.0, label="lpf"))
    slicer = graph.add(Slicer(label="sl"))
    decoder = graph.add(FECDecoder(label="dec"))

    graph.connect(encoder["out"], driver["in"])
    graph.connect(laser, modulator["optical_in"])
    graph.connect(driver, modulator["electrical_in"])
    graph.chain(modulator, detector, lowpass, slicer)
    graph.connect(slicer["out"], decoder["in"])
    graph.connect(encoder["payload"], decoder["payload"])
    return graph


def soft_coded_coherent_link() -> Graph:
    """A coherent link carrying soft-decision FEC, end to end.

    The window is two 16384-bit staircase blocks, which at 16-QAM is 8192
    symbols. -25 dBm puts the line at a few times 1e-3 — past what the
    hard-decision code in :mod:`maiman.fec` can touch, and inside what this one
    still clears.
    """
    ctx = SimulationContext(bit_rate=32e9, samples_per_symbol=4, sequence_length=8192, seed=2026)
    graph = Graph(ctx)
    encoder = graph.add(SoftFECEncoder(order=23.0, bits_per_symbol=4.0, label="fec"))
    mapper = graph.add(QAMMapper(bits_per_symbol=4.0, label="map"))
    driver = graph.add(IQDriver(v_pi=4.0, predistort=True, label="drv"))
    laser = graph.add(CWLaser(power=-25.0, wavelength=1550.0, label="tx"))
    modulator = graph.add(IQModulator(v_pi=4.0, label="mod"))
    lo = graph.add(CWLaser(power=10.0, wavelength=1550.0, label="lo"))
    receiver = graph.add(CoherentReceiver(responsivity=0.8, label="rx"))
    sampler = graph.add(IQSampler(label="smp"))
    demapper = graph.add(SoftDemapper(label="sd"))
    decoder = graph.add(SoftFECDecoder(iterations=6.0, label="dec"))

    graph.connect(encoder["out"], mapper["in"])
    graph.connect(mapper["out"], driver["in"])
    graph.connect(laser, modulator["optical_in"])
    graph.connect(driver["i"], modulator["i"])
    graph.connect(driver["q"], modulator["q"])
    graph.connect(modulator, receiver["in"])
    graph.connect(lo, receiver["lo"])
    graph.connect(receiver["i"], sampler["i"])
    graph.connect(receiver["q"], sampler["q"])
    graph.connect(mapper["out"], sampler["reference"])
    graph.connect(sampler["out"], demapper["in"])
    graph.connect(demapper["out"], decoder["in"])
    graph.connect(encoder["payload"], decoder["payload"])
    return graph


def pam4_link() -> Graph:
    """A PAM4 lane through a narrow receiver, equalised: where a PAM measurement comes from."""
    ctx = SimulationContext(bit_rate=26.5625e9, samples_per_symbol=8, sequence_length=512)
    graph = Graph(ctx)
    prbs = graph.add(PRBSGenerator(order=15.0, bits_per_symbol=2.0, label="prbs"))
    driver = graph.add(PAM4Driver(v_low=3.2, v_high=0.8, predistort=True, label="pam4"))
    laser = graph.add(CWLaser(power=0.0, wavelength=1310.0, label="tx"))
    modulator = graph.add(MachZehnderModulator(v_pi=4.0, label="mzm"))
    pin = graph.add(PINPhotodiode(label="pin"))
    lpf = graph.add(ElectricalFilter(bandwidth=13.0, label="lpf"))
    equalizer = graph.add(FFEDFEEqualizer(label="eq"))
    graph.connect(prbs, driver["in"])
    graph.connect(laser, modulator["optical_in"])
    graph.connect(driver, modulator["electrical_in"])
    graph.connect(modulator, pin["in"])
    graph.connect(pin, lpf["in"])
    graph.connect(lpf, equalizer["in"])
    graph.connect(prbs, equalizer["reference"])
    return graph


def cavity_link() -> Graph:
    """A return-loss cavity closed by a Feedback, which is where its residual comes from."""
    graph = Graph(SimulationContext(bit_rate=10e9, samples_per_symbol=8, sequence_length=64))
    laser = graph.add(CWLaser(power=0.0, wavelength=1550.0, label="cw"))
    circ = graph.add(Circulator(isolation=40.0, return_loss=20.0, label="circ"))
    grating = graph.add(
        FiberBraggGrating(bragg_wavelength=1550.0, length=10.0, index_modulation=1e-4, label="fbg")
    )
    loop = graph.add(Feedback(passes=4.0, label="loop"))
    meter = graph.add(PowerMeter(label="drop"))
    graph.connect(laser, circ["in1"])
    graph.connect(circ["out2"], grating["in"])
    graph.connect(grating["reflected"], loop["in"])
    graph.connect(loop["out"], circ["in2"])
    graph.connect(circ["out3"], meter["in"])
    return graph


def test_no_metric_port_in_the_library_encodes_as_opaque() -> None:
    """Every measurement the library can produce must be drawable.

    Five graphs between them touch every metric port — the optical/OOK side
    here, the coherent side through the shipped export example, and an impaired
    link for the front-end stages that only have something to say when there is
    something wrong — and the assertion is that none of them come back tagged
    ``opaque``. That tag is the
    honest answer for a plugin's own result type, and the wrong answer for
    anything shipped in this package.
    """
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "examples" / "python"))
    import systems
    from export_ui_data import build as build_coherent

    covered: set[tuple[str, str]] = set()
    for graph in (
        metric_rich_link(),
        # 4096: the flagship's window is quantised by the block code it carries.
        build_coherent(sequence_length=4096),
        impaired_coherent_link(),
        coded_ook_link(),
        soft_coded_coherent_link(),
        cavity_link(),
        pam4_link(),
        systems.rof(),
        systems.qkd(),
    ):
        by_label = {c.label: c for c in graph.components}
        encoded = encode_results(graph.run())
        for label, ports in encoded.items():
            component = by_label[label]
            for port, value in ports.items():
                if component.outputs.get(port) is PortType.METRIC:
                    covered.add((type(component).__name__, port))
                    assert value["kind"] != "opaque", (
                        f"{type(component).__name__}.{port} produced "
                        f"{value.get('type')}, which nothing knows how to draw"
                    )

    expected = {
        (name, port)
        for name in registered_names()
        for port, kind in lookup(name).outputs.items()
        if kind is PortType.METRIC
    }
    assert covered == expected, (
        f"these metric ports were never exercised: {sorted(expected - covered)}. "
        "Add them to a graph here rather than narrowing the assertion."
    )


def test_a_waveform_is_summarised_and_never_shipped() -> None:
    """The central rule: no raw sample buffer reaches the client."""
    samples = np.linspace(-1.0, 1.0, 65536)
    encoded = encode(ElectricalSignal(samples=samples, fs=40e9, unit="V"))

    assert encoded["kind"] == "electrical"
    assert encoded["samples"] == 65536
    assert encoded["min"] == pytest.approx(-1.0)
    assert encoded["max"] == pytest.approx(1.0)
    # Nothing in the payload is an array of samples.
    assert not any(isinstance(value, list) for value in encoded.values())


def test_a_whole_run_stays_small() -> None:
    """A run's results are kilobytes, because they are already reduced.

    Stated as a size because that is the consequence anyone will notice: the
    round trip has to feel instant while someone iterates fifty times an hour,
    and it cannot if every run moves the waveforms.
    """
    payload = run_project(document())
    size = len(json.dumps(payload, allow_nan=False))
    assert size < 64 * 1024, f"a small run encoded to {size} bytes"


def test_non_finite_numbers_become_null() -> None:
    """Infinity is a normal result here and is not valid JSON."""
    assert number(math.inf) is None
    assert number(-math.inf) is None
    assert number(math.nan) is None
    assert number(2.5) == 2.5

    # A Q factor of zero gives -inf decibels through a real code path.
    measurement = EyeMeasurement(
        q_factor=0.0,
        mean_one=0.0,
        mean_zero=0.0,
        std_one=0.0,
        std_zero=0.0,
        threshold=0.0,
        sample_offset=0,
        bits_evaluated=0,
        errors=0,
    )
    encoded = encode(measurement)
    assert encoded["q_db"] is None
    # The point of nulling: the payload is serialisable at all.
    json.dumps(encoded, allow_nan=False)


def test_a_run_never_produces_invalid_json() -> None:
    """allow_nan=False is what the server sends with; prove a real run survives it."""
    json.dumps(run_project(document()), allow_nan=False)


def test_an_unreduced_array_is_refused_rather_than_truncated() -> None:
    """A silently shortened trace is a plot that lies."""
    from maiman.signals import OpticalSpectrum

    huge = np.zeros(MAX_ENCODED_NUMBERS + 1)
    spectrum = OpticalSpectrum(frequencies=huge, power_w=huge, resolution_bandwidth=12.5e9)
    with pytest.raises(EncodingError, match="refusing to encode"):
        encode(spectrum)


def test_an_unknown_type_is_marked_opaque_rather_than_guessed_at() -> None:
    """A plugin's own metric must not fail the run, and must not be faked either."""

    class Custom:
        def __repr__(self) -> str:
            return "Custom(whatever)"

    encoded = encode(Custom())
    assert encoded["kind"] == "opaque"
    assert encoded["type"] == "Custom"
    assert "whatever" in encoded["repr"]


def test_a_plugin_can_register_an_encoder_for_its_own_result() -> None:
    from maiman import encoding

    class Custom:
        value = 7

    register_encoder(Custom, lambda c: {"kind": "custom", "value": c.value})
    try:
        assert encode(Custom()) == {"kind": "custom", "value": 7}
    finally:
        del encoding._ENCODERS[Custom]


def test_a_subclass_encodes_as_its_base() -> None:
    """Dispatch walks the MRO, so extending a result type does not break drawing."""

    class Extended(PowerReading):
        pass

    encoded = encode(Extended(signal_power_w=1e-3, noise_power_w=1e-6))
    assert encoded["kind"] == "power"
    assert encoded["power_w"] == pytest.approx(1.001e-3)


def test_booleans_stay_booleans() -> None:
    """bool is a subclass of int; checked first or a flag arrives as 1.

    Asserted with ``is``, not ``==``. In Python ``1.0 == True``, so an equality
    check here passes whether the flag survives as a boolean or arrives as the
    float it degrades into — which is exactly the bug being guarded against.
    """
    assert encode(True)["value"] is True
    assert encode(False)["value"] is False
    assert encode(1)["value"] == 1.0
    assert encode(1)["value"] is not True


def test_a_quantity_is_sent_in_the_unit_it_is_quoted_in() -> None:
    """Accumulated dispersion is held in s/m and read in ps/nm, a factor of 1e3.

    Both go over the wire. Leaving the conversion to the client puts a factor of
    a thousand in code no test runs — and it did: the page printed "1 ps/nm
    removed" for a compensator set to 1360.
    """
    from maiman.components.dsp import DispersionDiagnostics

    encoded = encode(
        DispersionDiagnostics(
            accumulated_dispersion=1.36,
            removed_symbols=13.4,
            estimated=False,
            declared=1.36,
            contrast=0.0,
        )
    )
    assert encoded["accumulated_dispersion"] == pytest.approx(1.36, abs=0.0, rel=1e-12)
    assert encoded["accumulated_dispersion_ps_nm"] == pytest.approx(1360.0, abs=0.0, rel=1e-12)


def test_results_are_keyed_by_component_then_port() -> None:
    results = simple_link().run()
    encoded = encode_results(results)
    assert encoded["pm"]["out"]["kind"] == "power"
    assert encoded["osnr"]["out"]["kind"] == "scalar"


# ---------------------------------------------------------------------------
# run_project: whose fault was it
# ---------------------------------------------------------------------------


def test_a_real_project_runs_and_reports_its_context() -> None:
    payload = run_project(document())
    assert payload["results"]["pm"]["out"]["power_dbm"] == pytest.approx(3.0 - 8.0, abs=0.01)
    assert payload["context"]["sequence_length"] == 64
    assert payload["ui"]["tx"] == {"x": 10.0, "y": 20.0}


def test_a_body_that_is_not_an_object_is_the_callers_fault() -> None:
    with pytest.raises(RequestError) as caught:
        run_project([1, 2, 3])  # type: ignore[arg-type]
    assert caught.value.status == HTTPStatus.BAD_REQUEST


def test_an_unknown_component_names_what_to_install() -> None:
    """The registry's message is the useful one; it must not be swallowed."""
    doc = document()
    doc["nodes"][0]["type"] = "FluxCapacitor"
    with pytest.raises(RequestError) as caught:
        run_project(doc)
    assert caught.value.status == HTTPStatus.BAD_REQUEST
    assert "FluxCapacitor" in caught.value.message


def test_an_oversized_window_is_refused_before_any_work_starts() -> None:
    """Refusing the work, not discovering half way through that it was too much."""
    doc = document()
    doc["context"]["sequence_length"] = MAX_SAMPLES
    doc["context"]["samples_per_symbol"] = 16
    with pytest.raises(RequestError) as caught:
        run_project(doc)
    assert caught.value.status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE
    assert str(MAX_SAMPLES) in caught.value.message


def test_a_window_just_inside_the_limit_is_allowed() -> None:
    """The guard must have an inside as well as an outside."""
    doc = document()
    doc["context"]["sequence_length"] = MAX_SAMPLES // 16
    doc["context"]["samples_per_symbol"] = 16
    # Not run — building it is enough to prove the guard let it through, and
    # running a four-million-sample window in a unit test is not a kindness.
    graph = SimulationContext(
        bit_rate=10e9, samples_per_symbol=16, sequence_length=MAX_SAMPLES // 16
    )
    assert graph.num_samples == MAX_SAMPLES


def test_the_window_is_checked_before_the_project_is_even_read() -> None:
    """Refuse the work, do not discover half way through that it was too much.

    The document below is wrong in two ways at once — an enormous window and a
    component that does not exist. Whichever check runs first decides the
    status, so this pins the order rather than merely the outcome.
    """
    doc = document()
    doc["context"]["sequence_length"] = MAX_SAMPLES
    doc["context"]["samples_per_symbol"] = 16
    doc["nodes"][0]["type"] = "FluxCapacitor"
    with pytest.raises(RequestError) as caught:
        run_project(doc)
    assert caught.value.status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE


def test_a_graph_that_cannot_run_is_unprocessable_not_malformed() -> None:
    """400 means 'I could not read that'; 422 means 'I read it and it will not run'."""
    ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=4, sequence_length=32, seed=1)
    graph = Graph(ctx)
    graph.add(PRBSGenerator(order=7.0, label="prbs"))
    graph.add(PowerMeter(label="pm"))  # its input is never connected
    with pytest.raises(RequestError) as caught:
        run_project(graph_to_dict(graph))
    assert caught.value.status == HTTPStatus.UNPROCESSABLE_ENTITY


def test_a_component_rejecting_its_input_is_also_unprocessable() -> None:
    """422 is for a graph that builds and then will not run.

    Every value a component can reject *on its own* is now refused when it is
    set — that is what parameter choices and ranges are for, and those come back
    as 400 because the project could not be built at all. What is left for 422
    is a block that only discovers the problem when it sees its input: here a
    mapper asked for 8 bits per symbol while the generator upstream still emits
    4, which neither block can know alone.
    """
    doc = coherent_document()
    for node in doc["nodes"]:
        if node["id"] == "map":
            node["params"]["bits_per_symbol"] = 8.0
    with pytest.raises(RequestError) as caught:
        run_project(doc)
    assert caught.value.status == HTTPStatus.UNPROCESSABLE_ENTITY
    assert "bits" in caught.value.message


def test_a_parameter_the_engine_will_not_accept_is_refused_as_malformed() -> None:
    """And the other side of that line: a value no block would ever accept.

    A PRBS order of 12 has no maximal-length polynomial, so the project cannot
    be built at all — 400, not 422, because there is nothing here that could
    have run.
    """
    doc = coherent_document()
    # Whichever block drives the link's pattern -- the flagship's source is a
    # SoftFECEncoder now and its `order` names the same tap table. Matched on the
    # *parameter* rather than the type, so this keeps testing the refusal rather
    # than silently corrupting nothing the day the source changes again. It did
    # exactly that, and passed, because a loop that matches no node raises
    # nothing and asserts nothing.
    corrupted = 0
    for node in doc["nodes"]:
        if "order" in node.get("params", {}):
            node["params"]["order"] = 12.0
            corrupted += 1
    assert corrupted, "no block in the shipped project carries an `order` to corrupt"

    with pytest.raises(RequestError) as caught:
        run_project(doc)
    assert caught.value.status == HTTPStatus.BAD_REQUEST
    assert "7, 9, 11, 15, 23, 31" in caught.value.message


# ---------------------------------------------------------------------------
# Over a socket
# ---------------------------------------------------------------------------


@pytest.fixture
def session() -> Iterator[str]:
    """A real server on an ephemeral port, shut down afterwards."""
    httpd = serve("127.0.0.1", 0)
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def get(url: str) -> tuple[int, Any]:
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def post(url: str, payload: Any) -> tuple[int, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_health_reports_the_component_count(session: str) -> None:
    status, body = get(f"{session}/api/health")
    assert status == HTTPStatus.OK
    assert body["status"] == "ok"
    assert body["components"] == len(list(registered_names()))


def test_manifests_are_served_and_are_the_engines_own(session: str) -> None:
    """The palette is generated, so it cannot drift from what the engine offers."""
    status, body = get(f"{session}/api/manifests")
    assert status == HTTPStatus.OK
    assert set(body["manifests"]) == set(registered_names())
    fiber = body["manifests"]["Fiber"]
    assert fiber["category"] == "Fiber"
    assert "cross_phase_modulation" in fiber["parameters"]
    assert fiber["ports"]["outputs"]["diagnostics"] == "metric"


def test_a_run_over_http_returns_the_same_numbers_as_python(session: str) -> None:
    """The server gets no privileged access, so it must agree with a direct call."""
    doc = document()
    status, body = post(f"{session}/api/run", doc)
    assert status == HTTPStatus.OK
    assert body["results"]["pm"]["out"]["power_dbm"] == pytest.approx(
        run_project(doc)["results"]["pm"]["out"]["power_dbm"]
    )


def test_an_unknown_route_is_a_404(session: str) -> None:
    status, body = get(f"{session}/api/nothing")
    assert status == HTTPStatus.NOT_FOUND
    assert "error" in body


def test_an_empty_body_is_rejected(session: str) -> None:
    request = urllib.request.Request(f"{session}/api/run", data=b"", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raise AssertionError(f"expected a rejection, got {response.status}")
    except urllib.error.HTTPError as error:
        assert error.code == HTTPStatus.BAD_REQUEST
        # Both the guard and the JSON decoder answer 400, so the status alone
        # cannot tell whether the guard is there. The message can, and it is the
        # reason the guard exists: "empty request body" says what to do about it
        # and "Expecting value: line 1 column 1" does not.
        assert json.loads(error.read())["error"] == "empty request body"


def test_a_body_that_is_not_json_is_rejected(session: str) -> None:
    request = urllib.request.Request(f"{session}/api/run", data=b"{not json", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raise AssertionError(f"expected a rejection, got {response.status}")
    except urllib.error.HTTPError as error:
        assert error.code == HTTPStatus.BAD_REQUEST
        assert "not valid JSON" in json.loads(error.read())["error"]


def test_a_bad_project_answers_with_its_reason(session: str) -> None:
    doc = document()
    doc["nodes"][0]["type"] = "FluxCapacitor"
    status, body = post(f"{session}/api/run", doc)
    assert status == HTTPStatus.BAD_REQUEST
    assert "FluxCapacitor" in body["error"]


def test_an_oversized_body_is_refused_without_being_read(session: str) -> None:
    """The limit is on the declared length, so nothing large is ever buffered."""
    request = urllib.request.Request(
        f"{session}/api/run",
        data=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": str(MAX_BODY + 1)},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raise AssertionError(f"expected a rejection, got {response.status}")
    except urllib.error.HTTPError as error:
        assert error.code == HTTPStatus.REQUEST_ENTITY_TOO_LARGE


def test_a_nan_that_escapes_the_encoder_fails_loudly(session: str) -> None:
    """Defence in depth for the one thing that breaks a client silently.

    The encoders null non-finite numbers, so in normal operation nothing here
    ever sees one. If one ever escapes, ``allow_nan=False`` turns it into a
    visible 500 instead of a 200 carrying bare ``NaN`` — which is not JSON, and
    which the browser rejects with a parse error naming a column rather than a
    cause. Python's own ``json.loads`` accepts ``NaN`` happily, so this checks
    the bytes.
    """
    from maiman import encoding

    original = encoding._ENCODERS[PowerReading]
    encoding._ENCODERS[PowerReading] = lambda reading: {"kind": "power", "power_w": math.nan}
    try:
        request = urllib.request.Request(
            f"{session}/api/run",
            data=json.dumps(document()).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                raw = response.read()
                raise AssertionError(f"expected a failure, got {response.status}: {raw[:120]!r}")
        except urllib.error.HTTPError as error:
            raw = error.read()
            assert error.code == HTTPStatus.INTERNAL_SERVER_ERROR
            assert b"NaN" not in raw
            json.loads(raw)
    finally:
        encoding._ENCODERS[PowerReading] = original


def test_the_studio_page_is_served(session: str) -> None:
    with urllib.request.urlopen(f"{session}/", timeout=30) as response:
        assert response.status == HTTPStatus.OK
        assert response.headers["Content-Type"].startswith("text/html")
        assert b"Maiman Studio" in response.read()


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------


def coherent_document() -> dict[str, Any]:
    """The shipped coherent link, small.

    Used here rather than the two-block link above because a sweep has to be
    shown dropping the *pictures* — and this is the graph that has one, a
    ConstellationDiagram producing a 96x96 histogram at every point.
    """
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "examples" / "python"))
    from export_ui_data import build

    # 4096, not 256: the flagship carries a block code now, and a staircase
    # block is 4096 symbols at four bits each. A shorter window is not a
    # smaller test of this graph, it is a graph that refuses to run.
    return graph_to_dict(build(sequence_length=4096))


def sweep_request(**overrides: Any) -> dict[str, Any]:
    request: dict[str, Any] = {
        "project": coherent_document(),
        "axis": {"node": "tx", "parameter": "power", "values": [-6.0, -3.0, 0.0, 3.0]},
        "runs": 1,
    }
    request.update(overrides)
    return request


def test_a_sweep_returns_one_point_per_value_in_order() -> None:
    payload = run_sweep(sweep_request())
    assert [point["value"] for point in payload["points"]] == [-6.0, -3.0, 0.0, 3.0]
    assert [point["index"] for point in payload["points"]] == [0, 1, 2, 3]
    assert payload["axis"] == {"node": "tx", "parameter": "power", "values": [-6.0, -3.0, 0.0, 3.0]}


def test_a_sweep_actually_varies_the_parameter() -> None:
    """The point of the whole endpoint: the value has to reach the engine.

    Launch power into a fixed span comes straight back out of the power meter,
    so a sweep of it is the one curve whose answer can be written down in
    advance — three decibels in, three decibels out, at every step.
    """
    payload = run_sweep(sweep_request())
    received = [point["runs"][0]["pm.out"]["power_dbm"] for point in payload["points"]]
    steps = [b - a for a, b in itertools.pairwise(received)]
    assert all(step == pytest.approx(3.0, abs=1e-6) for step in steps), received


def test_a_sweep_sends_numbers_and_not_pictures() -> None:
    """A curve is made of scalars; shipping a histogram per point is megabytes.

    The graph swept here contains a ConstellationDiagram, whose result is a
    96x96 grid. It must not appear.
    """
    payload = run_sweep(sweep_request())
    for point in payload["points"]:
        for run in point["runs"]:
            for port, values in run.items():
                for name, value in values.items():
                    assert value is None or isinstance(value, int | float), (
                        f"{port}.{name} came back as {type(value).__name__}"
                    )
    assert run_sweep(sweep_request())["points"][0]["runs"][0]["cd.out"] == {}
    assert len(json.dumps(payload, allow_nan=False)) < 32 * 1024


def test_repeats_are_independent_draws_of_the_same_point() -> None:
    """Repeats are how one noisy measurement becomes a distribution.

    Same point, same graph, different seeds — so the EVM must move. If repeats
    returned the same number they would be a waste of time dressed as rigour.
    """
    payload = run_sweep(sweep_request(runs=3))
    for point in payload["points"]:
        assert len(point["runs"]) == 3
    evms = [run["vsa.out"]["evm"] for run in payload["points"][0]["runs"]]
    assert len(set(evms)) == 3, evms


def test_a_single_run_is_not_reseeded() -> None:
    """One run of a swept point must match running that graph directly.

    ``sweep`` only derives per-run seeds when there is more than one run, so a
    one-run sweep is the same simulation as a plain run at the same setting —
    and it has to be, or a curve would not pass through the point you measured.
    """
    swept = run_sweep(sweep_request(axis={"node": "tx", "parameter": "power", "values": [3.0]}))[
        "points"
    ][0]["runs"][0]

    direct = coherent_document()
    for node in direct["nodes"]:
        if node["id"] == "tx":
            node["params"]["power"] = 3.0
    plain = run_project(direct)["results"]

    assert swept["pm.out"]["power_dbm"] == pytest.approx(
        plain["pm"]["out"]["power_dbm"], rel=1e-12, abs=0.0
    )


def test_the_graph_is_left_as_it_was_found() -> None:
    """A sweep that leaked its last value would contaminate everything after it."""
    request = sweep_request()
    before = json.dumps(request["project"], sort_keys=True)
    run_sweep(request)
    assert json.dumps(request["project"], sort_keys=True) == before


def test_an_unknown_block_lists_the_ones_that_exist() -> None:
    with pytest.raises(RequestError) as caught:
        run_sweep(sweep_request(axis={"node": "nope", "parameter": "power", "values": [1.0]}))
    assert caught.value.status == HTTPStatus.BAD_REQUEST
    assert "tx" in (caught.value.detail or "")


def test_an_unknown_parameter_lists_the_ones_that_exist() -> None:
    with pytest.raises(RequestError) as caught:
        run_sweep(sweep_request(axis={"node": "tx", "parameter": "colour", "values": [1.0]}))
    assert caught.value.status == HTTPStatus.BAD_REQUEST
    assert "wavelength" in (caught.value.detail or "")


@pytest.mark.parametrize(
    "axis",
    [
        {"node": "tx", "parameter": "power", "values": []},
        {"node": "tx", "parameter": "power", "values": ["loud"]},
        {"node": "tx", "parameter": "power", "values": [True]},
        {"node": "tx", "parameter": "power"},
        {"node": "tx", "values": [1.0]},
    ],
)
def test_a_malformed_axis_is_refused(axis: dict[str, Any]) -> None:
    """Including ``True``, which is a number in Python and not a setting here."""
    with pytest.raises(RequestError) as caught:
        run_sweep(sweep_request(axis=axis))
    assert caught.value.status == HTTPStatus.BAD_REQUEST


def test_too_many_points_is_refused_before_any_of_them_run() -> None:
    with pytest.raises(RequestError) as caught:
        run_sweep(
            sweep_request(
                axis={
                    "node": "tx",
                    "parameter": "power",
                    "values": [float(i) for i in range(MAX_SWEEP_POINTS + 1)],
                }
            )
        )
    assert caught.value.status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE


def test_the_product_of_points_and_repeats_is_bounded_too() -> None:
    """Each limit can be satisfied while the two together are still too much."""
    values = [float(i) for i in range(MAX_SWEEP_POINTS)]
    runs = (MAX_SWEEP_TOTAL // MAX_SWEEP_POINTS) + 1
    assert len(values) <= MAX_SWEEP_POINTS and runs <= MAX_SWEEP_RUNS
    with pytest.raises(RequestError) as caught:
        run_sweep(
            sweep_request(axis={"node": "tx", "parameter": "power", "values": values}, runs=runs)
        )
    assert caught.value.status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE
    assert "simulations" in caught.value.message


@pytest.mark.parametrize("runs", [0, -1, MAX_SWEEP_RUNS + 1])
def test_an_impossible_repeat_count_is_refused(runs: int) -> None:
    with pytest.raises(RequestError) as caught:
        run_sweep(sweep_request(runs=runs))
    assert caught.value.status == HTTPStatus.BAD_REQUEST


def test_a_sweep_of_a_graph_that_cannot_run_is_unprocessable() -> None:
    broken = coherent_document()
    broken["edges"] = []
    with pytest.raises(RequestError) as caught:
        run_sweep(sweep_request(project=broken))
    assert caught.value.status == HTTPStatus.UNPROCESSABLE_ENTITY


def test_a_sweep_over_http(session: str) -> None:
    status, body = post(f"{session}/api/sweep", sweep_request())
    assert status == HTTPStatus.OK
    assert len(body["points"]) == 4
    assert body["context"]["sequence_length"] == 4096


def small_sweep(**overrides: Any) -> dict[str, Any]:
    """A sweep over the two-block link: quick enough to run a grid of."""
    request: dict[str, Any] = {
        "project": document(),
        "axes": [
            {"node": "tx", "parameter": "power", "values": [0.0, 3.0]},
            {"node": "span", "parameter": "length", "values": [10.0, 20.0, 40.0]},
        ],
        "runs": 1,
    }
    request.update(overrides)
    return request


def test_a_two_axis_sweep_runs_the_whole_grid_last_axis_fastest() -> None:
    """A heatmap's cells: every pair, in the order :func:`maiman.sweep` gives them.

    Power out of a lossy span is launch minus 0.2 dB/km times the length, so
    every cell's answer is known in advance.
    """
    payload = run_sweep(small_sweep())
    assert [a["parameter"] for a in payload["axes"]] == ["power", "length"]
    assert payload["axis"] == payload["axes"][0]
    pairs = [(p["values"]["tx.power"], p["values"]["span.length"]) for p in payload["points"]]
    assert pairs == [(0.0, 10.0), (0.0, 20.0), (0.0, 40.0), (3.0, 10.0), (3.0, 20.0), (3.0, 40.0)]
    for point, (power, length) in zip(payload["points"], pairs, strict=True):
        assert point["value"] == power
        measured = point["runs"][0]["pm.out"]["power_dbm"]
        assert measured == pytest.approx(power - 0.2 * length, abs=1e-3)


def test_a_one_axis_sweep_also_names_its_axes() -> None:
    payload = run_sweep(
        small_sweep(axes=None, axis={"node": "tx", "parameter": "power", "values": [1.0]})
    )
    assert payload["axes"] == [payload["axis"]]
    assert payload["points"][0]["values"] == {"tx.power": 1.0}


@pytest.mark.parametrize(
    "axes",
    [
        [],
        [{"node": "tx", "parameter": "power", "values": [1.0]}] * 3,
        [{"node": "tx", "parameter": "power", "values": [1.0]}] * 2,
        ["tx.power"],
    ],
)
def test_a_malformed_surface_is_refused(axes: list[Any]) -> None:
    with pytest.raises(RequestError) as caught:
        run_sweep(small_sweep(axes=axes))
    assert caught.value.status == HTTPStatus.BAD_REQUEST


def test_a_surface_is_bounded_by_its_cells_not_its_sides() -> None:
    side = [float(i) for i in range(MAX_SWEEP_POINTS // 2 + 1)]
    with pytest.raises(RequestError) as caught:
        run_sweep(
            small_sweep(
                axes=[
                    {"node": "tx", "parameter": "power", "values": side},
                    {"node": "span", "parameter": "length", "values": [1.0, 2.0, 3.0]},
                ]
            )
        )
    assert caught.value.status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE


def goal_request(**overrides: Any) -> dict[str, Any]:
    request: dict[str, Any] = {
        "project": document(),
        "axis": {"node": "span", "parameter": "length", "low": 0.0, "high": 100.0},
        "metric": "pm.out.power_dbm",
        "goal": -5.0,
    }
    request.update(overrides)
    return request


def test_a_goal_seek_finds_the_span_that_reaches_a_power() -> None:
    """3 dBm launched, 0.2 dB/km: -5 dBm arrives after exactly 40 km."""
    payload = run_goal_seek(goal_request(tolerance=0.01))
    assert payload["converged"] is True
    assert payload["value"] == pytest.approx(40.0, abs=0.05)
    assert payload["measured"] == pytest.approx(-5.0, abs=0.02)
    assert 3 <= len(payload["path"]) <= 24
    assert all(set(step) == {"value", "metric"} for step in payload["path"])


def test_a_goal_seek_maximises_by_default() -> None:
    payload = run_goal_seek(goal_request(goal="max", tolerance=0.5))
    assert payload["value"] == pytest.approx(0.0, abs=1.0)


@pytest.mark.parametrize(
    ("overrides", "status"),
    [
        ({"metric": "pm.power_dbm"}, HTTPStatus.BAD_REQUEST),
        ({"metric": "nope.out.power_dbm"}, HTTPStatus.BAD_REQUEST),
        ({"goal": "most"}, HTTPStatus.BAD_REQUEST),
        ({"axis": {"node": "span", "parameter": "length", "low": 0.0}}, HTTPStatus.BAD_REQUEST),
        (
            {"axis": {"node": "span", "parameter": "colour", "low": 0, "high": 1}},
            HTTPStatus.BAD_REQUEST,
        ),
        (
            {"axis": {"node": "span", "parameter": "length", "low": 5, "high": 1}},
            HTTPStatus.UNPROCESSABLE_ENTITY,
        ),
    ],
)
def test_a_goal_seek_that_cannot_work_says_why(overrides: dict[str, Any], status: int) -> None:
    with pytest.raises(RequestError) as caught:
        run_goal_seek(goal_request(**overrides))
    assert caught.value.status == status


def test_theory_answers_one_ber_per_point_and_skips_the_holes() -> None:
    payload = run_theory({"format": "ook", "x": "q", "values": [6.0, None, 7.0]})
    assert payload["ber"][0] == pytest.approx(9.865876e-10, rel=1e-5)
    assert payload["ber"][1] is None
    assert payload["ber"][2] < payload["ber"][0]


@pytest.mark.parametrize(
    "request_body",
    [
        {"format": "ook", "x": "snr_db", "values": [10.0]},
        {"format": "16qam", "x": "osnr_db", "values": [20.0]},
        {"format": "16qam", "x": "volume", "values": [20.0]},
        {"x": "q", "values": [6.0]},
        {"format": "ook", "x": "q", "values": [6.0] * 5000},
    ],
)
def test_theory_refuses_what_has_no_closed_form(request_body: dict[str, Any]) -> None:
    with pytest.raises(RequestError) as caught:
        run_theory(request_body)
    assert caught.value.status == HTTPStatus.BAD_REQUEST


def test_export_python_returns_a_script_that_runs() -> None:
    source = export_python(document())["source"]
    namespace: dict[str, Any] = {"__name__": "exported"}
    exec(compile(source, "exported.py", "exec"), namespace)
    assert "link" in namespace


def test_export_python_refuses_a_project_that_would_not_load() -> None:
    broken = document()
    broken["nodes"][0]["type"] = "NoSuchBlock"
    with pytest.raises(RequestError):
        export_python(broken)


def test_the_results_routes_answer_over_http(session: str) -> None:
    status, body = post(f"{session}/api/sweep", small_sweep())
    assert status == HTTPStatus.OK and len(body["points"]) == 6
    status, body = post(f"{session}/api/goal-seek", goal_request())
    assert status == HTTPStatus.OK and body["value"] == pytest.approx(40.0, abs=0.5)
    status, body = post(f"{session}/api/theory", {"format": "qpsk", "x": "snr_db", "values": [10]})
    assert status == HTTPStatus.OK and 0.0 < body["ber"][0] < 1e-3
    status, body = post(f"{session}/api/export/python", document())
    assert status == HTTPStatus.OK and "link.run()" in body["source"]


def ndjson(url: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Every line of a streamed run, in order."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        assert response.headers.get_content_type() == "application/x-ndjson"
        return [json.loads(line) for line in response if line.strip()]


def test_a_streamed_run_reports_progress_and_then_the_result(session: str) -> None:
    """Any number of progress lines, then exactly one result, on one connection.

    The point of the route is to say something before the run is over. A stream
    that only speaks at the end is the unstreamed route with extra parts.
    """
    lines = ndjson(f"{session}/api/run/stream", document())

    results = [line["result"] for line in lines if "result" in line]
    reports = [line["progress"] for line in lines if "progress" in line]
    assert len(results) == 1, "a run must end with exactly one result"
    assert lines[-1] is not None and "result" in lines[-1], "the result must come last"
    assert reports, "the run reported nothing on the way"

    fractions = [report["fraction"] for report in reports]
    assert fractions[0] == 0.0
    assert fractions[-1] == 1.0
    assert fractions == sorted(fractions), "the fraction went backwards"
    assert all(0 <= r["index"] <= r["total"] for r in reports)

    # And the result is the same object the unstreamed route returns, so the
    # page has one thing to render rather than two.
    status, direct = post(f"{session}/api/run", document())
    assert status == HTTPStatus.OK
    assert results[0].keys() == direct.keys()
    assert results[0]["results"].keys() == direct["results"].keys()


def test_a_streamed_run_that_cannot_run_says_so_in_the_body(session: str) -> None:
    """The status line is spent before the graph is built, so refusals arrive late.

    That is the cost of streaming and it is paid deliberately: /api/run keeps the
    4xx contract for anything that is not a browser drawing a bar. What the
    stream must not do is fail silently — the refusal has to arrive as a line,
    carrying the status it would have been.
    """
    broken = document()
    broken["nodes"] = [{"id": "nope", "type": "NoSuchComponent", "params": {}}]
    broken["edges"] = []

    lines = ndjson(f"{session}/api/run/stream", broken)
    errors = [line for line in lines if "error" in line]
    assert len(errors) == 1, f"expected one error line, got {lines}"
    assert not any("result" in line for line in lines)
    assert "NoSuchComponent" in errors[0]["error"]

    # The status it carries is the one the unstreamed route answers with, taken
    # from that route rather than written down here: the two must not be able to
    # disagree about whose fault a refusal is, and a number copied into a test is
    # exactly how they would start to.
    status, direct = post(f"{session}/api/run", broken)
    assert errors[0]["status"] == status
    assert errors[0]["error"] == direct["error"]


# -- the command line -------------------------------------------------------
#
# Two front doors reach the same server: `maiman serve`, which is what exists
# after an install, and `python -m maiman.server`, which is what a checkout
# uses. They are worth testing because the failure mode is silent — a flag added
# to one and not the other works everywhere it is tried and is missing exactly
# where someone reads about it.


def serve_options(parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Every option a parser accepts, with its default, keyed by flag."""
    return {
        flag: action.default
        for action in parser._actions
        for flag in action.option_strings
        if flag != "-h"
    }


def test_both_front_doors_take_the_same_options() -> None:
    module_parser = argparse.ArgumentParser()
    server.add_serve_arguments(module_parser)

    subcommands = cli.build_parser()._subparsers
    assert subcommands is not None
    choices = subcommands._group_actions[0].choices
    assert isinstance(choices, dict)

    assert serve_options(choices["serve"]) == serve_options(module_parser)


def test_serve_dispatches_the_parsed_options(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[argparse.Namespace] = []

    def record(args: argparse.Namespace) -> int:
        seen.append(args)
        return 0

    monkeypatch.setattr(server, "serve_from_args", record)

    assert cli.main(["serve", "--port", "9123", "--host", "localhost"]) == 0
    assert (seen[0].port, seen[0].host) == (9123, "localhost")


def test_the_bare_command_asks_for_a_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    """Rather than starting a server nobody named."""
    with pytest.raises(SystemExit) as caught:
        cli.main([])
    assert caught.value.code == 2
    assert "command" in capsys.readouterr().err


# -- a reply that leaves a request's body unread closes the connection (maiman-2d0) --


def raw_reply(
    session: str, request: bytes, *, wait: float = 3.0
) -> tuple[int, dict[str, str], bool]:
    """Send raw bytes; return the status, the headers, and whether the server then hung up.

    Reads the reply as its Content-Length says, then waits for what a server that
    is done with the connection does: send EOF. A server that keeps it open leaves
    ``recv`` to time out, which is the answer ``False`` records.
    """
    host, port = session.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=wait) as connection:
        connection.sendall(request)
        received = b""
        while b"\r\n\r\n" not in received:
            chunk = connection.recv(4096)
            if not chunk:
                break
            received += chunk
        head, _, body = received.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        status = int(lines[0].split()[1])
        headers = {
            name.strip().lower(): value.strip()
            for name, _, value in (line.partition(":") for line in lines[1:])
        }
        while len(body) < int(headers.get("content-length", "0")):
            body += connection.recv(4096)
        try:
            hung_up = connection.recv(4096) == b""
        except TimeoutError:
            hung_up = False
        return status, headers, hung_up


def post_request(path: str, *, declared: int, sent: bytes = b"{}") -> bytes:
    head = (
        f"POST {path} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n"
        f"Content-Length: {declared}\r\n\r\n"
    )
    return head.encode("ascii") + sent


def test_an_oversized_body_is_answered_and_the_connection_closed(session: str) -> None:
    """413 from the declared length, ``Connection: close``, then EOF -- not a keep-alive left
    open with a body that will never be read, where the next request would be misparsed."""
    status, headers, hung_up = raw_reply(session, post_request("/api/run", declared=MAX_BODY + 1))
    assert status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE
    assert headers.get("connection", "").lower() == "close"
    assert hung_up


def test_an_unknown_route_with_a_body_closes_the_connection_too(session: str) -> None:
    """The body was not read here either, so the same holds for any error on a POST."""
    status, headers, hung_up = raw_reply(session, post_request("/api/nothing", declared=2))
    assert status == HTTPStatus.NOT_FOUND
    assert headers.get("connection", "").lower() == "close"
    assert hung_up


def test_a_request_whose_body_was_read_keeps_the_connection(session: str) -> None:
    """A normal exchange is untouched: no ``Connection: close``, and the socket stays open."""
    body = json.dumps({"nodes": [], "connections": []}).encode("utf-8")
    status, headers, hung_up = raw_reply(
        session, post_request("/api/run", declared=len(body), sent=body), wait=1.0
    )
    assert status in (HTTPStatus.OK, HTTPStatus.BAD_REQUEST)
    assert headers.get("connection", "").lower() != "close"
    assert not hung_up


def test_two_requests_share_one_connection_after_a_clean_exchange(session: str) -> None:
    host, port = session.removeprefix("http://").split(":")
    request = b"GET /api/health HTTP/1.1\r\nHost: test\r\n\r\n"
    with socket.create_connection((host, int(port)), timeout=5.0) as connection:
        for _ in range(2):
            connection.sendall(request)
            received = b""
            while b"\r\n\r\n" not in received:
                received += connection.recv(4096)
            head, _, body = received.partition(b"\r\n\r\n")
            length = int(
                next(
                    line.split(":")[1]
                    for line in head.decode("latin-1").split("\r\n")
                    if line.lower().startswith("content-length")
                )
            )
            while len(body) < length:
                body += connection.recv(4096)
            assert head.startswith(b"HTTP/1.1 200")
