"""Turning run results into JSON the interface can draw.

**Reduction happens here, in the engine, and never in the browser.** A run holds
waveforms of tens of thousands of samples per port; an eye diagram drawn from
them is a 96x96 histogram. Sending the samples and binning them in JavaScript
would move megabytes per run, put the binning where it cannot be tested, and
make the browser's answer a second implementation of the engine's. So a
signal-carrying port encodes to a *summary* — how many samples, at what rate,
how much power — and anything meant to be looked at arrives already reduced,
produced by a measurement component that the graph contains explicitly.

That rule is not a size optimisation, it is what keeps the interface honest:
every number the screen shows was computed by the engine and can be reproduced
by calling the same Python.

**Discriminated by ``kind``.** Every encoded value carries one, so the client
switches on a string rather than guessing from which fields happen to be
present.

**Non-finite numbers are nulled.** ``json.dumps`` emits bare ``NaN`` and
``Infinity``, which are not JSON and which ``JSON.parse`` rejects outright — one
infinite Q factor would fail the whole response rather than one field. Results
legitimately reach infinity (a Q of zero gives ``-inf`` decibels, an error-free
window gives an infinite estimated BER margin), so this is a normal path, not an
error path.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from .components.dsp import (
    AcquisitionEstimate,
    DispersionDiagnostics,
    FrequencyEstimate,
    TimingEstimate,
)
from .components.electrical import FECReport, SoftFECReport
from .components.mapping import PilotEstimate
from .components.rf import ElectricalSpectrum
from .kernels import PropagationDiagnostics
from .signals import (
    BinarySignal,
    ConstellationHistogram,
    ConstellationMeasurement,
    ElectricalSignal,
    EyeHistogram,
    EyeMeasurement,
    OpticalSignal,
    OpticalSpectrum,
    PAMMeasurement,
    PowerReading,
    Readout,
    ScopeTrace,
    SymbolSignal,
)

if TYPE_CHECKING:
    from .graph import Results

#: Most numbers any single encoded value may carry. Display data is already
#: reduced by the component that produced it — the widest is an optical spectrum
#: at its maximum 16384 points, twice, for frequency and power — so this is a
#: guard against a component handing back something unreduced, not a budget
#: anyone should be spending. Exceeding it raises rather than truncating,
#: because a silently shortened trace is a plot that lies.
MAX_ENCODED_NUMBERS = 100_000


class EncodingError(TypeError):
    """A value could not be reduced to something the interface can draw."""


def number(value: float) -> float | None:
    """A JSON-safe number: non-finite becomes ``None``.

    See the module docstring — infinities are a normal result here, and bare
    ``Infinity`` in a response body is not JSON at all.
    """
    result = float(value)
    return result if math.isfinite(result) else None


def _numbers(values: np.ndarray) -> list[float | None]:
    array = np.asarray(values, dtype=np.float64)
    if array.size > MAX_ENCODED_NUMBERS:
        raise EncodingError(
            f"refusing to encode {array.size} numbers; the limit is "
            f"{MAX_ENCODED_NUMBERS}. Display data is reduced by the component "
            f"that produces it, so an array this large means a raw buffer "
            f"reached the encoder."
        )
    return [number(v) for v in array.tolist()]


def _grid(values: np.ndarray) -> list[list[float | None]]:
    array = np.asarray(values, dtype=np.float64)
    if array.size > MAX_ENCODED_NUMBERS:
        raise EncodingError(
            f"refusing to encode a {array.shape} grid of {array.size} numbers; "
            f"the limit is {MAX_ENCODED_NUMBERS}"
        )
    return [[number(v) for v in row] for row in array.tolist()]


def _points(values: np.ndarray) -> list[list[float | None]]:
    """Complex values as ``[real, imag]`` pairs, which is what a plot wants."""
    array = np.asarray(values, dtype=np.complex128)
    if array.size * 2 > MAX_ENCODED_NUMBERS:
        raise EncodingError(f"refusing to encode {array.size} complex points")
    return [[number(z.real), number(z.imag)] for z in array.tolist()]


# ---------------------------------------------------------------------------
# Signals: summarised, never shipped whole
# ---------------------------------------------------------------------------


def _electrical(signal: ElectricalSignal) -> dict[str, Any]:
    samples = np.asarray(signal.samples, dtype=np.float64)
    return {
        "kind": "electrical",
        "unit": signal.unit,
        "samples": int(samples.size),
        "sample_rate": number(signal.fs),
        "min": number(samples.min()) if samples.size else None,
        "max": number(samples.max()) if samples.size else None,
        "mean": number(samples.mean()) if samples.size else None,
        "rms": number(np.sqrt(np.mean(samples**2))) if samples.size else None,
    }


def _optical(signal: OpticalSignal) -> dict[str, Any]:
    return {
        "kind": "optical",
        "signal_power_w": number(signal.signal_power()),
        "noise_power_w": number(signal.noise_power()),
        "bands": [
            {
                "f0": number(band.f0),
                "wavelength_nm": number(band.wavelength * 1e9),
                "sample_rate": number(band.fs),
                "samples": band.num_samples,
                "power_w": number(band.average_power()),
            }
            for band in signal.bands
        ],
        "noise": [
            {
                "f_start": number(bin_.f_start),
                "f_end": number(bin_.f_end),
                "psd_x": number(bin_.psd_x),
                "psd_y": number(bin_.psd_y),
            }
            for bin_ in signal.noise
        ],
    }


def _binary(signal: BinarySignal) -> dict[str, Any]:
    bits = np.asarray(signal.bits)
    return {
        "kind": "binary",
        "bits": int(bits.size),
        "ones": int(bits.sum()),
        "symbol_rate": number(signal.symbol_rate),
    }


def _symbol(signal: SymbolSignal) -> dict[str, Any]:
    # The alphabet is at most 256 points and is what labels a constellation
    # plot; the symbols themselves are not sent — that is what a
    # ConstellationDiagram in the graph is for.
    return {
        "kind": "symbol",
        "symbols": signal.num_symbols,
        "symbol_rate": number(signal.symbol_rate),
        "bits_per_symbol": signal.bits_per_symbol,
        "order": signal.order,
        "constellation": _points(signal.constellation),
    }


# ---------------------------------------------------------------------------
# Measurements: already reduced, sent whole
# ---------------------------------------------------------------------------


def _power(reading: PowerReading) -> dict[str, Any]:
    return {
        "kind": "power",
        "signal_power_w": number(reading.signal_power_w),
        "noise_power_w": number(reading.noise_power_w),
        "power_w": number(reading.power_w),
        "power_dbm": number(reading.power_dbm),
        "bands": [
            {
                "f0": number(band.f0),
                "wavelength_nm": number(band.wavelength_nm),
                "power_w": number(band.power_w),
                "power_dbm": number(band.power_dbm),
            }
            for band in reading.bands
        ],
    }


def _spectrum(spectrum: OpticalSpectrum) -> dict[str, Any]:
    return {
        "kind": "spectrum",
        "frequencies": _numbers(spectrum.frequencies),
        "wavelengths_nm": _numbers(spectrum.wavelengths_nm),
        "power_w": _numbers(spectrum.power_w),
        "power_per_resolution_w": _numbers(spectrum.power_per_resolution()),
        "resolution_bandwidth": number(spectrum.resolution_bandwidth),
    }


def _electrical_spectrum(spectrum: ElectricalSpectrum) -> dict[str, Any]:
    # The same kind as an optical spectrum, so it draws in the same pane; the
    # axis says the x values are radio frequencies, not wavelengths.
    return {
        "kind": "spectrum",
        "axis": "rf",
        "frequencies_ghz": _numbers(np.asarray(spectrum.frequencies) / 1e9),
        "power_per_resolution_w": _numbers(np.asarray(spectrum.power_w)),
        "resolution_bandwidth": number(spectrum.resolution_bandwidth),
    }


def _readout(readout: Readout) -> dict[str, Any]:
    # Values flattened to the top level too, so a sweep can plot any of them.
    encoded: dict[str, Any] = {key: number(value) for key, value in readout.values.items()}
    encoded.update(
        {
            "kind": "readout",
            "caption": readout.caption,
            "summary": readout.summary,
            "values": {key: number(value) for key, value in readout.values.items()},
        }
    )
    return encoded


def _scope(trace: ScopeTrace) -> dict[str, Any]:
    return {
        "kind": "scope",
        "time_ps": _numbers(np.asarray(trace.time) * 1e12),
        "power_mw": _numbers(np.asarray(trace.power_w) * 1e3),
        "chirp_ghz": _numbers(np.asarray(trace.chirp_hz) / 1e9),
        "peak_power_mw": number(trace.peak_power_w * 1e3),
        "fwhm_ps": number(trace.fwhm * 1e12),
        "rms_width_ps": number(trace.rms_width * 1e12),
        "centroid_ps": number(trace.centroid * 1e12),
        "energy_pj": number(trace.energy_j * 1e12),
        "decibels": bool(trace.decibels),
    }


def _eye_histogram(eye: EyeHistogram) -> dict[str, Any]:
    return {
        "kind": "eye",
        "counts": _grid(eye.counts),
        "time_edges": _numbers(eye.time_edges),
        "amplitude_edges": _numbers(eye.amplitude_edges),
        "unit": eye.unit,
    }


def _eye_measurement(eye: EyeMeasurement) -> dict[str, Any]:
    return {
        "kind": "eye_measurement",
        "q_factor": number(eye.q_factor),
        "q_db": number(eye.q_db),
        "ber_gaussian": number(eye.ber_gaussian),
        "ber_counted": number(eye.ber_counted),
        "mean_one": number(eye.mean_one),
        "mean_zero": number(eye.mean_zero),
        "std_one": number(eye.std_one),
        "std_zero": number(eye.std_zero),
        "threshold": number(eye.threshold),
        "sample_offset": eye.sample_offset,
        "bits_evaluated": eye.bits_evaluated,
        "errors": eye.errors,
        "eye_height": number(eye.eye_height),
        "eye_width_ui": number(eye.eye_width_ui),
    }


def _pam_measurement(result: PAMMeasurement) -> dict[str, Any]:
    return {
        "kind": "pam_measurement",
        "levels": result.levels,
        "ser": number(result.ser),
        "ber": number(result.ber),
        "ser_expected": number(result.ser_expected),
        "snr_db": number(result.snr_db),
        "symbols_evaluated": result.symbols_evaluated,
        "symbol_errors": result.symbol_errors,
        "bits_evaluated": result.bits_evaluated,
        "bit_errors": result.bit_errors,
        "sample_offset": result.sample_offset,
        "ffe_taps": [number(t) for t in result.ffe_taps],
        "dfe_taps": [number(t) for t in result.dfe_taps],
    }


def _constellation_histogram(diagram: ConstellationHistogram) -> dict[str, Any]:
    return {
        "kind": "constellation",
        "counts": _grid(diagram.counts),
        "inphase_edges": _numbers(diagram.inphase_edges),
        "quadrature_edges": _numbers(diagram.quadrature_edges),
        "reference": _points(diagram.reference),
    }


def _constellation_measurement(measurement: ConstellationMeasurement) -> dict[str, Any]:
    return {
        "kind": "constellation_measurement",
        "evm": number(measurement.evm),
        "snr_db": number(measurement.snr_db),
        "mer_db": number(measurement.mer_db),
        "ser_counted": number(measurement.ser_counted),
        "ber_counted": number(measurement.ber_counted),
        "ber_estimated": number(measurement.ber_estimated),
        "symbols_evaluated": measurement.symbols_evaluated,
        "symbol_errors": measurement.symbol_errors,
        "bits_evaluated": measurement.bits_evaluated,
        "bit_errors": measurement.bit_errors,
        "frequency_offset": number(measurement.frequency_offset),
        "bits_per_symbol": measurement.bits_per_symbol,
        "entropy": number(measurement.entropy),
        "mutual_information": number(measurement.mutual_information),
    }


def _diagnostics(diagnostics: PropagationDiagnostics) -> dict[str, Any]:
    return {
        "kind": "propagation",
        "steps": diagnostics.steps,
        "distance": number(diagnostics.distance),
        "shortest_step": number(diagnostics.shortest_step),
        "longest_step": number(diagnostics.longest_step),
        "peak_nonlinear_phase": number(diagnostics.peak_nonlinear_phase),
        "differential_group_delay": number(diagnostics.differential_group_delay),
        "walkoff_span": number(diagnostics.walkoff_span),
        "peak_walkoff_slip": number(diagnostics.peak_walkoff_slip),
        "mixing_products": diagnostics.mixing_products,
        "fwm_depletion": number(diagnostics.fwm_depletion),
    }


def _timing(estimate: TimingEstimate) -> dict[str, Any]:
    # The applied delay goes out in picoseconds as well as seconds. A timing
    # correction is quoted in ps by everyone who quotes one, and at 32 GBd the
    # SI number is 1e-12 and reads as zero in anything that rounds.
    return {
        "kind": "timing",
        "fraction": number(estimate.fraction),
        "applied": number(estimate.applied),
        "applied_ps": number(estimate.applied * 1e12),
        "strength": number(estimate.strength),
    }


def _pilot(estimate: PilotEstimate) -> dict[str, Any]:
    # The residual goes out in radians *and* the quarter turns as an integer,
    # because they answer different questions: the integer is what was wrong and
    # the residual is whether "a quarter turn" was the whole story.
    return {
        "kind": "pilot",
        "rotation": number(estimate.rotation),
        "quarter_turns": estimate.quarter_turns,
        "pilots": estimate.pilots,
        "residual": number(estimate.residual),
    }


def _soft_fec(report: SoftFECReport) -> dict[str, Any]:
    # ``corrections`` rather than a count of repaired codewords: an iterative
    # decoder has no such thing. It moves decisions, some of them more than once
    # and some of them back again, and the number that means something is how
    # much movement there was — a pass that moves nothing is a decoder that has
    # converged or given up, and the rates beside it say which.
    return {
        "kind": "soft_fec",
        "pre_fec_ber": number(report.pre_fec_ber),
        "post_fec_ber": number(report.post_fec_ber),
        "pre_fec_errors": report.pre_fec_errors,
        "post_fec_errors": report.post_fec_errors,
        "corrections": report.corrections,
        "blocks": report.blocks,
    }


def _fec(report: FECReport) -> dict[str, Any]:
    # Both rates, never one. A pre-FEC number says what the optics did and a
    # post-FEC number says what the customer sees, and a client that showed
    # either alone would be describing a different link from the one that ran.
    return {
        "kind": "fec",
        "pre_fec_ber": number(report.pre_fec_ber),
        "post_fec_ber": number(report.post_fec_ber),
        "pre_fec_errors": report.pre_fec_errors,
        "post_fec_errors": report.post_fec_errors,
        "corrected_symbols": report.corrected_symbols,
        "failed_blocks": report.failed_blocks,
        "blocks": report.blocks,
    }


def _frequency(estimate: FrequencyEstimate) -> dict[str, Any]:
    # In MHz as well as Hz, for the reason the timing block goes out in ps: an
    # offset is quoted in MHz by everyone who quotes one, and the interesting
    # range here spans four decades of hertz.
    return {
        "kind": "frequency",
        "offset": number(estimate.offset),
        "offset_mhz": number(estimate.offset / 1e6),
        "symmetry": estimate.symmetry,
        "confidence": number(estimate.confidence),
    }


def _acquisition(estimate: AcquisitionEstimate) -> dict[str, Any]:
    # In GHz rather than the fine stage's MHz, and that is not a style choice:
    # this one is unambiguous over the whole sampled band, so its useful range
    # starts where the other's ends. An offset of 2e10 printed in MHz is a number
    # nobody reads.
    return {
        "kind": "acquisition",
        "offset": number(estimate.offset),
        "offset_ghz": number(estimate.offset / 1e9),
        "concentration": number(estimate.concentration),
    }


def _dispersion(diagnostics: DispersionDiagnostics) -> dict[str, Any]:
    # Accumulated dispersion is held in s/m and quoted in ps/nm, which differ by
    # 1e3 rather than by one of the usual powers. Both are sent: a client that
    # does arithmetic wants the SI value, and one that prints a label wants the
    # unit the parameter was typed in — deriving the second in the browser means
    # a factor of a thousand living somewhere nothing tests.
    return {
        "kind": "dispersion",
        "accumulated_dispersion": number(diagnostics.accumulated_dispersion),
        "accumulated_dispersion_ps_nm": number(diagnostics.accumulated_dispersion * 1e3),
        "removed_symbols": number(diagnostics.removed_symbols),
        # What was searched for, and what was typed in. Both, so that a blind
        # estimate arrives next to the value it can be checked against instead of
        # replacing it silently.
        "estimated": diagnostics.estimated,
        "declared_ps_nm": number(diagnostics.declared * 1e3),
        "contrast": number(diagnostics.contrast),
    }


_ENCODERS: dict[type, Any] = {
    AcquisitionEstimate: _acquisition,
    DispersionDiagnostics: _dispersion,
    FECReport: _fec,
    PilotEstimate: _pilot,
    SoftFECReport: _soft_fec,
    FrequencyEstimate: _frequency,
    TimingEstimate: _timing,
    ElectricalSignal: _electrical,
    OpticalSignal: _optical,
    BinarySignal: _binary,
    SymbolSignal: _symbol,
    PowerReading: _power,
    OpticalSpectrum: _spectrum,
    ScopeTrace: _scope,
    ElectricalSpectrum: _electrical_spectrum,
    Readout: _readout,
    EyeHistogram: _eye_histogram,
    EyeMeasurement: _eye_measurement,
    PAMMeasurement: _pam_measurement,
    ConstellationHistogram: _constellation_histogram,
    ConstellationMeasurement: _constellation_measurement,
    PropagationDiagnostics: _diagnostics,
}


def register_encoder(result_type: type, encoder: Any) -> None:
    """Teach the interface to draw a result type this module does not know.

    Built-in encoders live here rather than beside the components that produce
    them, because turning a result into JSON is a presentation concern and a
    physics module has no business knowing about either. A component from
    another package cannot edit this file, though, so it registers instead —
    the same shape as the component registry itself, and for the same reason.

    The encoder is called with the value and must return a dictionary carrying a
    ``kind``. Without one, its results still arrive, tagged ``"opaque"``.
    """
    _ENCODERS[result_type] = encoder


def encode(value: object) -> dict[str, Any]:
    """Reduce one run result to a JSON-safe dictionary tagged with its ``kind``.

    Dispatch walks the method resolution order, so a subclass of a known result
    type is encoded as its base rather than falling through — a plugin that
    subclasses :class:`~maiman.signals.PowerReading` to add a field still draws.

    A type nothing knows how to reduce is not an error and is not guessed at.
    It comes back tagged ``"opaque"`` with its type name, which lets the
    interface say *this block produced something it cannot plot* instead of
    either failing the whole run or inventing a plausible-looking shape for it.
    """
    if isinstance(value, bool):  # bool is an int; check first or it encodes as one
        return {"kind": "scalar", "value": value}
    if isinstance(value, int | float | np.integer | np.floating):
        return {"kind": "scalar", "value": number(float(value))}

    for base in type(value).__mro__:
        encoder = _ENCODERS.get(base)
        if encoder is not None:
            return dict(encoder(value))

    return {
        "kind": "opaque",
        "type": type(value).__name__,
        "repr": repr(value)[:200],
    }


def scalars(encoded: dict[str, Any]) -> dict[str, float | int | bool | None]:
    """The numeric fields of an encoded result, dropping everything shaped.

    What a sweep sends back. A curve is made of numbers, and a point on one is
    an EVM or a Q factor, never a histogram — returning the full result at every
    point would move megabytes of pictures nobody asked to see, twenty times
    over, to draw a line. If you want the picture at a point, run that point.
    """
    return {
        key: value
        for key, value in encoded.items()
        if key != "kind" and (value is None or isinstance(value, int | float))
    }


def encode_results(results: Results) -> dict[str, dict[str, Any]]:
    """Every retained port of a run, keyed by component label then port name."""
    encoded: dict[str, dict[str, Any]] = {}
    for (label, port), signal in results.items():
        encoded.setdefault(label, {})[port] = encode(signal)
    return encoded
