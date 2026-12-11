"""Integrated-photonic blocks: waveguide, couplers, interferometer, ring resonator.

**How a circuit joins a link.** The top-level simulation is dataflow — every
block is a pure function of the waveform on its inputs — and a photonic circuit
is not, because light in a ring reaches steady state rather than passing through.
The two meet at a scattering matrix. :mod:`maiman.circuit` solves the circuit
exactly, in the frequency domain, at whatever frequencies it is asked about; the
blocks here ask about the frequencies the incoming band actually occupies and
multiply its spectrum by the answer. Which is to say a solved PIC is a transfer
function, and this library already knows what to do with one of those.

That is the whole architecture: the circuit stays a circuit, the link stays a
link, and neither has to know how the other is executed.

**One response for both polarizations.** These are strip-waveguide models, and a
strip waveguide is birefringent enough that TE and TM see different indices
entirely — a real ring resonates at two sets of wavelengths. Modelling that needs
a polarization-resolved scattering matrix, which is a second index on every
device, and it is not here. What is here applies the TE response to both axes,
so a device fed unpolarized light returns unpolarized light with the wrong answer
on one axis. Launch into one axis until that changes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..circuit import SMatrix
from ..component import BoolParam, Component, Param, PortType
from ..context import SimulationContext
from ..kernels import dispersion_to_beta2
from ..photonics import (
    SILICON_STRIP_NEFF,
    SILICON_STRIP_NEFF_TM,
    SILICON_STRIP_NGROUP,
    SILICON_STRIP_NGROUP_TM,
    coupled_waveguides,
    directional_coupler,
    free_spectral_range,
    mach_zehnder,
    mmi_coupler,
    resonance_linewidth,
    ring_resonator,
    straight_waveguide,
)
from ..signals import (
    Band,
    NoiseBin,
    NoiseShape,
    OpticalSignal,
    Signal,
    joined_accumulated_gvd,
    joined_nonlinear_history,
    joined_walkoff,
)
from ..units import C_LIGHT, frequency_to_wavelength, wavelength_to_frequency

#: Fewest points a noise bin is averaged over. A bin is flat and the response is
#: not, so what survives is the *mean* power transmission across it, and that mean
#: has to be integrated rather than read at a point.
MIN_NOISE_POINTS = 4096

#: Most. At one point per 8 kHz of a 700 GHz period this resolves a resonance
#: down to about 90 MHz — a loaded Q of two million, which is a very good ring —
#: and costs 0.35 s. Past that the integral is quietly under-resolved rather than
#: wrong by a little, so the ceiling is stated here instead of being discovered.
MAX_NOISE_POINTS = 65536

#: Samples across the narrowest feature. Measured: the mean is converged to four
#: digits at 2.7 and unchanged from 5 upward, so 8 is comfortable rather than
#: hopeful.
POINTS_PER_LINEWIDTH = 8


def average_power_response(
    bin_: NoiseBin,
    response: Callable[[np.ndarray], np.ndarray],
    *,
    period: float | None = None,
    resolution: float | None = None,
) -> float:
    """Mean power transmission across one noise bin.

    **Reading a resonator at one frequency would be worse than useless.** ASE
    spans terahertz and a ring's comb repeats every few hundred gigahertz, so the
    value at the bin's centre is whatever that frequency happened to land on — a
    resonance or the flat between two — and the answer swings by the full
    extinction depending on a parameter nobody thought was involved. What an
    amplifier's noise meets is the average.

    Two things make that average trustworthy, and both are about *resolution*.

    ``period`` shrinks the span that has to be covered. The mean of a periodic
    response over many periods is its mean over one, so a comb is integrated over
    a single free spectral range at the bin's centre — which, at a fixed budget
    of points, is as many times finer as the bin was periods wide.

    ``resolution`` sets the budget. It is the narrowest feature the response has
    — a resonance's linewidth — and without it a fixed point count silently fails
    on a high-Q device. A ring 116 MHz wide inside a 714 GHz period, averaged at
    4096 points, steps 174 MHz at a time and strides over its own resonance:
    against a converged 2.44e-4 it returns 3.13e-4 when the window happens to sit
    on the resonance and 2.14e-4 when it sits on a real amplifier's band instead.
    **Which way it is wrong depends on where the bin was**, which is what makes an
    under-resolved integral worse than a merely inaccurate one. Sampling the whole
    4 THz bin at the same budget returns 4.81e-4, 97 % high. All three are
    measured in ``tests/test_photonics.py``.
    """
    centre, offsets, _ = _noise_grid(bin_, period=period, resolution=resolution)
    return float(np.mean(np.abs(response(centre + offsets)) ** 2))


def _noise_grid(
    bin_: NoiseBin, *, period: float | None, resolution: float | None
) -> tuple[float, np.ndarray, float | None]:
    """Where a response is sampled across a bin: ``(centre, offsets, repeat)``.

    One grid for the average and for the shape, so that the shape's mean is the
    average bit for bit and a bin's ``psd_x`` means the same thing whether or not
    it carries one. ``repeat`` is the period when the grid covers one period
    standing for many, and ``None`` when it covers the whole bin.
    """
    span = bin_.f_end - bin_.f_start
    periodic = period is not None and 0.0 < period < span
    width = period if (period is not None and periodic) else span

    points = MIN_NOISE_POINTS
    if resolution is not None and resolution > 0.0:
        wanted = int(np.ceil(POINTS_PER_LINEWIDTH * width / resolution))
        points = int(np.clip(wanted, MIN_NOISE_POINTS, MAX_NOISE_POINTS))

    offsets = np.linspace(-0.5, 0.5, points, endpoint=False) * width
    centre = 0.5 * (bin_.f_start + bin_.f_end)
    return centre, offsets, (width if periodic else None)


#: Relative spread below which a sampled response counts as flat. A waveguide or
#: a coupler has a constant magnitude and differs from it only in the last digit
#: of a complex exponential; giving those a shape would store thousands of ones
#: and change nothing but the memory.
FLAT_TOLERANCE = 1e-9


def _shape_noise(
    bin_: NoiseBin,
    response: Callable[[np.ndarray], np.ndarray],
    response_y: Callable[[np.ndarray], np.ndarray] | None,
    *,
    period: float | None,
    resolution: float | None,
) -> NoiseBin:
    """One noise bin after a response: scaled by its mean, and shaped by its variation.

    **The mean is what this used to return, and it is still exactly that.** The
    shape is the part that was being thrown away: a ring passes its resonance's
    ASE almost whole and the space between its teeth almost not at all, and a
    flat bin carrying the average told every reader at the carrier that two
    percent had survived. See :class:`~maiman.signals.NoiseShape`.

    A shape already carried in from upstream multiplies in. It can stay on a
    one-period grid only if it repeats on the same period; otherwise the whole
    bin is sampled, since the product of two combs with different periods is not
    periodic in either.
    """
    incoming = bin_.shape
    keep = period if (incoming is None or incoming.period == period) else None
    centre, offsets, repeat = _noise_grid(bin_, period=keep, resolution=resolution)
    frequencies = centre + offsets

    power_x = np.abs(response(frequencies)) ** 2
    power_y = power_x if response_y is None else np.abs(response_y(frequencies)) ** 2
    if incoming is not None:
        carried_x, carried_y = incoming.on(frequencies)
        power_x = power_x * carried_x
        power_y = power_y * carried_y

    factor_x = float(np.mean(power_x))
    factor_y = factor_x if (response_y is None and incoming is None) else float(np.mean(power_y))

    def varies(power: np.ndarray, mean: float) -> bool:
        return mean > 0.0 and float(np.ptp(power)) > FLAT_TOLERANCE * mean

    if not (varies(power_x, factor_x) or varies(power_y, factor_y)):
        return replace(bin_, psd_x=bin_.psd_x * factor_x, psd_y=bin_.psd_y * factor_y, shape=None)

    shape = NoiseShape(
        centre=centre,
        offsets=offsets,
        weight_x=power_x / factor_x if factor_x > 0.0 else np.ones_like(power_x),
        weight_y=power_y / factor_y if factor_y > 0.0 else np.ones_like(power_y),
        period=repeat,
    )
    return replace(bin_, psd_x=bin_.psd_x * factor_x, psd_y=bin_.psd_y * factor_y, shape=shape)


def apply_response(
    signal: OpticalSignal,
    response: Callable[[np.ndarray], np.ndarray],
    *,
    response_y: Callable[[np.ndarray], np.ndarray] | None = None,
    period: float | None = None,
    resolution: float | None = None,
    accumulated_gvd: float | None = None,
) -> OpticalSignal:
    """Multiply every band's spectrum by ``response``, and scale and shape the noise by it.

    ``response`` is called with *absolute* optical frequencies, so a device knows
    where in the spectrum it is being asked about — which is what makes a ring
    resonate at the wavelengths it should rather than at the ones the sampling
    grid happens to start at.

    **``response_y`` is what makes a block birefringent.** Left out, one response
    is applied to both field components, which says the device treats the two
    polarizations identically — true of a fibre and false of every strip
    waveguide ever fabricated. Given, ``Ex`` gets ``response`` and ``Ey`` gets
    ``response_y``, and a device can resonate at two sets of wavelengths.

    The axis mapping is a modelling assumption and is stated rather than implied:
    **``Ex`` is the chip's TE mode and ``Ey`` its TM**, which says the die is
    aligned to the signal's own x axis. A real coupling into a chip is through a
    grating or an edge coupler with its own alignment and its own extinction, and
    neither is modelled here.
    """
    bands: list[Band] = []
    for band in signal.bands:
        absolute = band.f0 + np.fft.fftfreq(band.num_samples, d=1.0 / band.fs)
        transfer = response(absolute)
        transfer_y = transfer if response_y is None else response_y(absolute)
        bands.append(
            replace(
                band,
                Ex=np.fft.ifft(np.fft.fft(band.Ex.astype(np.complex128)) * transfer).astype(
                    band.Ex.dtype
                ),
                Ey=np.fft.ifft(np.fft.fft(band.Ey.astype(np.complex128)) * transfer_y).astype(
                    band.Ey.dtype
                ),
            )
        )

    noise = [
        _shape_noise(bin_, response, response_y, period=period, resolution=resolution)
        for bin_ in signal.noise
    ]

    return OpticalSignal(
        bands=tuple(bands),
        noise=tuple(noise),
        accumulated_gvd=(signal.accumulated_gvd if accumulated_gvd is None else accumulated_gvd),
        walkoff=signal.walkoff,
        nonlinear_history=signal.nonlinear_history,
    )


def port_response(
    matrix_for: Callable[[np.ndarray], SMatrix], output: str, input_: str
) -> Callable[[np.ndarray], np.ndarray]:
    """The transfer function from one port of a solved circuit to another."""

    def response(frequencies: np.ndarray) -> np.ndarray:
        return matrix_for(frequencies).transmission(output, input_)

    return response


def solve_once(build: Callable[[np.ndarray], SMatrix]) -> Callable[[np.ndarray], SMatrix]:
    """Wrap a circuit builder so one grid is solved once, not once per output port.

    A block with two outputs asks its circuit the same question twice — the
    scattering matrix already contains every port's answer — and for a ring that
    question is a linear solve per frequency. Keyed on the grid's bytes rather
    than on its identity, because the caller builds a fresh array each time and
    an identity check would never hit.
    """
    cache: dict[bytes, SMatrix] = {}

    def solved(frequencies: np.ndarray) -> SMatrix:
        key = np.ascontiguousarray(frequencies, dtype=np.float64).tobytes()
        if key not in cache:
            cache[key] = build(frequencies)
        return cache[key]

    return solved


#: Most points a spectrum is computed on. A grating's ripple and a ring's
#: resonances are resolved long before this, and some devices solve modes at
#: every call, so it is a ceiling on the wait rather than on the physics.
MAX_SPECTRUM_POINTS = 4001


@dataclass(frozen=True)
class ScatteringSpectrum:
    """A device's scattering matrix across a wavelength window, and what it means.

    ``s[k, i, j]`` is the amplitude from port ``ports[j]`` to port ``ports[i]``
    at ``wavelengths[k]``. The rest is read off it: power in decibels, phase,
    and the group delay ``-d phi / d omega`` -- the quantity a grating's
    dispersion and a ring's slow light are both made of, which a power trace
    alone does not show.

    ``shifted`` is the same matrix a hair higher in frequency, ``step`` [Hz]
    above each point, and it is what the group delay is taken from. Unwrapping
    the sampled phase and differencing it is the obvious way and it is wrong
    whenever a device delays by more than half a period of the grid spacing: a
    straight waveguide's 14 ps across 201 points of 100 nm moves its phase 5.5
    rad a step, and the unwrap turned that into -1 ps. A local derivative has
    no such limit.
    """

    ports: tuple[str, ...]
    wavelengths: np.ndarray
    s: np.ndarray
    shifted: np.ndarray
    step: np.ndarray

    def pairs(self, floor: float = 1e-9) -> list[tuple[str, str]]:
        """``(to, from)`` for every entry that is not identically zero across the window."""
        found = []
        for j, source in enumerate(self.ports):
            for i, target in enumerate(self.ports):
                if float(np.max(np.abs(self.s[:, i, j]))) > floor:
                    found.append((target, source))
        return found

    def entry(self, to: str, source: str) -> np.ndarray:
        return np.asarray(self.s[:, self.ports.index(to), self.ports.index(source)])

    def power_db(self, to: str, source: str, floor_db: float = -100.0) -> np.ndarray:
        power = np.abs(self.entry(to, source)) ** 2
        return np.asarray(np.maximum(10.0 * np.log10(np.maximum(power, 1e-300)), floor_db))

    def phase(self, to: str, source: str) -> np.ndarray:
        """Unwrapped along increasing frequency, returned in wavelength order [rad]."""
        order = np.argsort(C_LIGHT / self.wavelengths)
        unwrapped = np.empty(self.wavelengths.size)
        unwrapped[order] = np.unwrap(np.angle(self.entry(to, source)[order]))
        return unwrapped

    def group_delay(self, to: str, source: str, *, depth_db: float = 40.0) -> np.ndarray:
        """``-d phi / d omega`` [s], in wavelength order; NaN where it means nothing.

        Where an entry falls ``depth_db`` below its own peak -- a grating's
        reflection between its sidelobes, a ring's through port on resonance --
        its phase is the phase of almost nothing and jumps by pi across every
        zero, and the derivative of that is a spike, not a delay. Those points
        are left undefined rather than drawn as a delay nobody could measure.
        """
        i, j = self.ports.index(to), self.ports.index(source)
        with np.errstate(divide="ignore", invalid="ignore"):
            turn = np.angle(self.shifted[:, i, j] / self.s[:, i, j])
        delay = -turn / (2.0 * np.pi * self.step)
        power = self.power_db(to, source, floor_db=-400.0)
        return np.where(power < float(np.max(power)) - depth_db, np.nan, delay)


class ScatteringDevice(Component):
    """A block whose physics *is* a scattering matrix, and which will hand it over.

    Every photonic block here already builds one and then reduces it to a
    transfer function between two ports, because that is what a link simulation
    can propagate. A circuit wants the matrix itself: the whole point of
    :meth:`maiman.circuit.Circuit.solve` is that a ring's feedback is not a chain
    of transfer functions, so handing it a port-to-port response would be
    handing it the answer to a different question.

    Public because something outside this module needs it — building a circuit
    from a layout netlist, in :mod:`maiman.netlist` — and reaching into a private
    method from another module is how two things come to disagree about what it
    means.
    """

    abstract = True
    spectral = True

    def spectral_window(self) -> tuple[float, float]:
        """The wavelengths [m] its spectrum is worth looking at by default.

        The C and L bands' neighbourhood unless a device knows better: a grating
        knows where its line is, a ring how far apart its resonances sit. Only a
        default -- the studio lets the window be moved anywhere.
        """
        return 1.5e-6, 1.6e-6

    def spectrum(
        self,
        low: float | None = None,
        high: float | None = None,
        *,
        points: int = 801,
        polarization: str = "te",
    ) -> ScatteringSpectrum:
        """The scattering matrix across ``[low, high]`` [m], evenly in wavelength.

        Either end left out comes from :meth:`spectral_window`. This is what the
        studio's S-matrix pane plots, and a script can call it the same way.
        """
        default_low, default_high = self.spectral_window()
        lo = default_low if low is None else low
        hi = default_high if high is None else high
        if not 0.0 < lo < hi:
            raise ValueError(
                f"a window runs from a shorter wavelength to a longer, got {lo}..{hi} m"
            )
        if not 2 <= points <= MAX_SPECTRUM_POINTS:
            raise ValueError(f"points must be between 2 and {MAX_SPECTRUM_POINTS}, got {points}")
        if polarization not in ("te", "tm"):
            raise ValueError(f"polarization is 'te' or 'tm', got {polarization!r}")
        wavelengths = np.linspace(lo, hi, points)
        frequencies = C_LIGHT / wavelengths
        # One part in ten million: far below any feature a device has, far above
        # rounding, and small enough that a delay of microseconds still turns
        # the phase by less than a half turn across it. Both grids go through
        # one call, so a device that interpolates a mode table sees one table.
        step = frequencies * 1e-7
        matrix = self.scattering_matrix(
            np.concatenate([frequencies, frequencies + step]), polarization=polarization
        )
        both = np.asarray(matrix.s)
        return ScatteringSpectrum(
            ports=tuple(matrix.ports),
            wavelengths=wavelengths,
            s=both[:points],
            shifted=both[points:],
            step=step,
        )

    def scattering_matrix(self, frequencies: np.ndarray, *, polarization: str = "te") -> SMatrix:
        """This device's scattering matrix on a frequency grid [Hz]."""
        grid = np.asarray(frequencies, dtype=np.float64)
        if grid.ndim != 1:
            raise ValueError(f"frequencies must be 1-D, got {grid.ndim}-D")
        if grid.size == 0:
            raise ValueError("a scattering matrix needs at least one frequency")
        return self._matrix_factory(polarization)(grid)

    def _matrix_factory(
        self, polarization: str = "te"
    ) -> Callable[[np.ndarray], SMatrix]:  # pragma: no cover - overridden
        raise NotImplementedError


class _Photonic(ScatteringDevice):
    """Shared parameters of the integrated blocks: the waveguide they are made of.

    Not a block itself. The three devices below all reduce to lengths of the same
    waveguide, so the indices, the loss and the dispersion are declared once here
    rather than three times with three chances to disagree.
    """

    abstract = True
    category = "Photonic IC"

    reference_wavelength = Param(
        1550.0,
        unit="nm",
        min=1200.0,
        max=1700.0,
        doc="Wavelength the indices are quoted at",
        group="Guided mode",
    )
    n_eff = Param(
        SILICON_STRIP_NEFF,
        unit="",
        min=1.0,
        max=5.0,
        doc="Effective index: sets the phase",
        group="Guided mode",
    )
    n_group = Param(
        SILICON_STRIP_NGROUP,
        unit="",
        min=1.0,
        max=10.0,
        doc="Group index: sets the delay, and a ring's free spectral range",
        group="Guided mode",
    )
    propagation_loss = Param(
        2.0,
        unit="dB/cm",
        min=0.0,
        doc="Waveguide loss; 2 dB/cm is a typical silicon strip",
        group="Guided mode",
    )
    dispersion = Param(
        0.0,
        unit="ps/nm/km",
        doc="Waveguide dispersion D; negligible below a millimetre",
        group="Guided mode",
    )

    #: Off by default, and declared as an idealisation the way ``saturate`` is on
    #: the EDFA. A strip waveguide is strongly birefringent and modelling it as
    #: though it were not is a *choice*; what is not acceptable is making that
    #: choice silently. Turning it on changes the numbers of any link that has a
    #: photonic block in it, which is the point of it being a flag someone throws
    #: rather than a default that moves under an existing project.
    birefringent = BoolParam(False, doc="Give TM its own indices instead of TE's", group="TM mode")
    n_eff_tm = Param(
        SILICON_STRIP_NEFF_TM,
        unit="",
        min=1.0,
        max=5.0,
        doc="Effective index of the TM mode; ignored unless birefringent",
        group="TM mode",
    )
    n_group_tm = Param(
        SILICON_STRIP_NGROUP_TM,
        unit="",
        min=1.0,
        max=10.0,
        doc="Group index of the TM mode; ignored unless birefringent",
        group="TM mode",
    )

    def reference_frequency(self) -> float:
        """The frequency the indices are quoted at [Hz]."""
        return wavelength_to_frequency(self.si("reference_wavelength"))

    def _waveguide_kwargs(self, polarization: str = "te") -> dict[str, Any]:
        """The waveguide one polarization sees.

        Loss and dispersion are shared. A real strip has different numbers for
        both — TM overlaps the sidewalls less and the substrate more — but they
        are per-process and this library will not invent one: the two indices are
        what split the resonances, and they are what is offered. A fitted set
        belongs in a PDK, where :mod:`maiman.pdk` already refuses to extrapolate
        it past the window it was fitted in.
        """
        transverse_magnetic = polarization == "tm" and bool(self.birefringent)
        return {
            "n_eff": self.n_eff_tm if transverse_magnetic else self.n_eff,
            "n_group": self.n_group_tm if transverse_magnetic else self.n_group,
            "reference_frequency": self.reference_frequency(),
            "dispersion": self.si("dispersion"),
            "loss_db_per_m": self.si("propagation_loss"),
        }

    def _polarization_factories(self) -> dict[str, Callable[[np.ndarray], SMatrix]]:
        """One solved-circuit factory per polarization this block distinguishes.

        Built once and handed round, because :func:`solve_once` caches on the
        factory it wraps: rebuilding one inside a loop over output ports would
        give every port a fresh empty cache and solve the same circuit again.

        A block that is not birefringent returns a single entry, and the TM field
        then goes through the same response TE does — which is the old behaviour,
        reached by not asking a second question rather than by asking it and
        discarding the answer.
        """
        factories = {"te": self._matrix_factory("te")}
        if self.birefringent:
            factories["tm"] = self._matrix_factory("tm")
        return factories

    @staticmethod
    def _paired_responses(
        factories: dict[str, Callable[[np.ndarray], SMatrix]], output: str, input_: str
    ) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray] | None]:
        """``(response for Ex, response for Ey or None)`` between two ports."""
        transverse_electric = port_response(factories["te"], output, input_)
        if "tm" not in factories:
            return transverse_electric, None
        return transverse_electric, port_response(factories["tm"], output, input_)


class Waveguide(_Photonic):
    """A length of on-chip waveguide: delay, phase and loss.

    The building block everything else on a die is made of, and on its own it is
    a delay line. At a group index of 4.20 a millimetre of silicon holds 14 ps —
    which is why an optical buffer is a spiral occupying square millimetres and
    still measured in nanoseconds.

    **It is the one block here that touches** ``accumulated_gvd``, because it is
    the one with an unambiguous length. A resonator's group delay is a strong
    function of frequency and calling any single number "the dispersion it added"
    would be a fiction; a straight waveguide's ``beta2 * L`` is exactly what the
    four-wave-mixing bookkeeping means by the term.
    """

    display_name = "Waveguide"

    length = Param(1000.0, unit="um", min=0.0, doc="Physical length")

    inputs = {"in": PortType.OPTICAL}
    outputs = {"out": PortType.OPTICAL}

    def group_delay(self) -> float:
        """Time to traverse the waveguide [s]."""
        return self.n_group * self.si("length") / C_LIGHT

    def run(self, ctx: SimulationContext, inputs: dict[str, Signal]) -> dict[str, Signal]:
        signal: OpticalSignal = inputs["in"]
        length = self.si("length")
        factories = self._polarization_factories()
        response, response_y = self._paired_responses(factories, "out", "in")

        beta2 = dispersion_to_beta2(
            self.si("dispersion"), frequency_to_wavelength(self.reference_frequency())
        )
        return {
            "out": apply_response(
                signal,
                response,
                response_y=response_y,
                accumulated_gvd=signal.accumulated_gvd + beta2 * length,
            )
        }

    def _matrix_factory(self, polarization: str = "te") -> Callable[[np.ndarray], SMatrix]:
        length = self.si("length")
        settings = self._waveguide_kwargs(polarization)
        return solve_once(lambda f: straight_waveguide(f, length=length, **settings))


class DirectionalCoupler(ScatteringDevice):
    """Two waveguides run close enough to trade power. The 2x2 splitter of a PIC.

    ``coupling`` is the *power* fraction that crosses over, so 0.5 is a 3 dB
    coupler and 0.0 is two waveguides passing without noticing each other. The
    cross path carries a quarter-wave of phase relative to the straight one,
    which is not a convention but the condition for the device to conserve
    energy; see :func:`maiman.photonics.directional_coupler`.

    The second input is off by default because most uses drive one. Turn it on
    (``DirectionalCoupler(second_input=True)``) to build an interferometer, where
    both inputs carrying something is the entire point.
    """

    display_name = "Directional Coupler"
    category = "Photonic IC"

    #: It used to inherit the waveguide parameters — ``n_eff``, ``n_group``,
    #: ``propagation_loss``, ``dispersion``, ``reference_wavelength`` — from
    #: :class:`_Photonic`, and **not one of them changed the matrix**. The model
    #: is a frequency-flat coupling ratio and an excess loss; there is no length
    #: in it for an index to act on. Five knobs in the inspector that move
    #: nothing is the one thing this interface is not allowed to do.
    #:
    #: A real coupler's ratio does drift with wavelength, and the honest way to
    #: say so is a fitted ``coupling`` from a PDK — see :mod:`maiman.pdk`, where
    #: ``dc_3db`` is 0.285 at 1500 nm and 0.675 at 1600. That is a number from a
    #: wafer, not an index this model could have used.
    retired_parameters = frozenset(
        {"n_eff", "n_group", "propagation_loss", "dispersion", "reference_wavelength"}
    )

    coupling = Param(0.5, unit="", min=0.0, max=1.0, doc="Power fraction crossing over")
    insertion_loss = Param(0.0, unit="dB", min=0.0, doc="Excess loss through the coupler")

    outputs = {"out1": PortType.OPTICAL, "out2": PortType.OPTICAL}

    def __init__(
        self, second_input: bool = False, *, label: str | None = None, **params: float
    ) -> None:
        super().__init__(label=label, **params)
        self.second_input = second_input
        self.inputs = {"in1": PortType.OPTICAL}
        if second_input:
            self.inputs["in2"] = PortType.OPTICAL

    def structural_config(self) -> dict[str, Any]:
        return {"second_input": self.second_input}

    def run(self, ctx: SimulationContext, inputs: dict[str, Signal]) -> dict[str, Signal]:
        matrix_for = self._matrix_factory()
        outputs: dict[str, Signal] = {}
        for out in ("out1", "out2"):
            contributions = [
                apply_response(inputs[in_], port_response(matrix_for, out, in_))
                for in_ in self.inputs
            ]
            outputs[out] = _sum_signals(contributions, where=f"{self.label}.{out}")
        return outputs

    def _matrix_factory(self, polarization: str = "te") -> Callable[[np.ndarray], SMatrix]:
        # ``polarization`` is accepted and ignored: this model is a coupling ratio
        # and an excess loss, with no waveguide in it for an index to act on. A
        # real one *is* polarization dependent -- TM is less confined and couples
        # harder -- and that number is per-process. See the note in `_Photonic`.
        coupling = self.coupling
        # Raw dB: si() on a dB parameter returns a linear power ratio, and the
        # model wants the decibels themselves.
        loss = self.insertion_loss
        return solve_once(
            lambda f: directional_coupler(f, coupling=coupling, insertion_loss_db=loss)
        )


class CoupledWaveguides(ScatteringDevice):
    """A directional coupler drawn by its length, not by its split ratio.

    :class:`DirectionalCoupler` takes the ratio as given. This one derives it:
    two guides whose even and odd supermodes differ in index by ``delta_n``
    exchange power as ``sin^2(pi delta_n L / lambda)``, so the length sets the
    ratio and the wavelength moves it. See
    :func:`maiman.photonics.coupled_waveguides`.
    """

    display_name = "Coupled Waveguides"
    category = "Photonic IC"

    length = Param(10.0, unit="um", min=0.0, doc="Length of the coupling section")
    delta_n = Param(
        0.04,
        unit="",
        min=1e-4,
        max=1.0,
        doc="Index difference between the even and odd supermodes; sets the coupling length",
    )
    insertion_loss = Param(0.0, unit="dB", min=0.0, doc="Excess loss through the coupler")

    inputs = {"in1": PortType.OPTICAL}
    outputs = {"out1": PortType.OPTICAL, "out2": PortType.OPTICAL}

    def run(self, ctx: SimulationContext, inputs: dict[str, Signal]) -> dict[str, Signal]:
        matrix_for = self._matrix_factory()
        return {
            out: apply_response(inputs["in1"], port_response(matrix_for, out, "in1"))
            for out in ("out1", "out2")
        }

    def _matrix_factory(self, polarization: str = "te") -> Callable[[np.ndarray], SMatrix]:
        # Like DirectionalCoupler, one polarisation: delta_n is a number per
        # process and per polarisation, and this block carries one of them.
        length = self.si("length")
        delta_n = self.delta_n
        loss = self.insertion_loss
        return solve_once(
            lambda f: coupled_waveguides(f, length=length, delta_n=delta_n, insertion_loss_db=loss)
        )


class MMI(ScatteringDevice):
    """A multimode interference coupler: the splitter a foundry actually ships.

    Widen a waveguide until it carries several modes, let them run, and at the
    right length their relative phases bring the field back as ``N`` copies of
    the input. There is no gap to control and no coupling length to hit, which
    is why an MMI survives a lithography process that would move a directional
    coupler's ratio by a decibel. The price is excess loss: the light that does
    not land in an image is radiated out of the guide.

    ``ports`` is the count *each side*, so 2 is the ubiquitous 2 x 2 and 4 is the
    splitter tree in a 90 degree hybrid. At 2 the matrix is identical to a 3 dB
    :class:`DirectionalCoupler`, factor of j included — the two devices really
    are the same scattering matrix, and the reason to reach for this one is what
    happens when fabrication moves, not what happens at nominal.

    What distinguishes an MMI from a box that divides power is the **phase
    between the images**, which is fixed by self-imaging and is what decides
    whether an interferometer built from two of them lands its light on the port
    you wanted. See :func:`maiman.photonics.mmi_phase_relations`.

    Inputs beyond the first are off by default, because most uses drive one.
    """

    display_name = "MMI Coupler"
    #: Not a :class:`_Photonic`, deliberately. Every other block in this module
    #: is made of a length of waveguide and takes its indices and its loss; an
    #: MMI is a lumped scattering matrix with no arm to have an index *of*.
    #: Inheriting them would put five knobs in the inspector that move nothing,
    #: which is the one thing this interface is not allowed to do.
    category = "Photonic IC"

    excess_loss = Param(0.2, unit="dB", min=0.0, doc="Light radiated rather than imaged")
    imbalance = Param(
        0.0, unit="dB", min=0.0, doc="Spread between the strongest and weakest output"
    )

    def __init__(
        self,
        ports: int = 2,
        *,
        driven: int = 1,
        label: str | None = None,
        **params: float,
    ) -> None:
        if ports < 1:
            raise ValueError(f"an MMI needs at least one port a side, got {ports}")
        if not 1 <= driven <= ports:
            raise ValueError(f"driven must be between 1 and ports ({ports}), got {driven}")
        super().__init__(label=label, **params)
        self.ports = ports
        self.driven = driven
        self.inputs = {f"in{k + 1}": PortType.OPTICAL for k in range(driven)}
        self.outputs = {f"out{k + 1}": PortType.OPTICAL for k in range(ports)}

    def structural_config(self) -> dict[str, Any]:
        return {"ports": self.ports, "driven": self.driven}

    def run(self, ctx: SimulationContext, inputs: dict[str, Signal]) -> dict[str, Signal]:
        matrix_for = self._matrix_factory()
        outputs: dict[str, Signal] = {}
        for out in self.outputs:
            contributions = [
                apply_response(inputs[in_], port_response(matrix_for, out, in_))
                for in_ in self.inputs
            ]
            outputs[out] = _sum_signals(contributions, where=f"{self.label}.{out}")
        return outputs

    def _matrix_factory(self, polarization: str = "te") -> Callable[[np.ndarray], SMatrix]:
        # ``polarization`` is accepted and ignored: this model is a coupling ratio
        # and an excess loss, with no waveguide in it for an index to act on. A
        # real one *is* polarization dependent -- TM is less confined and couples
        # harder -- and that number is per-process. See the note in `_Photonic`.
        ports, loss, imbalance = self.ports, self.excess_loss, self.imbalance
        return solve_once(
            lambda f: mmi_coupler(f, ports=ports, excess_loss_db=loss, imbalance_db=imbalance)
        )


class MachZehnderInterferometer(_Photonic):
    """Two couplers with two paths between them: the switch, the filter, the modulator.

    Not to be confused with :class:`~maiman.components.MachZehnderModulator`,
    which is the link-level device — a transfer function driven by a voltage,
    with an extinction ratio and a V_pi. This one is a *circuit*: two arms of
    real length on a real waveguide, solved as a scattering matrix, and its
    frequency response falls out rather than being declared.

    **The two knobs are not the same knob.** ``length_difference`` is path
    imbalance, and its phase grows with frequency — an unbalanced MZI is a filter
    whose free spectral range is ``c / (n_g dL)``, which is the interleaver in
    every WDM transmitter. ``phase_shift`` is a flat phase on the long arm, which
    is what a heater does, and it slides the comb sideways without changing its
    period. A balanced device has no FSR at all and is a pure switch: at zero it
    sends everything out the cross port, at pi everything out the bar port, and
    the sum is one at every setting in between.

    That last part is the whole reason a coupler's cross path carries a factor
    of j. Without it this device gains energy at one setting and loses it at
    another; see :func:`maiman.photonics.directional_coupler`.
    """

    display_name = "Mach-Zehnder Interferometer"

    arm_length = Param(100.0, unit="um", min=0.0, doc="Length of the shorter arm")
    length_difference = Param(
        0.0, unit="um", doc="Extra length on the long arm; what gives the filter its FSR"
    )
    phase_shift = Param(
        0.0, unit="rad", doc="Flat phase on the long arm — the heater, or the modulator"
    )
    splitter_coupling = Param(0.5, unit="", min=0.0, max=1.0, doc="Input coupler power ratio")
    combiner_coupling = Param(0.5, unit="", min=0.0, max=1.0, doc="Output coupler power ratio")
    insertion_loss = Param(0.0, unit="dB", min=0.0, doc="Excess loss in each coupler")

    outputs = {"out1": PortType.OPTICAL, "out2": PortType.OPTICAL}

    def __init__(
        self,
        second_input: bool = False,
        *,
        use_mmi: bool = False,
        label: str | None = None,
        **params: float,
    ) -> None:
        super().__init__(label=label, **params)
        self.second_input = second_input
        self.use_mmi = use_mmi
        self.inputs = {"in1": PortType.OPTICAL}
        if second_input:
            self.inputs["in2"] = PortType.OPTICAL

    def structural_config(self) -> dict[str, Any]:
        return {"second_input": self.second_input, "use_mmi": self.use_mmi}

    def free_spectral_range(self) -> float:
        """Spacing of the transmission peaks [Hz], or infinity if balanced.

        ``c / (n_g dL)`` — set by the *group* index, because what separates two
        resonances is a difference in delay and not a difference in phase. A
        balanced arm pair has no periodicity at all, and saying infinity beats
        dividing by zero.
        """
        difference = abs(self.si("length_difference"))
        return C_LIGHT / (self.n_group * difference) if difference else float("inf")

    def run(self, ctx: SimulationContext, inputs: dict[str, Signal]) -> dict[str, Signal]:
        factories = self._polarization_factories()
        outputs: dict[str, Signal] = {}
        for out in self.outputs:
            contributions = []
            for in_ in self.inputs:
                response, response_y = self._paired_responses(factories, out, in_)
                contributions.append(apply_response(inputs[in_], response, response_y=response_y))
            outputs[out] = _sum_signals(contributions, where=f"{self.label}.{out}")
        return outputs

    def _matrix_factory(self, polarization: str = "te") -> Callable[[np.ndarray], SMatrix]:
        settings = self._waveguide_kwargs(polarization)
        arm = self.si("arm_length")
        difference = self.si("length_difference")
        shift = self.si("phase_shift")
        splitter, combiner = self.splitter_coupling, self.combiner_coupling
        loss, use_mmi = self.insertion_loss, self.use_mmi
        return solve_once(
            lambda f: mach_zehnder(
                f,
                arm_length=arm,
                length_difference=difference,
                phase_shift=shift,
                splitter_coupling=splitter,
                combiner_coupling=combiner,
                use_mmi=use_mmi,
                insertion_loss_db=loss,
                **settings,
            )
        )


class RingResonator(_Photonic):
    """A loop of waveguide coupled to a bus: the filter, the delay, the modulator.

    The device an integrated photonic circuit is mostly made of. On resonance the
    circulating field builds up until what leaks back out balances what comes in;
    off resonance the loop is dark. That makes it a notch filter on the through
    port, a band-pass on the drop port, a delay line with a group delay a
    finesse-fold longer than its length, and — because silicon's index moves with
    carrier density — the basis of a modulator that fits in ten micrometres.

    **Three numbers set the behaviour.** The circumference sets the free spectral
    range through the *group* index, ``c / (n_g * L)``: 714 GHz for a 100 um
    silicon ring. The round-trip loss and the coupling together set the depth and
    the width, and the case worth knowing is **critical coupling** — when the
    coupling exactly matches the round-trip loss, the through port goes to zero,
    because the field coupled back out of the ring cancels the field that stayed
    on the bus. A 100 um ring at 3 dB/cm needs kappa = 0.0069 for that, and the
    notch measures 66 dB deep on a grid fine enough to find its floor.

    Under-coupling and over-coupling give the *same* notch depth on either side
    of that point, so a measured extinction does not identify a ring; the drop
    port and the linewidth do.

    ``drop_coupling`` adds the second bus and turns the notch into a channel
    filter. The ``add`` input, which is what makes it an add-drop multiplexer
    rather than a drop filter, is off unless asked for
    (``RingResonator(add_port=True)``).
    """

    display_name = "Ring Resonator"

    length = Param(100.0, unit="um", min=0.1, doc="Round-trip circumference")
    coupling = Param(0.05, unit="", min=0.0, max=1.0, doc="Power coupling to the input bus")
    drop_coupling = Param(
        0.0, unit="", min=0.0, max=1.0, doc="Power coupling to the drop bus; 0 is an all-pass ring"
    )

    outputs = {"through": PortType.OPTICAL, "drop": PortType.OPTICAL}

    def __init__(
        self, add_port: bool = False, *, label: str | None = None, **params: float
    ) -> None:
        super().__init__(label=label, **params)
        self.add_port = add_port
        self.inputs = {"in": PortType.OPTICAL}
        if add_port:
            self.inputs["add"] = PortType.OPTICAL

    def structural_config(self) -> dict[str, Any]:
        return {"add_port": self.add_port}

    def free_spectral_range(self) -> float:
        """Spacing between resonances [Hz]."""
        return free_spectral_range(self.si("length"), self.n_group)

    def spectral_window(self) -> tuple[float, float]:
        """Four free spectral ranges around the reference wavelength."""
        centre = self.si("reference_wavelength")
        span = 4.0 * centre**2 * self.free_spectral_range() / C_LIGHT
        return centre - span / 2.0, centre + span / 2.0

    def linewidth(self) -> float:
        """Full width at half depth of one resonance [Hz]."""
        return resonance_linewidth(
            self.si("length"),
            self.n_group,
            coupling=self.coupling,
            drop_coupling=self.drop_coupling,
            loss_db_per_m=self.si("propagation_loss"),
        )

    def finesse(self) -> float:
        """Free spectral range divided by linewidth: how many resonances fit in one."""
        width = self.linewidth()
        return float("inf") if width == 0.0 else self.free_spectral_range() / width

    def run(self, ctx: SimulationContext, inputs: dict[str, Signal]) -> dict[str, Signal]:
        factories = self._polarization_factories()
        # The comb repeats every free spectral range and its narrowest feature is
        # one resonance: the first says how far the noise average has to reach,
        # the second how finely. See `average_power_response`.
        # A birefringent ring is two combs on two periods, and a noise shape
        # repeated on one of them puts the other's teeth in the wrong places:
        # TM's ASE came out on TE's 714 GHz spacing instead of its own 789. Its
        # noise is sampled across the whole bin instead.
        period = None if self.birefringent else self.free_spectral_range()
        resolution = self.linewidth()
        outputs: dict[str, Signal] = {}
        for out in ("through", "drop"):
            contributions = []
            for in_ in self.inputs:
                response, response_y = self._paired_responses(factories, out, in_)
                contributions.append(
                    apply_response(
                        inputs[in_],
                        response,
                        response_y=response_y,
                        period=period,
                        resolution=resolution,
                    )
                )
            outputs[out] = _sum_signals(contributions, where=f"{self.label}.{out}")
        return outputs

    def _matrix_factory(self, polarization: str = "te") -> Callable[[np.ndarray], SMatrix]:
        settings = self._waveguide_kwargs(polarization)
        length = self.si("length")
        coupling, drop = self.coupling, self.drop_coupling
        return solve_once(
            lambda f: ring_resonator(
                f, length=length, coupling=coupling, drop_coupling=drop, **settings
            )
        )


def _sum_signals(signals: list[OpticalSignal], *, where: str) -> OpticalSignal:
    """Add two paths that arrive at the same port.

    **Bands add as fields and noise adds as power**, which is the same rule the
    rest of the engine follows and is not a detail: two coherent paths through an
    interferometer cancel, two independent spontaneous-emission densities do not.
    Adding the noise as fields would make a Mach-Zehnder appear to null its own
    amplifier's ASE, which is exactly the sort of result that looks like a
    discovery.
    """
    if len(signals) == 1:
        return signals[0]

    by_centre: dict[float, Band] = {}
    for signal in signals:
        for band in signal.bands:
            existing = by_centre.get(band.f0)
            if existing is None:
                by_centre[band.f0] = band
                continue
            if existing.num_samples != band.num_samples or existing.fs != band.fs:
                raise ValueError(
                    f"{where}: two paths carry a band at {band.f0 / 1e12:.6f} THz on "
                    f"different grids ({existing.num_samples} at {existing.fs:g} Hz "
                    f"and {band.num_samples} at {band.fs:g} Hz); they cannot be added"
                )
            by_centre[band.f0] = replace(
                existing, Ex=existing.Ex + band.Ex, Ey=existing.Ey + band.Ey
            )

    noise: list[NoiseBin] = []
    for signal in signals:
        noise.extend(signal.noise)

    return OpticalSignal(
        bands=tuple(by_centre[f0] for f0 in sorted(by_centre)),
        noise=tuple(noise),
        accumulated_gvd=joined_accumulated_gvd(signals, where=where),
        walkoff=joined_walkoff(signals, where=where),
        nonlinear_history=joined_nonlinear_history(signals, where=where),
    )
