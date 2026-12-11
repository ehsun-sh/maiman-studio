"""Photodetectors.

Model reference: G. P. Agrawal, *Fiber-Optic Communication Systems*, ch. 4
(photodetectors, avalanche gain, receiver noise).
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np

from ..component import BoolParam, Component, Param, PortType
from ..context import SimulationContext
from ..kernels import apply_group_delay
from ..signals import Band, ElectricalSignal, OpticalSignal, Signal, WalkoffHistory
from ..units import K_BOLTZMANN, Q_ELECTRON


def within_reach(offset: float, ctx: SimulationContext) -> bool:
    """Whether a beat at ``offset`` [Hz] lands inside what the sampled grid can hold.

    Half the sample rate, which is the grid's own Nyquist limit: a tone past it
    cannot be represented, and a receiver's electrical bandwidth is narrower than
    the grid it is simulated on anyway. On a WDM grid every neighbour is out of
    reach by an order of magnitude; two lasers 10 GHz apart are not.
    """
    return abs(offset) < ctx.sample_rate / 2.0


def delayed_field(band: Band, delay: float) -> tuple[np.ndarray, np.ndarray]:
    """A band's two field components, late by ``delay`` [s]."""
    return (
        apply_group_delay(band.Ex.astype(np.complex128), band.fs, delay),
        apply_group_delay(band.Ey.astype(np.complex128), band.fs, delay),
    )


def mutual_beat(
    bands: Sequence[Band], walkoff: WalkoffHistory, ctx: SimulationContext
) -> tuple[np.ndarray, np.ndarray]:
    """The cross terms a square-law detector adds between bands close enough to beat [W].

    ``|E_a + E_b|^2`` is the two powers plus ``2 Re(E_a E_b* exp(2j pi (f_a - f_b) t))``,
    per polarization -- so orthogonally polarized bands do not beat, and neither
    does a pair farther apart than :func:`within_reach`. Each field is taken late
    by its own walk-off first, because what beats is the two fields as they
    arrive: a laser beaten against a delayed copy of itself loses coherence as
    ``exp(-pi linewidth |delay|)``, which is how a delayed self-heterodyne
    measures a linewidth.

    **The beat's constant phase is the fibre's only where it was carried.** A
    span's carrier phase, ``beta(omega) L``, is divided out of every band along
    with its group delay, and it differs between wavelengths; so unless the spans
    were asked to carry it (``carry_carrier_phase``) the phase each tone starts at
    is the retarded frame's and not the fibre's. Two independent lasers have no
    fixed phase to get wrong; two wavelengths of one source, or a tone and its
    reference sent down different lengths, do. Carried, each field is turned by
    ``exp(-i phase)`` before the cross term is formed, so the tone comes out at
    ``phase_b - phase_a`` -- the difference of the two carriers' ``beta L``. What
    the walk-off fixes -- when each field arrives, and so how much of their phase
    noise the two still share -- is kept either way.
    """
    beat_x = np.zeros(ctx.num_samples, dtype=np.float64)
    beat_y = np.zeros(ctx.num_samples, dtype=np.float64)
    pairs = [(a, b) for a, b in combinations(bands, 2) if within_reach(a.f0 - b.f0, ctx)]
    if not pairs:
        return beat_x, beat_y
    fields: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for band in {id(band): band for pair in pairs for band in pair}.values():
        fields[band.f0] = delayed_field(band, walkoff.at(band.f0))
    time = ctx.time_axis()
    for a, b in pairs:
        (ax, ay), (bx, by) = fields[a.f0], fields[b.f0]
        tone = np.exp(
            2j * np.pi * (a.f0 - b.f0) * time
            - 1j * (walkoff.phase_at(a.f0) - walkoff.phase_at(b.f0))
        )
        beat_x += 2.0 * np.real(ax * np.conj(bx) * tone)
        beat_y += 2.0 * np.real(ay * np.conj(by) * tone)
    return beat_x, beat_y


class PINPhotodiode(Component):
    """PIN photodiode: square-law detection with shot and thermal noise.

    The mean photocurrent is ``I = M * (R * P + I_dark)``, with ``R`` the
    responsivity [A/W] and ``M`` the multiplication gain — unity here, and
    overridden by :class:`APDPhotodiode`. Two noise sources are added, both
    white over the simulated bandwidth ``B = fs / 2``:

    * **Shot noise**, variance ``2 * q * I_primary * M**2 * F * B``. It scales
      with the instantaneous current, so it is generated per sample rather than
      as a single constant — bright samples really are noisier than dark ones,
      which is why an eye diagram's rails have different thicknesses.
    * **Thermal (Johnson) noise**, variance ``4 * k * T * B / R_load``,
      independent of the received power.

    **Bands beat when they are close enough to.** A square law puts the cross
    term ``2 Re(E_a E_b*)`` at the two bands' frequency separation. On a channel
    grid that is hundreds of gigahertz, past anything the sampled grid can hold,
    and those bands add as powers -- genuinely rejected, not merely neglected.
    Two carriers closer than half the sample rate beat, and the tone is in the
    photocurrent: see :func:`mutual_beat`. ASE beats with the signal too, and
    that is modelled separately below.

    **When the bands did not arrive together.** Each band is an envelope in its
    own retarded frame, so summing them as they stand assumes they all arrived
    at once. A span makes that false — two wavelengths separate by ``D L
    dlambda`` — and where a fibre was asked to carry that walk-off, this is the
    end of the line for it: each band's field is delayed by what it accumulated
    before the powers are added. That is what turns a Fabry-Perot laser's mode
    partition, which cancels exactly in the sum at the laser, into noise here.

    **ASE beat noise.** A photodiode squares the field, so an ASE field arriving
    with the signal does not simply add its power: it beats. Writing
    ``i = R|E_s + E_n|**2`` gives a signal-spontaneous cross term and a
    spontaneous-spontaneous one, and on any amplified link the first dominates
    every other noise source in this class by orders of magnitude::

        var_sig_sp = 4 R**2 (P_x S_x + P_y S_y) B_e
        var_sp_sp  = 2 R**2 (S_x**2 + S_y**2) B_o B_e

    ``S`` is the one-sided ASE density per polarization at the signal's own
    frequency, which is why :meth:`OpticalSignal.noise_psd_at` exists — the
    integrated noise power is spread over the whole amplifier band and is the
    wrong number. The signal-spontaneous term is written per polarization so a
    signal on Y beats with Y's ASE and not with X's; ASE orthogonal to the signal
    contributes only to the spontaneous-spontaneous term, which is what a
    polarization filter in front of a receiver exploits.

    **The spontaneous-spontaneous term scales with the optical bandwidth, so
    something has to set it.** This diode integrates whatever ASE reaches it, and
    an unfiltered receiver on an eight-span link genuinely loses a factor of three
    in Q to spontaneous-spontaneous beating alone. That is a real result, not a
    modelling artefact, and it is why nobody builds one:
    :class:`~maiman.components.filters.OpticalFilter` belongs in front of this
    block on any amplified link. An earlier version of this class carried the
    passband as a parameter of its own, which was a stand-in for a component that
    did not exist yet; it does now, and two ways to express one piece of hardware
    would only drift apart.
    """

    display_name = "PIN Photodiode"
    category = "Receivers"

    responsivity = Param(
        0.8,
        unit="",
        min=0.0,
        doc="Responsivity R [A/W]. Typical: 0.8 to 1.0 A/W for InGaAs at 1550 nm",
    )
    dark_current = Param(
        0.0, unit="", min=0.0, doc="Dark current [A]. Typical: 1 to 10 nA for an InGaAs PIN"
    )
    load_resistance = Param(
        50.0,
        unit="",
        min=0.0,
        doc="Load resistance [ohm]. Typical: 50 ohm, or a TIA's transimpedance of a few kilohms",
        applies_when="thermal_noise",
        group="Noise",
    )
    temperature = Param(
        300.0,
        unit="",
        min=0.0,
        doc="Receiver temperature [K]. Typical: 300 K, room temperature",
        applies_when="thermal_noise",
        group="Noise",
    )
    shot_noise = BoolParam(True, doc="Add shot noise", group="Noise")
    thermal_noise = BoolParam(True, doc="Add thermal (Johnson) noise", group="Noise")
    ase_beat_noise = BoolParam(True, doc="Add signal-ASE and ASE-ASE beat noise", group="Noise")

    inputs = {"in": PortType.OPTICAL}
    outputs = {"out": PortType.ELECTRICAL}

    def multiplication(self) -> float:
        """Avalanche gain. Unity for a PIN, which has no multiplication region."""
        return 1.0

    def excess_noise_factor(self) -> float:
        """Excess noise from the randomness of multiplication. Unity for a PIN."""
        return 1.0

    def noise_bandwidth(self, ctx: SimulationContext) -> float:
        """Effective one-sided noise bandwidth [Hz] of the sampled representation."""
        return ctx.sample_rate / 2.0

    def optical_noise_bandwidth(self, signal: OpticalSignal, frequency: float) -> float:
        """Optical bandwidth the ASE actually reaches the diode through [Hz].

        The width of the noise bin the signal sits in, which is whatever the last
        filter in the line left behind. A diode has no wavelength selectivity of
        its own, so this is a question about the link and not about the detector.
        """
        covering = [b.bandwidth for b in signal.noise if b.f_start <= frequency < b.f_end]
        return max(covering) if covering else 0.0

    def received_noise_power(self, signal: OpticalSignal, frequency: float) -> float:
        """ASE power arriving with the signal [W].

        Density at the signal's frequency times the width it survives over, which
        is the same pair of numbers the beat terms use. Deriving the mean power
        and the beat variance from one source is deliberate: an early version
        took them from different places — the whole amplifier band for the power
        and a narrow filter for the beat — and that is not a conservative
        approximation but two different receivers averaged together. It put 2.4x
        too much noise in a space.
        """
        psd_x, psd_y, width = signal.flat_noise_at(frequency)
        shaped = signal.shaped_noise_covering(frequency)
        if psd_x == 0.0 and psd_y == 0.0 and not shaped:
            return signal.noise_power()
        # A shaped bin's density varies across it, so density-at-the-carrier times
        # width stops being its power. Its own total is exact, because a shape is
        # normalised to the mean the bin already carries.
        return (psd_x + psd_y) * width + sum(b.total_power() for b in shaped)

    def run(self, ctx: SimulationContext, inputs: dict[str, Signal]) -> dict[str, Signal]:
        signal: OpticalSignal = inputs["in"]

        walkoff = signal.walkoff
        if walkoff.conflict and walkoff.walked:
            raise ValueError(
                f"{self.label}: the bands arriving here do not agree on when they arrived, "
                f"and this detector would have to sum them: {walkoff.conflict}"
            )
        power_x = np.zeros(ctx.num_samples, dtype=np.float64)
        power_y = np.zeros(ctx.num_samples, dtype=np.float64)
        for band in signal.bands:
            # The *power* is delayed, not the field: this is each band's own
            # term, and what arrives late is its intensity envelope. The cross
            # terms between bands, which are fields, come after.
            # It is also the same operation :func:`maiman.laser.dispersed_power`
            # applies at the laser, which is what makes the two comparable rather
            # than merely similar -- squaring a delayed field instead would put
            # the sampling's own aliasing between them. Zero delay returns the
            # waveform itself, so a link that never asked a fibre to carry its
            # walk-off pays nothing and moves nothing.
            delay = walkoff.at(band.f0)
            px = np.abs(band.Ex.astype(np.complex128)) ** 2
            py = np.abs(band.Ey.astype(np.complex128)) ** 2
            power_x += apply_group_delay(px, band.fs, delay)
            power_y += apply_group_delay(py, band.fs, delay)
        # The cross terms, where there are any. Fields rather than powers; on a
        # link whose bands are all out of each other's reach they are zeros, and
        # adding them changes no bit of what this detector returned before.
        beat_x, beat_y = mutual_beat(signal.bands, walkoff, ctx)
        power_x += beat_x
        power_y += beat_y
        # The strongest band, not the first. A detector has no wavelength
        # selectivity, so "which channel is this" is decided by whatever survived
        # the last filter — and on a demultiplexed comb the first band in the list
        # is a suppressed neighbour a full channel spacing away. Reading the ASE
        # density there returns zero, because a filter has already clipped the
        # noise bins to its own passband, and the beat terms below then evaluate
        # to nothing at all. Silently: the link simply looks four times better
        # than its own OSNR allows.
        reference = (
            max(signal.bands, key=lambda b: b.average_power()).f0
            if signal.bands
            else (signal.noise[0].f_start if signal.noise else 0.0)
        )
        power = power_x + power_y + self.received_noise_power(signal, reference)

        gain = self.multiplication()
        primary = self.si("responsivity") * power + self.si("dark_current")
        current = gain * primary
        bandwidth = self.noise_bandwidth(ctx)

        if self.shot_noise:
            # Multiplication amplifies the signal by M and the shot noise power
            # by M**2 * F: that is exactly why an avalanche gain cannot be raised
            # without limit, and why an APD has an optimum gain rather than a
            # best one.
            shot_variance = (
                2.0
                * Q_ELECTRON
                * np.maximum(primary, 0.0)
                * gain**2
                * self.excess_noise_factor()
                * bandwidth
            )
            rng = ctx.rng(type(self).__name__, self.label, "shot")
            current = current + rng.normal(0.0, np.sqrt(shot_variance))

        if self.ase_beat_noise and signal.noise:
            responsivity = self.si("responsivity")
            # The density *at the carrier*, shapes included: signal-spontaneous
            # beating is the carrier against the ASE right beside it.
            psd_x, psd_y = signal.noise_psd_at(reference)
            flat_x, flat_y, flat_width = signal.flat_noise_at(reference)
            shaped = signal.shaped_noise_covering(reference)

            # Signal-spontaneous. Time-varying, because it rides on the
            # instantaneous power: a mark is noisier than a space, which is the
            # whole reason an amplified link's eye closes from the top.
            sig_sp = 4.0 * responsivity**2 * (power_x * psd_x + power_y * psd_y) * bandwidth
            # Spontaneous-spontaneous. Constant, and present even in a space. It is
            # the integral of the density squared, which a flat bin gives as
            # density squared times width and a shaped one has to integrate.
            sp_sp = 2.0 * responsivity**2 * (flat_x**2 + flat_y**2) * flat_width * bandwidth
            if shaped:
                squared = sum(sum(b.squared_density_integral()) for b in shaped)
                sp_sp = sp_sp + 2.0 * responsivity**2 * squared * bandwidth

            variance = np.maximum(sig_sp + sp_sp, 0.0) * gain**2 * self.excess_noise_factor()
            rng = ctx.rng(type(self).__name__, self.label, "ase-beat")
            current = current + rng.normal(0.0, np.sqrt(variance))

        if self.thermal_noise and self.si("load_resistance") > 0.0:
            thermal_variance = (
                4.0 * K_BOLTZMANN * self.si("temperature") * bandwidth / self.si("load_resistance")
            )
            rng = ctx.rng(type(self).__name__, self.label, "thermal")
            current = current + rng.normal(0.0, np.sqrt(thermal_variance), size=ctx.num_samples)

        return {
            "out": ElectricalSignal(
                samples=current.astype(ctx.real_dtype), fs=ctx.sample_rate, unit="A"
            )
        }


class APDPhotodiode(PINPhotodiode):
    """Avalanche photodiode: internal gain, bought with excess noise.

    An APD multiplies the primary photocurrent by ``M`` before any electronics
    see it, which lifts a weak signal above the thermal noise floor of the load.
    The multiplication is a random cascade, though, so it amplifies shot noise
    by more than ``M**2``::

        F(M) = k*M + (2 - 1/M) * (1 - k)

    with ``k`` the ionisation coefficient ratio — a material property, around
    0.02 for silicon and 0.3 to 0.5 for InGaAs at 1550 nm. Lower is better.

    Because the signal grows as ``M`` while shot noise grows as ``M**2 * F`` and
    thermal noise does not grow at all, there is an **optimum gain**, not a best
    one. Below it the receiver is thermal-limited and more gain helps; above it
    the multiplication noise it creates outweighs what it buys.

    At ``M = 1`` the excess noise factor is 1 and this reduces exactly to
    :class:`PINPhotodiode` — asserted in the test suite rather than assumed.
    """

    display_name = "APD Photodiode"
    category = "Receivers"

    gain = Param(
        10.0,
        unit="",
        min=1.0,
        doc="Avalanche multiplication factor M. Typical: 10 for InGaAs, up to 100 for silicon",
    )
    ionization_ratio = Param(
        0.3,
        unit="",
        min=0.0,
        max=1.0,
        doc=(
            "Ionisation coefficient ratio k; lower is quieter. Typical: 0.4 to 0.5 for InP "
            "multiplication, 0.2 for InAlAs, 0.02 for silicon"
        ),
    )

    def multiplication(self) -> float:
        return self.gain

    def excess_noise_factor(self) -> float:
        """``F(M) = k*M + (2 - 1/M)(1 - k)``, which is 1 at M = 1 for any k."""
        m = self.gain
        k = self.ionization_ratio
        return k * m + (2.0 - 1.0 / m) * (1.0 - k)
