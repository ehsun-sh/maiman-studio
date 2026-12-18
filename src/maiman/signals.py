"""Signal types carried between components.

The optical signal model is the single most consequential decision in the whole
engine, so the reasoning is spelled out here rather than left to the design doc.

**Why a list of bands.** A scalar centre frequency can represent exactly one
carrier. A 40-channel DWDM system spans several THz; sampling that as one band
would need a sample rate no machine can afford. Real system simulators therefore
carry a *set* of independently sampled bands, each with its own centre frequency,
and only merge them onto a common grid where physics forces it. Building this in
from the start costs almost nothing; retrofitting it means rewriting every block.

**Why noise is separate.** Amplifier ASE covers the whole amplifier bandwidth
while the signal occupies a small slice of it. Represented as samples, the noise
alone would dictate the sample rate. Carried as spectral bins with a power
spectral density, it costs a handful of floats and is only converted to samples
where a detector or a nonlinearity actually needs signal-noise beating.

**Field convention.** ``Ex`` and ``Ey`` are complex envelope amplitudes scaled so
that instantaneous power is ``|Ex|**2 + |Ey|**2`` in watts — i.e. the fields are
in units of sqrt(W). Average power is the mean of that over the time window.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .units import frequency_to_wavelength


def freeze(a: np.ndarray) -> np.ndarray:
    """Return a read-only view of ``a``.

    Signals are immutable: a block receives read-only inputs and returns new
    outputs. A WDM link holds hundreds of megabytes, so blocks that only change
    metadata share buffers instead of copying, and immutability is what makes
    that sharing safe.
    """
    view = a.view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True)
class Band:
    """One sampled band: the complex envelope in two orthogonal polarizations.

    ``Ex``/``Ey`` form the Jones vector. Sample ``k`` of the underlying optical
    field is ``Ex[k] * exp(2j*pi*f0*t_k)``; the envelope is what we store.
    """

    Ex: np.ndarray
    """X-polarization complex envelope [sqrt(W)], shape (N,)."""

    Ey: np.ndarray
    """Y-polarization complex envelope [sqrt(W)], shape (N,)."""

    f0: float
    """Band centre frequency [Hz]."""

    fs: float
    """Band sample rate [Hz]."""

    def __post_init__(self) -> None:
        if self.Ex.ndim != 1 or self.Ey.ndim != 1:
            raise ValueError(f"Ex and Ey must be 1-D, got {self.Ex.ndim}-D and {self.Ey.ndim}-D")
        if self.Ex.shape != self.Ey.shape:
            raise ValueError(
                f"Ex and Ey must have the same length, got {self.Ex.shape} and {self.Ey.shape}"
            )
        if not np.issubdtype(self.Ex.dtype, np.complexfloating):
            raise TypeError(f"Ex must be complex, got dtype {self.Ex.dtype}")
        if not np.issubdtype(self.Ey.dtype, np.complexfloating):
            raise TypeError(f"Ey must be complex, got dtype {self.Ey.dtype}")
        if self.f0 <= 0:
            raise ValueError(f"f0 must be positive, got {self.f0}")
        if self.fs <= 0:
            raise ValueError(f"fs must be positive, got {self.fs}")
        object.__setattr__(self, "Ex", freeze(self.Ex))
        object.__setattr__(self, "Ey", freeze(self.Ey))

    @property
    def num_samples(self) -> int:
        return int(self.Ex.shape[0])

    @property
    def wavelength(self) -> float:
        """Centre wavelength in vacuum [m]."""
        return frequency_to_wavelength(self.f0)

    @property
    def bandwidth(self) -> float:
        """Sampled bandwidth [Hz], i.e. the width of the represented spectrum."""
        return self.fs

    def average_power(self) -> float:
        """Mean power over the time window [W], summed over both polarizations."""
        px = float(np.mean(np.abs(self.Ex) ** 2))
        py = float(np.mean(np.abs(self.Ey) ** 2))
        return px + py

    def scale_amplitude(self, factor: float) -> Band:
        """Return a copy with both polarizations scaled by an *amplitude* factor.

        Power scales by ``factor**2``.
        """
        return replace(self, Ex=self.Ex * factor, Ey=self.Ey * factor)


#: Most samples any integral over a shaped bin will take. Enough to resolve a
#: resonance of a few megahertz across a measurement band, and a ceiling rather
#: than a count that grows without bound with the width being integrated.
MAX_SHAPE_SAMPLES = 262144


@dataclass(frozen=True, eq=False)
class NoiseShape:
    """How a noise bin's density varies across it, relative to the bin's mean.

    **Why a bin can have a shape at all.** A bin was flat by construction, and
    for an amplifier that is the truth: ASE is smooth across terahertz. It stops
    being true the moment the noise goes through anything wavelength-selective
    and narrower than the bin -- a ring's comb, a grating's reflection -- and a
    flat bin could then only carry the *average* of what survived. That average
    is right for total power and wrong for everything read at one frequency: a
    ring on resonance passes nearly all of the ASE at its carrier and almost none
    between its teeth, and the average says it passed two percent everywhere.
    An OSNR meter and a detector both read at the carrier.

    ``weight_x``/``weight_y`` are the power transmission on ``offsets`` (hertz
    from ``centre``), divided by their mean, so the bin's ``psd_x``/``psd_y``
    keep meaning the *mean* density and every total-power figure is unchanged.
    ``period`` is set when the shape repeats -- a comb sampled over one free
    spectral range stands for the whole bin -- and evaluation then wraps.
    """

    centre: float
    offsets: np.ndarray
    weight_x: np.ndarray
    weight_y: np.ndarray
    period: float | None = None

    def __post_init__(self) -> None:
        offsets = np.asarray(self.offsets, dtype=np.float64)
        weight_x = np.asarray(self.weight_x, dtype=np.float64)
        weight_y = np.asarray(self.weight_y, dtype=np.float64)
        if offsets.ndim != 1 or offsets.size < 2:
            raise ValueError("a noise shape needs at least two offsets")
        if weight_x.shape != offsets.shape or weight_y.shape != offsets.shape:
            raise ValueError("a noise shape needs one weight per offset, per polarization")
        if np.any(np.diff(offsets) <= 0.0):
            raise ValueError("noise shape offsets must be strictly increasing")
        if np.any(weight_x < 0.0) or np.any(weight_y < 0.0):
            raise ValueError("noise shape weights are power transmissions and cannot be negative")
        if self.period is not None and self.period <= 0.0:
            raise ValueError(f"period must be positive, got {self.period}")
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "weight_x", weight_x)
        object.__setattr__(self, "weight_y", weight_y)

    @property
    def step(self) -> float:
        """Spacing of the samples the shape was built on [Hz]."""
        return float(self.offsets[1] - self.offsets[0])

    def on(self, frequencies: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Relative weight at each absolute frequency [Hz], per polarization."""
        relative = np.asarray(frequencies, dtype=np.float64) - self.centre
        if self.period is not None:
            weight_x = np.interp(relative, self.offsets, self.weight_x, period=self.period)
            weight_y = np.interp(relative, self.offsets, self.weight_y, period=self.period)
        else:
            weight_x = np.interp(relative, self.offsets, self.weight_x)
            weight_y = np.interp(relative, self.offsets, self.weight_y)
        return weight_x, weight_y

    def __repr__(self) -> str:
        repeat = f", period={self.period:.6g}" if self.period is not None else ""
        return f"NoiseShape({self.offsets.size} samples about {self.centre:.6g} Hz{repeat})"


@dataclass(frozen=True)
class NoiseBin:
    """Spectrally-resolved noise power, carried outside the sampled bands.

    ``psd_x``/``psd_y`` are one-sided power spectral densities per polarization
    [W/Hz]. They are the density across ``[f_start, f_end)`` when the bin is
    flat, and its *mean* when the bin carries a :class:`NoiseShape` -- which is
    what noise acquires by passing through a ring, an interferometer or a
    grating, and what lets a density be read correctly at one frequency.
    """

    f_start: float
    f_end: float
    psd_x: float
    psd_y: float
    shape: NoiseShape | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.f_end <= self.f_start:
            raise ValueError(f"f_end must exceed f_start, got [{self.f_start}, {self.f_end})")
        if self.psd_x < 0 or self.psd_y < 0:
            raise ValueError(f"PSD must be non-negative, got ({self.psd_x}, {self.psd_y})")

    @property
    def bandwidth(self) -> float:
        return self.f_end - self.f_start

    def total_power(self) -> float:
        """Integrated noise power in this bin [W], both polarizations.

        Unchanged by a shape, because a shape is normalised to mean one: the
        power a ring removes from a bin is already in ``psd_x``.
        """
        return (self.psd_x + self.psd_y) * self.bandwidth

    def scale_power(self, factor: float) -> NoiseBin:
        """Return a copy with the PSD scaled by a *power* factor."""
        return replace(self, psd_x=self.psd_x * factor, psd_y=self.psd_y * factor)

    def density_at(self, frequency: float) -> tuple[float, float]:
        """Density at one frequency [W/Hz per polarization]; zero outside the bin."""
        if not self.f_start <= frequency < self.f_end:
            return 0.0, 0.0
        if self.shape is None:
            return self.psd_x, self.psd_y
        weight_x, weight_y = self.shape.on(np.array([frequency]))
        return self.psd_x * float(weight_x[0]), self.psd_y * float(weight_y[0])

    def _mean_weights(self, low: float, high: float) -> tuple[float, float]:
        """Mean shape weight across ``[low, high)``, which must lie inside the bin."""
        if self.shape is None:
            return 1.0, 1.0
        width = high - low
        count = int(np.clip(np.ceil(4.0 * width / self.shape.step), 64, MAX_SHAPE_SAMPLES))
        midpoints = low + (np.arange(count) + 0.5) * (width / count)
        weight_x, weight_y = self.shape.on(midpoints)
        return float(np.mean(weight_x)), float(np.mean(weight_y))

    def power_between(self, low: float, high: float) -> tuple[float, float]:
        """Noise power this bin puts into ``[low, high)`` [W per polarization]."""
        lo, hi = max(low, self.f_start), min(high, self.f_end)
        if hi <= lo:
            return 0.0, 0.0
        width = hi - lo
        if self.shape is None:
            return self.psd_x * width, self.psd_y * width
        mean_x, mean_y = self._mean_weights(lo, hi)
        return self.psd_x * mean_x * width, self.psd_y * mean_y * width

    def squared_density_integral(self) -> tuple[float, float]:
        """``integral of psd**2 df`` over the bin [W**2/Hz per polarization].

        What spontaneous-spontaneous beating is made of. For a flat bin it is
        ``psd**2 * bandwidth``; a shaped one weights by the shape squared, which
        is larger than the shape's mean squared -- the same noise concentrated in
        narrower teeth beats with itself harder.
        """
        if self.shape is None:
            return self.psd_x**2 * self.bandwidth, self.psd_y**2 * self.bandwidth
        period = self.shape.period
        span = period if period is not None and period < self.bandwidth else self.bandwidth
        centre = 0.5 * (self.f_start + self.f_end)
        count = int(np.clip(np.ceil(4.0 * span / self.shape.step), 64, MAX_SHAPE_SAMPLES))
        midpoints = centre - 0.5 * span + (np.arange(count) + 0.5) * (span / count)
        weight_x, weight_y = self.shape.on(midpoints)
        return (
            self.psd_x**2 * float(np.mean(weight_x**2)) * self.bandwidth,
            self.psd_y**2 * float(np.mean(weight_y**2)) * self.bandwidth,
        )

    def clip(self, start: float, end: float, factor: float = 1.0) -> NoiseBin | None:
        """This bin restricted to ``[start, end)`` and scaled, or ``None`` if nothing is left.

        A flat bin keeps its density. A shaped one keeps its density *at every
        frequency*: the mean over the narrower range is not the mean over the
        whole bin, so the mean density is recomputed and the shape renormalised
        around it, rather than the old mean being carried onto a range it does
        not describe.
        """
        lo, hi = max(start, self.f_start), min(end, self.f_end)
        if hi <= lo:
            return None
        if self.shape is None:
            return replace(
                self, f_start=lo, f_end=hi, psd_x=self.psd_x * factor, psd_y=self.psd_y * factor
            )
        mean_x, mean_y = self._mean_weights(lo, hi)
        old = self.shape
        shape = NoiseShape(
            centre=old.centre,
            offsets=old.offsets,
            weight_x=old.weight_x / mean_x if mean_x > 0.0 else np.ones_like(old.weight_x),
            weight_y=old.weight_y / mean_y if mean_y > 0.0 else np.ones_like(old.weight_y),
            period=old.period,
        )
        return replace(
            self,
            f_start=lo,
            f_end=hi,
            psd_x=self.psd_x * factor * mean_x,
            psd_y=self.psd_y * factor * mean_y,
            shape=shape,
        )


def joined_accumulated_gvd(signals: Sequence[OpticalSignal], *, where: str) -> float:
    """The path history of several optical inputs joined into one, or a refusal.

    :attr:`OpticalSignal.accumulated_gvd` describes a path, and a block that
    merges two inputs is being handed two paths. When they are the same path —
    which is every comb built out of lasers and modulators, since none of them
    has travelled any fibre — there is nothing to decide. When they are not,
    there is no single answer, and the honest thing is to say so rather than to
    pick one: the four-wave mixing products of channels that came the long way
    have rotated away from their pumps and the newly added channel's have not,
    and one number cannot hold both.

    Signals with no bands are ignored, because an empty arm carries no history to
    disagree about.
    """
    values = [signal.accumulated_gvd for signal in signals if signal.bands]
    if not values:
        return 0.0
    spread = max(values) - min(values)
    scale = max(abs(value) for value in values)
    if spread > 1e-9 * scale:
        raise ValueError(
            f"{where}: the inputs have travelled different amounts of fibre — accumulated "
            f"GVD {min(values):.4g} and {max(values):.4g} s². Four-wave mixing needs one path "
            f"history to say how far a product has rotated from its pumps, and a join like this "
            f"has two. Combine the channels before the fibre, or give the spans downstream "
            f"four_wave_mixing=False."
        )
    return values[0]


@dataclass(frozen=True)
class KerrHistory:
    """How far each carrier has been turned by the Kerr effect along its path [rad].

    The nonlinear counterpart of :attr:`OpticalSignal.accumulated_gvd`. Self- and
    cross-phase modulation turn every carrier by ``gamma`` times the power that
    modulates it, and a four-wave mixing product and the pumps driving it are
    turned by different amounts -- so a product generated in one span and one
    generated in the next differ by that walk as well as by the dispersion.

    ``carriers`` holds ``(f0, x, y)``: the angle, per axis, the split-step has
    turned that carrier by, in the sense it applies it (``exp(-i angle)``).
    ``weak`` is the angle a weak carrier on the same path would have been turned
    by -- the cross-phase of everything else -- which is what a mixing product at
    a new frequency has been turned by, and what a carrier arriving without an
    entry is taken to have been. A fresh signal is all zeros.

    ``conflict`` is set when two paths with different histories were joined. It
    is not refused there, because nothing needs the history until a span asks
    for its pumps' phase -- and that span refuses, naming the join.

    ``weak_matrix``, when the polarizations are coupled and every band is in
    one state, is the weak carrier's accumulated Kerr matrix ``W``, as
    ``(W_xx, W_yy, Re W_xy, Im W_xy)``: a neighbour at 45 degrees turns a weak
    carrier by an angle that depends on the carrier's own state, ``q^H W q``,
    which two per-axis angles cannot say. Its diagonal is ``weak``. Empty
    otherwise.
    """

    carriers: tuple[tuple[float, float, float], ...] = ()
    weak: tuple[float, float] = (0.0, 0.0)
    conflict: str = ""
    weak_matrix: tuple[float, ...] = ()

    def at(self, f0: float, rtol: float = 1e-9) -> tuple[float, float]:
        """The ``(x, y)`` angle of the carrier at ``f0``, or the weak carrier's if none."""
        for centre, x, y in self.carriers:
            if abs(centre - f0) <= rtol * f0:
                return x, y
        return self.weak

    def angle_in(self, f0: float, state: Any, rtol: float = 1e-9) -> float:
        """The carrier at ``f0``'s angle when it is in one state [rad].

        Its own entry if it has one -- kept the same on both axes when it was
        turned in a state -- and otherwise the weak carrier's angle *in that
        state*, which is what it was turned by before it existed as a band. The
        per-axis :meth:`at` would hand back the x angle there, which is the same
        number only for a carrier on x.
        """
        for centre, x, _ in self.carriers:
            if abs(centre - f0) <= rtol * f0:
                return x
        return self.weak_in(state)

    def weak_in(self, state: Any) -> float:
        """The weak carrier's angle in Jones state ``state`` [rad]: ``q^H W q`` for unit ``q``.

        From ``weak_matrix`` where there is one, and from the per-axis angles
        weighted by the state's powers where there is not -- which is the same
        number for a state on an axis, and for any state when ``W`` is diagonal.
        """
        x, y = complex(state[0]), complex(state[1])
        norm = abs(x) ** 2 + abs(y) ** 2
        if norm == 0.0:
            return 0.0
        if not self.weak_matrix:
            return (abs(x) ** 2 * self.weak[0] + abs(y) ** 2 * self.weak[1]) / norm
        wxx, wyy, re, im = self.weak_matrix
        cross = complex(re, im)
        value = abs(x) ** 2 * wxx + abs(y) ** 2 * wyy + 2.0 * (x.conjugate() * cross * y).real
        return value / norm


def _differs(first: float, second: float) -> bool:
    return abs(first - second) > 1e-12 * max(abs(first), abs(second), 1.0)


def joined_nonlinear_history(signals: Sequence[OpticalSignal], *, where: str) -> KerrHistory:
    """The Kerr histories of several inputs joined, with any disagreement recorded.

    Per carrier, so a comb joined out of channels that each carry their own is a
    union and not a conflict. What cannot be joined is one carrier arriving twice
    with two different angles, or two paths whose weak-carrier angles differ --
    the nonlinear counterpart of what :func:`joined_accumulated_gvd` refuses.
    Recorded as :attr:`KerrHistory.conflict` rather than raised, because a link
    that never asks for the pumps' phase has no use for the history and joined
    these paths without complaint before it existed. Inputs with no bands carry
    nothing to disagree about.
    """
    present = [signal.nonlinear_history for signal in signals if signal.bands]
    if not present:
        return KerrHistory()
    weak = present[0].weak
    matrix = present[0].weak_matrix
    conflict = next((history.conflict for history in present if history.conflict), "")
    merged: dict[float, tuple[float, float]] = {}
    for history in present:
        if not conflict and (
            _differs(history.weak[0], weak[0])
            or _differs(history.weak[1], weak[1])
            or len(history.weak_matrix) != len(matrix)
            or any(_differs(a, b) for a, b in zip(history.weak_matrix, matrix, strict=False))
        ):
            conflict = (
                f"{where} joined inputs that have been through different Kerr fibre -- their "
                f"paths turned a weak carrier by {weak} and {history.weak} rad"
            )
        for f0, x, y in history.carriers:
            known = merged.get(f0)
            if (
                not conflict
                and known is not None
                and (_differs(known[0], x) or _differs(known[1], y))
            ):
                conflict = (
                    f"{where} joined the carrier at {f0:.6e} Hz arriving by two paths with "
                    "different Kerr histories"
                )
            merged[f0] = (x, y)
    return KerrHistory(
        carriers=tuple((f0, x, y) for f0, (x, y) in sorted(merged.items())),
        weak=weak,
        conflict=conflict,
        weak_matrix=matrix,
    )


@dataclass(frozen=True)
class WalkoffHistory:
    """When each carrier arrives, against the frame its signal is reported in [s].

    Every band here is an envelope in its own retarded frame: the constant group
    delay a span gives it has been divided out, because inside one band a common
    delay is unobservable and applying it would be work that cancels. *Between*
    bands it does not cancel. Two wavelengths that left together arrive
    ``D L dlambda`` apart, and a detector summing them sees the later one late --
    which is how a Fabry-Perot laser's mode partition, which cancels exactly in
    the sum at the laser, becomes noise at a receiver a span away.

    ``carriers`` holds ``(f0, delay)``: how much later than the frame that
    carrier arrives, positive for later. A carrier with no entry has not walked,
    and a fresh signal has no entries at all.

    **The frame is arbitrary and only differences matter.** A delay common to
    every band slides the whole window and changes nothing a detector can see,
    so a span writes its walk-off against its own first band and leaves that one
    where it was. If that band is later filtered away the frame jumps by a
    constant, and every difference survives it.

    ``phases`` holds ``(f0, phase)``: the carrier phase ``beta(omega) L`` the path
    has turned that carrier by [rad, modulo ``2 pi``], in the sense the library
    applies a phase, ``exp(-i phase)``. It is the other thing a span divides out
    of every band along with the group delay: inside one band it is a constant
    and cancels, and *between* carriers it does not -- two tones down different
    lengths of fibre beat at a phase that is the difference of theirs. A carrier
    with no entry has none, and a fresh signal has no entries. Empty unless a span
    was asked to carry it.

    ``conflict`` is set when two paths carrying different delays or phases were
    joined, and, as :class:`KerrHistory`'s is, it is recorded here and refused where
    it is used -- a link that never asks for them has no quarrel with them.
    """

    carriers: tuple[tuple[float, float], ...] = ()
    conflict: str = ""
    phases: tuple[tuple[float, float], ...] = ()

    def at(self, f0: float, rtol: float = 1e-9) -> float:
        """How late the carrier at ``f0`` arrives [s]; zero if it has not walked."""
        for centre, delay in self.carriers:
            if abs(centre - f0) <= rtol * f0:
                return delay
        return 0.0

    def phase_at(self, f0: float, rtol: float = 1e-9) -> float:
        """The carrier phase the path has turned the carrier at ``f0`` by [rad]; zero if none."""
        for centre, phase in self.phases:
            if abs(centre - f0) <= rtol * f0:
                return phase
        return 0.0

    @property
    def walked(self) -> bool:
        """Whether anything has moved: no entry and all-zero entries are the same thing."""
        return any(delay != 0.0 for _, delay in self.carriers)

    @property
    def spread(self) -> float:
        """The widest gap between two carriers' arrivals [s]."""
        if not self.carriers:
            return 0.0
        delays = [delay for _, delay in self.carriers]
        return max(delays) - min(delays)


def joined_walkoff(signals: Sequence[OpticalSignal], *, where: str) -> WalkoffHistory:
    """The arrival delays of several inputs joined, with any disagreement recorded.

    Per carrier, so a comb multiplexed out of channels that have each been down
    their own fibre is a union rather than a conflict. What cannot be joined is
    one carrier arriving twice, by two paths, at two different times: that is a
    real interference the sum of two envelopes cannot express, and it is recorded
    as :attr:`WalkoffHistory.conflict` for the detector to refuse. Inputs with no
    bands carry nothing to disagree about.

    Note what this does *not* check: two paths of different length whose carriers
    do not overlap join silently, each keeping its own delays, because the frame
    is arbitrary and a constant between them is unobservable anyway.
    """
    present = [signal.walkoff for signal in signals if signal.bands]
    if not present:
        return WalkoffHistory()
    conflict = next((history.conflict for history in present if history.conflict), "")
    merged: dict[float, float] = {}
    turned: dict[float, float] = {}
    for history in present:
        for f0, delay in history.carriers:
            known = merged.get(f0)
            if not conflict and known is not None and _differs(known, delay):
                conflict = (
                    f"{where} joined the carrier at {f0:.6e} Hz arriving by two paths "
                    f"{abs(known - delay):.3e} s apart"
                )
            merged[f0] = delay
        for f0, phase in history.phases:
            seen = turned.get(f0)
            if not conflict and seen is not None:
                gap = abs(math.remainder(seen - phase, 2.0 * math.pi))
                if gap > 1e-9:
                    conflict = (
                        f"{where} joined the carrier at {f0:.6e} Hz by two paths whose "
                        f"carrier phases differ by {gap:.3e} rad"
                    )
            turned[f0] = phase
    return WalkoffHistory(
        carriers=tuple(sorted(merged.items())),
        conflict=conflict,
        phases=tuple(sorted(turned.items())),
    )


@dataclass(frozen=True)
class OpticalSignal:
    """A set of sampled bands plus the noise accompanying them."""

    bands: tuple[Band, ...] = ()
    noise: tuple[NoiseBin, ...] = ()

    accumulated_gvd: float = 0.0
    """Group-velocity dispersion the path has accumulated so far, ``sum(beta2 * L)`` [s²].

    Carried on the signal rather than on a band because it is a property of the
    *path*, not of any one carrier: what it exists for is to say how far a
    four-wave mixing product generated in one span has rotated away from its
    pumps by the time the next span generates another. That rotation is the phase
    mismatch integrated over the distance already travelled, and the mismatch is a
    difference of four propagation constants whose constant and group-delay terms
    cancel — so this one number carries all of it. See
    :func:`maiman.kernels.fwm_accumulated_phase`.

    It is not the same as the accumulated dispersion a receiver is set with,
    which is ``D * L`` in ps/nm; the two differ by ``-lambda**2 / 2 pi c`` and by
    the fact that this one is signed the way beta2 is.

    Zero on a freshly emitted signal, added to by every span of fibre, and
    carried through unchanged by everything that does not disperse. A
    dispersion-compensating span is a fibre with negative D, so it subtracts
    here on its own.
    """

    nonlinear_history: KerrHistory = field(default_factory=KerrHistory)
    """How far the Kerr effect has turned each carrier: see :class:`KerrHistory`.

    Added to by every span with a nonlinearity, and carried through unchanged by
    every block that does not change a carrier's frequency, as
    :attr:`accumulated_gvd` is.
    """

    walkoff: WalkoffHistory = field(default_factory=WalkoffHistory)
    """When each carrier arrives, relative to the others: see :class:`WalkoffHistory`.

    Empty until a span is asked to carry it, and then carried through unchanged
    by every block that does not delay one carrier differently from another, as
    the two above are.
    """

    def __post_init__(self) -> None:
        object.__setattr__(self, "bands", tuple(self.bands))
        object.__setattr__(self, "noise", tuple(self.noise))
        centres = [b.f0 for b in self.bands]
        if len(set(centres)) != len(centres):
            raise ValueError(
                "two bands share a centre frequency; combining co-located carriers "
                "requires coherent addition on a common grid, which the caller must "
                "do explicitly"
            )

    @property
    def num_bands(self) -> int:
        return len(self.bands)

    def history_at(self, f0: float, rtol: float = 1e-9) -> tuple[float, float]:
        """The ``(x, y)`` Kerr angle of the carrier at ``f0``: see :meth:`KerrHistory.at`."""
        return self.nonlinear_history.at(f0, rtol)

    def delay_at(self, f0: float, rtol: float = 1e-9) -> float:
        """How late the carrier at ``f0`` arrives [s]: see :meth:`WalkoffHistory.at`."""
        return self.walkoff.at(f0, rtol)

    def band_at(self, f0: float, rtol: float = 1e-9) -> Band:
        """The band whose centre frequency matches ``f0``."""
        for b in self.bands:
            if abs(b.f0 - f0) <= rtol * f0:
                return b
        raise KeyError(f"no band centred at {f0:.6e} Hz; have {[b.f0 for b in self.bands]}")

    def signal_power(self) -> float:
        """Total power in the sampled bands [W], excluding noise bins."""
        return sum(b.average_power() for b in self.bands)

    def noise_power(self) -> float:
        """Total power in the noise bins [W]."""
        return sum(n.total_power() for n in self.noise)

    def total_power(self) -> float:
        """Signal plus noise power [W]."""
        return self.signal_power() + self.noise_power()

    def noise_psd_at(self, frequency: float) -> tuple[float, float]:
        """One-sided ASE power spectral density at ``frequency`` [W/Hz per polarization].

        Returns ``(psd_x, psd_y)`` **summed over every bin covering the
        frequency**, because bins routinely overlap: each amplifier in a chain
        appends its own, and eight spans leave eight bins spanning the same band.
        Taking the first match instead undercounts the density by the number of
        amplifiers, which is a factor of eight on a link where every other number
        still looks entirely reasonable.

        This is what a detector needs to form signal-spontaneous beat noise: not
        the *integrated* noise power, which is spread over the whole amplifier
        bandwidth, but the density where the signal actually sits. The two differ
        by orders of magnitude, and using the first in place of the second is the
        difference between a beat term and a rounding error.
        """
        psd_x = sum(b.density_at(frequency)[0] for b in self.noise)
        psd_y = sum(b.density_at(frequency)[1] for b in self.noise)
        return float(psd_x), float(psd_y)

    def flat_noise_at(self, frequency: float) -> tuple[float, float, float]:
        """Summed density and widest extent of the *flat* bins covering ``frequency``.

        Kept separate from the shaped bins because a flat density is its own
        integral -- density times width is exact -- and every figure a flat bin
        has ever produced depends on reading it that way. Shaped bins are
        integrated instead; see :meth:`noise_power_in`.
        """
        covering = [b for b in self.noise if b.shape is None and b.f_start <= frequency < b.f_end]
        psd_x = sum(b.psd_x for b in covering)
        psd_y = sum(b.psd_y for b in covering)
        width = max((b.bandwidth for b in covering), default=0.0)
        return float(psd_x), float(psd_y), float(width)

    def shaped_noise_covering(self, frequency: float) -> tuple[NoiseBin, ...]:
        """The shaped bins whose extent includes ``frequency``."""
        return tuple(
            b for b in self.noise if b.shape is not None and b.f_start <= frequency < b.f_end
        )

    def noise_power_in(self, centre: float, bandwidth: float) -> float:
        """ASE power inside a measurement band [W], both polarizations.

        What an OSNR reference bandwidth actually collects. A flat bin reads its
        density at the centre times the width, exactly as it always has. A shaped
        bin is *integrated* over the band, and the difference is not a
        refinement: a ring whose linewidth is the reference band's own 12.5 GHz
        passes most of the ASE in that band on resonance, where its average over
        a free spectral range says a few percent -- the gap between an OSNR
        improvement of about one decibel and one of fifteen.
        """
        psd_x, psd_y, _ = self.flat_noise_at(centre)
        total = (psd_x + psd_y) * bandwidth
        low, high = centre - bandwidth / 2.0, centre + bandwidth / 2.0
        for bin_ in self.noise:
            if bin_.shape is not None:
                power_x, power_y = bin_.power_between(low, high)
                total += power_x + power_y
        return total


@dataclass(frozen=True)
class ElectricalSignal:
    """A real-valued electrical waveform.

    ``unit`` records what the samples physically are — volts out of a driver,
    amperes out of a photodiode. It is carried rather than assumed so that a
    block receiving a waveform can tell whether it is being handed the right
    quantity, and so plots can label their axes without guessing.
    """

    samples: np.ndarray
    fs: float
    unit: str = "V"

    def __post_init__(self) -> None:
        if self.samples.ndim != 1:
            raise ValueError(f"samples must be 1-D, got {self.samples.ndim}-D")
        if np.issubdtype(self.samples.dtype, np.complexfloating):
            raise TypeError("an electrical waveform is real-valued, got a complex array")
        if self.fs <= 0:
            raise ValueError(f"fs must be positive, got {self.fs}")
        object.__setattr__(self, "samples", freeze(self.samples))

    @property
    def num_samples(self) -> int:
        return int(self.samples.shape[0])

    def mean(self) -> float:
        return float(np.mean(self.samples.astype(np.float64)))

    def variance(self) -> float:
        return float(np.var(self.samples.astype(np.float64)))


@dataclass(frozen=True)
class SoftSignal:
    """Log-likelihood ratios, one per bit: what a hard decision throws away.

    ``llr[i]`` is ``log(P(bit == 0) / P(bit == 1))`` for the i-th bit of the
    sequence, so a positive value leans towards zero and the magnitude is the
    confidence. The sign alone is the hard decision; everything else here is the
    reason a soft-decision decoder outperforms one by two to three decibels.

    **The sign convention is the one that bites.** Both orders are in common use
    and neither is more correct, so it is stated once here and asserted in the
    tests: positive means zero. A decoder written against the other convention
    does not fail loudly — it decodes the complement, converges happily, and
    reports a bit error rate near one half.
    """

    llr: np.ndarray
    """Log-likelihood ratios [natural log units], shape (bits,)."""

    symbol_rate: float
    """Rate of the *symbols* these bits were carried in [Bd]."""

    bits_per_symbol: int

    def __post_init__(self) -> None:
        if self.llr.ndim != 1:
            raise ValueError(f"llr must be 1-D, got {self.llr.ndim}-D")
        if not np.issubdtype(self.llr.dtype, np.floating):
            raise TypeError(f"llr must be a float array, got dtype {self.llr.dtype}")
        if self.symbol_rate <= 0:
            raise ValueError(f"symbol_rate must be positive, got {self.symbol_rate}")
        if self.bits_per_symbol < 1:
            raise ValueError(f"bits_per_symbol must be >= 1, got {self.bits_per_symbol}")
        object.__setattr__(self, "llr", freeze(self.llr))

    @property
    def num_bits(self) -> int:
        return int(self.llr.shape[0])

    def hard(self) -> np.ndarray:
        """The hard decision this softens: the sign, as bits."""
        return (np.asarray(self.llr) < 0.0).astype(np.uint8)


@dataclass(frozen=True)
class BinarySignal:
    """A sequence of bits, one per symbol.

    Bits are stored unsampled — one entry per symbol, not per sample. Upsampling
    to a waveform is a driver's job, and keeping the two apart means a receiver
    can compare decided bits against transmitted ones without having to undo a
    pulse shape first.
    """

    bits: np.ndarray
    symbol_rate: float

    def __post_init__(self) -> None:
        if self.bits.ndim != 1:
            raise ValueError(f"bits must be 1-D, got {self.bits.ndim}-D")
        if self.bits.dtype != np.uint8:
            raise TypeError(f"bits must be uint8 (0 or 1), got dtype {self.bits.dtype}")
        if self.bits.size and int(self.bits.max()) > 1:
            raise ValueError("bits must contain only 0 and 1")
        if self.symbol_rate <= 0:
            raise ValueError(f"symbol_rate must be positive, got {self.symbol_rate}")
        object.__setattr__(self, "bits", freeze(self.bits))

    @property
    def num_bits(self) -> int:
        return int(self.bits.shape[0])

    def ones_fraction(self) -> float:
        """Fraction of the sequence that is 1 — the mark density."""
        if self.num_bits == 0:
            return 0.0
        return float(np.mean(self.bits.astype(np.float64)))


@dataclass(frozen=True)
class SymbolSignal:
    """A sequence of complex modulation symbols, one per symbol interval.

    Unsampled, for the same reason :class:`BinarySignal` is: pulse shaping is a
    driver's job, and keeping the alphabet apart from the waveform means a
    receiver can compare decided symbols against transmitted ones without having
    to undo a pulse shape first.

    The constellation travels *with* the symbols. A receiver cannot demap without
    it, and requiring both ends of a link to be configured with the same alphabet
    by hand is exactly how the two silently drift apart — the transmitter is
    changed to 16-QAM, the receiver still slices for QPSK, and the result is a
    plausible-looking BER that means nothing.
    """

    symbols: np.ndarray
    """Complex symbol values, shape (N,). Not necessarily constellation points:
    downstream of a channel these are the received, impaired symbols."""

    symbol_rate: float
    """Symbols per second [Bd]."""

    constellation: np.ndarray
    """The alphabet, shape (M,), indexed by symbol value. ``constellation[k]`` is
    the point that the bit pattern ``k`` maps to."""

    def __post_init__(self) -> None:
        if self.symbols.ndim != 1:
            raise ValueError(f"symbols must be 1-D, got {self.symbols.ndim}-D")
        if not np.issubdtype(self.symbols.dtype, np.complexfloating):
            raise TypeError(f"symbols must be complex, got dtype {self.symbols.dtype}")
        if self.constellation.ndim != 1:
            raise ValueError(f"constellation must be 1-D, got {self.constellation.ndim}-D")
        size = int(self.constellation.shape[0])
        if size < 2 or size & (size - 1):
            raise ValueError(f"constellation size must be a power of two >= 2, got {size}")
        if self.symbol_rate <= 0:
            raise ValueError(f"symbol_rate must be positive, got {self.symbol_rate}")
        object.__setattr__(self, "symbols", freeze(self.symbols))
        object.__setattr__(self, "constellation", freeze(self.constellation))

    @property
    def num_symbols(self) -> int:
        return int(self.symbols.shape[0])

    @property
    def order(self) -> int:
        """M, the number of points in the constellation."""
        return int(self.constellation.shape[0])

    @property
    def bits_per_symbol(self) -> int:
        return int(self.order).bit_length() - 1

    @property
    def bit_rate(self) -> float:
        """Information rate [b/s] — the symbol rate times the bits each carries."""
        return self.symbol_rate * self.bits_per_symbol

    def average_power(self) -> float:
        """Mean symbol power, in whatever units the symbols carry."""
        if self.num_symbols == 0:
            return 0.0
        return float(np.mean(np.abs(self.symbols.astype(np.complex128)) ** 2))


@dataclass(frozen=True)
class BandPower:
    """Measured power of a single band."""

    f0: float
    wavelength_nm: float
    power_w: float

    @property
    def power_dbm(self) -> float:
        from .units import w_to_dbm

        return w_to_dbm(self.power_w)


@dataclass(frozen=True)
class Readout:
    """A handful of named numbers from an instrument with no plot of its own.

    ``values`` holds them in SI units, keyed by name, for code and tests to read.
    ``caption`` is the few characters the studio writes under the block, and
    ``summary`` the sentence it writes in the run log.
    """

    values: dict[str, float]
    caption: str
    summary: str

    def __getitem__(self, name: str) -> float:
        return self.values[name]


@dataclass(frozen=True)
class PowerReading:
    """Result of a power measurement."""

    signal_power_w: float
    noise_power_w: float
    bands: tuple[BandPower, ...] = field(default=())

    @property
    def power_w(self) -> float:
        """Total measured power [W], signal plus noise."""
        return self.signal_power_w + self.noise_power_w

    @property
    def power_dbm(self) -> float:
        """Total measured power [dBm]."""
        from .units import w_to_dbm

        return w_to_dbm(self.power_w)

    def __repr__(self) -> str:
        per_band = ", ".join(f"{b.wavelength_nm:.2f}nm={b.power_dbm:.3f}dBm" for b in self.bands)
        return f"PowerReading({self.power_dbm:.3f} dBm" + (f"; {per_band})" if per_band else ")")


@dataclass(frozen=True)
class OpticalSpectrum:
    """A trace from an optical spectrum analyser.

    ``power_w`` is the power falling in each display bin. What an *instrument*
    shows is that power integrated over its resolution bandwidth, which is
    :meth:`power_per_resolution`, and the distinction is the point of the class
    rather than a presentational detail.

    A flat noise density and a discrete carrier respond to the resolution setting
    in opposite ways. Widening it sweeps more of the density into each reading, so
    ASE rises decibel for decibel; a carrier already lies entirely inside the
    window, so it does not move at all. That asymmetry is why an OSNR figure means
    nothing without the bandwidth it was quoted in — and it is also why this
    cannot be stored as a density and scaled by the resolution, which would move
    the carrier too. The first version of this class did exactly that.
    """

    frequencies: np.ndarray
    """Display grid [Hz]."""

    power_w: np.ndarray
    """Power in each display bin [W]."""

    resolution_bandwidth: float
    """The instrument's resolution [Hz]."""

    def __post_init__(self) -> None:
        if self.frequencies.shape != self.power_w.shape:
            raise ValueError(
                f"frequencies and power_w differ in shape, "
                f"{self.frequencies.shape} and {self.power_w.shape}"
            )
        if self.resolution_bandwidth <= 0:
            raise ValueError(
                f"resolution_bandwidth must be positive, got {self.resolution_bandwidth}"
            )
        object.__setattr__(self, "frequencies", freeze(self.frequencies))
        object.__setattr__(self, "power_w", freeze(self.power_w))

    @property
    def step(self) -> float:
        """Spacing of the display grid [Hz]."""
        grid = np.asarray(self.frequencies)
        return float(grid[1] - grid[0]) if grid.shape[0] > 1 else self.resolution_bandwidth

    @property
    def wavelengths_nm(self) -> np.ndarray:
        """Display grid as vacuum wavelength [nm], which is how an OSA is read."""
        from .units import C_LIGHT

        return C_LIGHT / np.asarray(self.frequencies) * 1e9

    def total_power(self) -> float:
        """Power across the whole trace [W]."""
        return float(np.sum(np.asarray(self.power_w)))

    def density(self) -> np.ndarray:
        """Power spectral density [W/Hz] — meaningful for noise, not for a carrier."""
        return np.asarray(self.power_w) / self.step

    def power_per_resolution(self) -> np.ndarray:
        """What the instrument displays: power within one resolution bandwidth [W].

        The resolution filter is Gaussian, scaled so that its peak is 1 and its
        area is one resolution bandwidth. Those two conditions are what make the
        trace mean the right thing for both kinds of feature at once: a carrier
        narrower than the setting reads its own power, and a flat density reads
        ``density * resolution_bandwidth``.

        A rectangular window satisfies the same two conditions and is still wrong,
        because it turns every carrier into a flat plateau one bandwidth wide —
        ``argmax`` then reports a peak half a resolution bandwidth off centre,
        which at 12.5 GHz is 6 GHz and enough to put a channel on the wrong side
        of a grid boundary. A real instrument's resolution filter has no flat top
        either, so this is the more faithful shape as well as the better-behaved
        one.
        """
        width = self.resolution_bandwidth / self.step
        sigma = width / math.sqrt(2.0 * math.pi)
        half = max(1, math.ceil(4.0 * sigma))
        offsets = np.arange(-half, half + 1, dtype=np.float64)
        kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
        # Not ``mode="same"``: that returns the longer of the two, so a trace
        # finer than its resolution bandwidth came back longer than its own axis.
        power = np.asarray(self.power_w)
        return np.convolve(power, kernel)[half : half + power.size]

    def power_dbm(self, floor_w: float = 1e-18) -> np.ndarray:
        """The trace in dBm, floored so an empty region plots instead of diverging."""
        return 10.0 * np.log10(np.maximum(self.power_per_resolution(), floor_w) * 1e3)

    def peak(self) -> tuple[float, float]:
        """``(frequency, power_per_resolution)`` of the largest point."""
        displayed = self.power_per_resolution()
        index = int(np.argmax(displayed))
        return float(self.frequencies[index]), float(displayed[index])

    def __repr__(self) -> str:
        frequency, power = self.peak()
        from .units import C_LIGHT

        return (
            f"OpticalSpectrum({len(self.frequencies)} points, peak "
            f"{C_LIGHT / frequency * 1e9:.2f} nm at "
            f"{10.0 * np.log10(max(power, 1e-18) * 1e3):.2f} dBm/"
            f"{self.resolution_bandwidth / 1e9:.1f}GHz)"
        )


@dataclass(frozen=True)
class ScopeTrace:
    """Optical power against time, as a fast photodiode on a sampling scope shows it.

    The eye diagram folds a waveform onto two symbol periods, which is right for
    a data signal and useless for one pulse: there is nothing to fold. This is
    the unfolded trace, reduced to a fixed number of points so a long window
    never reaches the interface whole, and with the pulse figures a lesson
    quotes measured from the full-resolution samples rather than the reduced
    ones.
    """

    time: np.ndarray
    """Display grid [s], relative to the centre of the simulated window."""

    power_w: np.ndarray
    """Power at each display point [W], both polarizations, every band."""

    chirp_hz: np.ndarray
    """Instantaneous frequency offset from the carrier [Hz], NaN where too dark to read."""

    peak_power_w: float
    """Highest instantaneous power in the window [W]."""

    fwhm: float
    """Full width at half maximum of the brightest feature [s]; NaN if it touches the edge."""

    rms_width: float
    """Power-weighted standard deviation of time [s]."""

    centroid: float
    """Power-weighted mean time [s], relative to the window centre."""

    energy_j: float
    """Integral of power over the window [J]."""

    decibels: bool = False
    """Whether the display should draw the power in dBm: an echo falling over
    decades, rather than one pulse."""

    def __post_init__(self) -> None:
        if not (self.time.shape == self.power_w.shape == self.chirp_hz.shape):
            raise ValueError("time, power_w and chirp_hz must share a shape")
        object.__setattr__(self, "time", freeze(self.time))
        object.__setattr__(self, "power_w", freeze(self.power_w))
        object.__setattr__(self, "chirp_hz", freeze(self.chirp_hz))

    def __repr__(self) -> str:
        return (
            f"ScopeTrace(peak {self.peak_power_w * 1e3:.4g} mW, "
            f"FWHM {self.fwhm * 1e12:.4g} ps, rms {self.rms_width * 1e12:.4g} ps)"
        )


@dataclass(frozen=True)
class EyeHistogram:
    """A binned eye diagram — the reduced form of a waveform, not the waveform.

    Rendering an eye means binning a few million samples into a picture. Doing
    that binning here, in the engine, is what keeps raw sample buffers out of the
    UI: ``counts`` is a fixed-size array whose size depends on the requested
    resolution and not at all on how long the simulation ran.
    """

    counts: np.ndarray
    """2-D histogram, shape (amplitude_bins, time_bins)."""

    time_edges: np.ndarray
    """Bin edges along the time axis [s], spanning ``span_symbols`` symbols."""

    amplitude_edges: np.ndarray
    """Bin edges along the amplitude axis, in the waveform's own unit."""

    unit: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "counts", freeze(self.counts))
        object.__setattr__(self, "time_edges", freeze(self.time_edges))
        object.__setattr__(self, "amplitude_edges", freeze(self.amplitude_edges))

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.counts.shape[0]), int(self.counts.shape[1]))


@dataclass(frozen=True)
class EyeMeasurement:
    """Decision-circuit measurements taken on a received waveform."""

    q_factor: float
    """(mu1 - mu0) / (sigma1 + sigma0) at the sampling instant."""

    mean_one: float
    mean_zero: float
    std_one: float
    std_zero: float

    threshold: float
    """Decision level used, chosen for equal error probability."""

    sample_offset: int
    """Samples into the symbol at which the decision was taken."""

    bits_evaluated: int
    errors: int

    eye_height: float = float("nan")
    """Inner eye opening at the best instant, ``(mu1 - 3 sigma1) - (mu0 + 3 sigma0)``,
    in the waveform's unit. Negative when the eye is closed at three sigma."""

    eye_width_ui: float = float("nan")
    """Share of the symbol, in unit intervals, over which that opening is positive."""

    @property
    def ber_gaussian(self) -> float:
        """BER predicted from Q under the Gaussian-noise approximation."""
        from .analysis import ber_from_q

        return ber_from_q(self.q_factor)

    @property
    def ber_counted(self) -> float:
        """BER measured by comparing decided bits against the transmitted ones.

        Meaningful only when enough errors occurred to count: at a BER of 1e-9 a
        window of ten thousand bits will show zero errors and report 0.0, which
        is a statement about the window, not about the link.
        """
        if self.bits_evaluated == 0:
            return 0.0
        return self.errors / self.bits_evaluated

    @property
    def q_db(self) -> float:
        """Q expressed in dB (20*log10 Q), as it is usually quoted."""
        import math

        if self.q_factor <= 0:
            return -math.inf
        return 20.0 * math.log10(self.q_factor)

    def __repr__(self) -> str:
        return (
            f"EyeMeasurement(Q={self.q_factor:.3f}, BER={self.ber_gaussian:.3e}, "
            f"counted={self.errors}/{self.bits_evaluated})"
        )


@dataclass(frozen=True)
class ConstellationHistogram:
    """A binned constellation diagram — the reduced form of a symbol sequence.

    The counterpart of :class:`EyeHistogram` for a format that lives in the
    complex plane, and reduced the same way and for the same reason: ``counts``
    is a fixed-size array whose size follows the requested resolution and not the
    length of the run, so a million symbols and ten million produce the same
    payload.
    """

    counts: np.ndarray
    """2-D histogram, shape (quadrature_bins, inphase_bins)."""

    inphase_edges: np.ndarray
    """Bin edges along the real axis, in units of the reference's RMS amplitude."""

    quadrature_edges: np.ndarray
    """Bin edges along the imaginary axis, same units."""

    reference: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.complex128))
    """The ideal constellation points, so a renderer can mark them without
    having to be told the format separately."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "counts", freeze(self.counts))
        object.__setattr__(self, "inphase_edges", freeze(self.inphase_edges))
        object.__setattr__(self, "quadrature_edges", freeze(self.quadrature_edges))
        object.__setattr__(self, "reference", freeze(np.asarray(self.reference)))

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.counts.shape[0]), int(self.counts.shape[1]))


@dataclass(frozen=True)
class ConstellationMeasurement:
    """What a vector signal analyser reports about a received symbol sequence."""

    evm: float
    """RMS error vector magnitude, as a fraction of the reference RMS amplitude."""

    symbols_evaluated: int
    symbol_errors: int
    bits_evaluated: int
    bit_errors: int

    gain: complex
    """Common complex gain removed before measuring — magnitude is the residual
    AGC error, phase is the carrier phase offset."""

    frequency_offset: float
    """Carrier frequency offset estimated and removed [Hz]."""

    bits_per_symbol: int

    entropy: float = 0.0
    """How many bits a transmitted symbol carries [bit]: the entropy of how often
    each point was sent. ``bits_per_symbol`` for a uniform alphabet, less for a
    shaped one."""

    mutual_information: float = 0.0
    """How many of those bits survive the channel [bit/symbol], estimated with a
    Gaussian channel of the measured noise and the transmitted points' own
    frequencies as the prior. What a capacity-approaching code can recover, and
    the measure shaping is designed to raise."""

    @property
    def snr(self) -> float:
        """Linear SNR implied by the EVM: ``1 / EVM**2``."""
        from .modulation import snr_from_evm

        return snr_from_evm(self.evm)

    @property
    def snr_db(self) -> float:
        import math

        snr = self.snr
        return math.inf if snr == math.inf else 10.0 * math.log10(snr)

    @property
    def mer_db(self) -> float:
        """Modulation error ratio [dB] — the EVM stated the way it is quoted."""
        import math

        return math.inf if self.evm <= 0.0 else -20.0 * math.log10(self.evm)

    @property
    def ser_counted(self) -> float:
        if self.symbols_evaluated == 0:
            return 0.0
        return self.symbol_errors / self.symbols_evaluated

    @property
    def ber_counted(self) -> float:
        """BER measured by comparing decided bits against the transmitted ones.

        Zero means no error occurred in this window, which at a realistic
        operating point says more about the window than about the link.
        """
        if self.bits_evaluated == 0:
            return 0.0
        return self.bit_errors / self.bits_evaluated

    @property
    def ber_estimated(self) -> float:
        """BER predicted from the measured SNR for this format."""
        from .modulation import ber_qam

        return ber_qam(self.snr, self.bits_per_symbol)

    def __repr__(self) -> str:
        return (
            f"ConstellationMeasurement(EVM={self.evm * 100:.2f}%, "
            f"SNR={self.snr_db:.2f} dB, BER={self.ber_estimated:.3e}, "
            f"counted={self.bit_errors}/{self.bits_evaluated})"
        )


#: Anything that may travel along an edge of the graph.
Signal = Any


@dataclass(frozen=True)
class PAMMeasurement:
    """A PAM receiver's result: what it decided, what that cost, and how it equalised."""

    levels: int
    symbols_evaluated: int
    symbol_errors: int
    bits_evaluated: int
    bit_errors: int

    snr_db: float
    """Mean symbol power over the equalised error's variance [dB]."""

    ser_expected: float
    """:func:`maiman.modulation.ser_pam` at that SNR: what Gaussian noise alone would cost."""

    sample_offset: int
    """Samples into the symbol the equaliser took its input at."""

    ffe_taps: tuple[float, ...]
    dfe_taps: tuple[float, ...]

    @property
    def ser(self) -> float:
        return self.symbol_errors / self.symbols_evaluated if self.symbols_evaluated else 0.0

    @property
    def ber(self) -> float:
        return self.bit_errors / self.bits_evaluated if self.bits_evaluated else 0.0
