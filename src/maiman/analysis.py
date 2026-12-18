"""Measurements computed from signals.

These are plain functions rather than components on purpose: the same reductions
are needed by the test suite, by scripts, and later by measurement blocks and the
GUI. Keeping them here means one implementation and one set of tests.

They are also where result data gets *reduced*. A browser must never receive a
million raw samples; it receives what these functions return.
"""

from __future__ import annotations

import math

import numpy as np

from .modulation import (
    ber_pam,
    ber_qam,
    error_vector_magnitude,
    indices_to_bits,
    nearest_indices,
)
from .signals import (
    Band,
    ConstellationHistogram,
    ConstellationMeasurement,
    EyeHistogram,
    EyeMeasurement,
    OpticalSignal,
)


def instantaneous_power(band: Band) -> np.ndarray:
    """Instantaneous power [W] per sample, summed over both polarizations."""
    return (np.abs(band.Ex.astype(np.complex128)) ** 2) + (
        np.abs(band.Ey.astype(np.complex128)) ** 2
    )


def rms_time_width(band: Band) -> float:
    """RMS width of the intensity envelope in time [s].

    The second central moment of ``|A(t)|**2``. For a Gaussian intensity profile
    ``exp(-(T/T0)**2)`` this equals ``T0 / sqrt(2)``, so *ratios* of this quantity
    track ``T1/T0`` exactly — which is what the dispersion validation compares
    against the analytical broadening factor.

    The time window is periodic, so this is only meaningful while the pulse stays
    well inside it. A pulse that has spread far enough to wrap around will report
    a width that is wrong rather than merely imprecise.
    """
    power = instantaneous_power(band)
    total = float(power.sum())
    if total <= 0.0:
        raise ValueError("cannot measure the width of a signal carrying no power")

    t = np.arange(band.num_samples, dtype=np.float64) / band.fs
    mean = float((power * t).sum() / total)
    variance = float((power * (t - mean) ** 2).sum() / total)
    return float(np.sqrt(variance))


def peak_power(band: Band) -> float:
    """Highest instantaneous power in the window [W]."""
    return float(instantaneous_power(band).max())


#: Reference bandwidth OSNR is quoted in: 0.1 nm at 1550 nm, the industry
#: convention that makes numbers from different instruments comparable.
OSNR_REFERENCE_BANDWIDTH = 12.5e9


def noise_psd_at(signal: OpticalSignal, frequency: float) -> float:
    """Total noise PSD at ``frequency`` [W/Hz], summed over both polarizations.

    Defers to :meth:`OpticalSignal.noise_psd_at` so that a measurement and a
    detector can never disagree about how much ASE is present — they did once,
    by a factor equal to the number of amplifiers in the chain.
    """
    psd_x, psd_y = signal.noise_psd_at(frequency)
    return psd_x + psd_y


def osnr(signal: OpticalSignal, *, reference_bandwidth: float = OSNR_REFERENCE_BANDWIDTH) -> float:
    """Optical signal-to-noise ratio [dB], in a reference bandwidth.

    **OSNR is per channel, and this reports the strongest one.** Summing the
    power of every band and dividing by the noise at every band centre gives the
    right answer only while all the channels are equal, and silently the wrong one
    the moment they are not: after a demultiplexer suppresses three channels of
    four, the numerator loses them but the denominator still counts their noise,
    and the surviving channel's OSNR reads 6 dB low. That is what a first version
    of this function did, and a four-channel example is what found it.

    Taking the strongest band is what an instrument-based measurement does — you
    find the peak and read the shoulder beside it — and it leaves the
    single-channel and equal-channel cases exactly as they were.

    Quoting OSNR in a fixed reference bandwidth rather than the signal's own is
    the convention, and it is the reason a 10 G and a 100 G channel with the same
    OSNR do not have the same margin.
    """
    if reference_bandwidth <= 0.0:
        raise ValueError(f"reference_bandwidth must be positive, got {reference_bandwidth}")
    if not signal.bands:
        return -math.inf

    strongest = max(signal.bands, key=lambda band: band.average_power())
    signal_power = strongest.average_power()
    if signal_power <= 0.0:
        return -math.inf

    # Integrated over the reference band, not read at its centre and multiplied.
    # For a flat bin those are the same number. For noise that has been through a
    # ring or a grating they are not, and reading at the centre is how a ring on
    # resonance appeared to improve OSNR by fifteen decibels when it improves it by
    # one: see OpticalSignal.noise_power_in.
    noise_power = signal.noise_power_in(strongest.f0, reference_bandwidth)
    if noise_power <= 0.0:
        return math.inf
    return 10.0 * math.log10(signal_power / noise_power)


# --------------------------------------------------------------------------
# Decision-circuit analysis
# --------------------------------------------------------------------------


def snr_from_osnr(
    osnr_db: float,
    *,
    symbol_rate: float,
    polarizations: int = 2,
    reference_bandwidth: float = OSNR_REFERENCE_BANDWIDTH,
) -> float:
    """Electrical SNR per tributary [dB] that an optical SNR delivers.

    The two are the same ratio counted over different bandwidths, and the whole
    conversion is that difference::

        SNR = (2 / polarizations) * OSNR * B_ref / R_s

    OSNR is the *total* signal power over the noise in a fixed 12.5 GHz slice,
    summed over both polarizations. What a coherent receiver actually sees, after
    a matched filter has confined the noise to the symbol band, is one
    tributary's power against the noise in ``R_s``. Three factors take you from
    one to the other, and the third is the one that catches people out:

    * the reference bandwidth is replaced by the symbol rate, which for a
      60 GBd channel is a factor of five the wrong way;
    * on a dual-polarization link each tributary carries half the launched power
      and hears half the ASE, and those two halvings do *not* cancel, because the
      reference bandwidth has not halved with them — hence the leading
      ``2 / polarizations``, which is 1 for a single-polarization link and
      one half for a dual-polarization one;
    * nothing here accounts for the transmitter, the DSP or the receiver's own
      shot and thermal noise. This is the optical limit, and a real link sits
      below it by its implementation penalty.

    Set ``polarizations=1`` for a single-polarization link, where the receiver
    hears all of the signal and only the co-polarized half of the ASE, and the
    relation becomes ``SNR = 2 OSNR B_ref / R_s``.
    """
    if symbol_rate <= 0.0:
        raise ValueError(f"symbol rate must be positive, got {symbol_rate}")
    if polarizations not in (1, 2):
        raise ValueError(f"polarizations must be 1 or 2, got {polarizations}")
    ratio = (2.0 / polarizations) * reference_bandwidth / symbol_rate
    return osnr_db + 10.0 * math.log10(ratio)


def osnr_from_snr(
    snr_db: float,
    *,
    symbol_rate: float,
    polarizations: int = 2,
    reference_bandwidth: float = OSNR_REFERENCE_BANDWIDTH,
) -> float:
    """The optical SNR a given electrical SNR needs. Inverse of :func:`snr_from_osnr`."""
    return 2.0 * snr_db - snr_from_osnr(
        snr_db,
        symbol_rate=symbol_rate,
        polarizations=polarizations,
        reference_bandwidth=reference_bandwidth,
    )


def snr_for_ber(target_ber: float, bits_per_symbol: int) -> float:
    """Symbol SNR [dB] at which Gray-coded square QAM reaches ``target_ber``.

    :func:`maiman.modulation.ber_qam` run backwards, by bisection rather than by
    a second closed form: the forward direction is the one derived and tested,
    and a separately written inverse is a second thing to keep in agreement with
    it. Bisection over a monotone function costs fifty evaluations of an error
    function and cannot disagree.
    """
    if not 0.0 < target_ber < 1.0:
        raise ValueError(f"target BER must be in (0, 1), got {target_ber}")

    low, high = -20.0, 60.0  # dB; brackets every square QAM up to 1024 points
    for _ in range(200):
        middle = 0.5 * (low + high)
        if ber_qam(10.0 ** (middle / 10.0), bits_per_symbol) > target_ber:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def required_osnr(
    target_ber: float,
    bits_per_symbol: int,
    *,
    symbol_rate: float,
    polarizations: int = 2,
    reference_bandwidth: float = OSNR_REFERENCE_BANDWIDTH,
) -> float:
    """Optical SNR [dB] a format needs to reach ``target_ber``, with ideal everything.

    The number a line system is specified by, and the floor a real transceiver is
    measured against: it assumes a perfect transmitter, perfect DSP and no
    receiver noise, so anything built sits above it by its implementation
    penalty. Measured against this engine's own dual-polarization links that
    penalty is 0.3 dB at 16-QAM and 0.7 dB at 64-QAM — growing with the format
    order, because a denser constellation is less forgiving of the modulator's
    curvature.

    Two things move it and they move it in opposite directions, which is the
    whole of the 400G-to-800G design choice. Doubling the symbol rate costs 3 dB
    and nothing else. Going from 16-QAM to 64-QAM at the same bit rate cuts the
    symbol rate by a third — worth 1.8 dB back — and costs about 5.7 dB in
    required symbol SNR, for a net 4 dB paid to fit the channel into two thirds
    of the spectrum.
    """
    snr_db = snr_for_ber(target_ber, bits_per_symbol)
    return osnr_from_snr(
        snr_db,
        symbol_rate=symbol_rate,
        polarizations=polarizations,
        reference_bandwidth=reference_bandwidth,
    )


def ber_from_q(q: float) -> float:
    """Bit error rate for a Q-factor under Gaussian noise.

    ``BER = 0.5 * erfc(Q / sqrt(2))``. Q = 6 gives 9.87e-10, the value behind
    the industry's "Q of 6 is error-free" shorthand.

    This is an approximation in exactly one respect: it assumes the decision
    variable is Gaussian on both rails. That holds for thermal noise and for
    shot noise at realistic photon counts, and stops holding for a strongly
    amplified, ASE-dominated link — where the true distribution is
    non-central chi-squared and this formula is optimistic.
    """
    if q <= 0.0:
        return 0.5
    return 0.5 * math.erfc(q / math.sqrt(2.0))


#: Formats :func:`theoretical_ber` knows, by name, and the bits each symbol carries.
_QAM_FORMATS = {"bpsk": 1, "qpsk": 2, "8qam": 3, "16qam": 4, "32qam": 5, "64qam": 6, "256qam": 8}
_PAM_FORMATS = {"pam4": 4, "pam8": 8}


def theoretical_ber(
    format: str,
    *,
    q: float | None = None,
    snr_db: float | None = None,
    osnr_db: float | None = None,
    symbol_rate: float | None = None,
    polarizations: int = 2,
) -> float:
    """The closed-form BER a format reaches, for the curve a measurement is read against.

    One entry point over the relations the engine already tests against counted
    errors, so an interface that draws a theory curve asks for it here rather
    than carrying a second copy of an error function:

    * ``"ook"`` (or ``"nrz"``) from a Q-factor: :func:`ber_from_q`;
    * ``"pam4"``, ``"pam8"`` from the symbol SNR: :func:`maiman.modulation.ber_pam`;
    * ``"bpsk"``, ``"qpsk"``, ``"16qam"``, ``"64qam"``, ``"256qam"`` (and the
      rectangular 8- and 32-QAM) from the symbol SNR, or from an OSNR with the
      symbol rate it was measured at: :func:`maiman.modulation.ber_qam`.

    Gray coding and Gaussian noise are assumed throughout, which is what makes
    these the floor a real link is measured against rather than a prediction of
    it.
    """
    name = format.strip().lower()
    if name in ("ook", "nrz"):
        if q is None:
            raise ValueError("on-off keying is read from a Q-factor: pass q")
        return ber_from_q(q)
    if osnr_db is not None:
        if symbol_rate is None:
            raise ValueError("an OSNR needs the symbol rate it applies to: pass symbol_rate")
        snr_db = snr_from_osnr(osnr_db, symbol_rate=symbol_rate, polarizations=polarizations)
    if snr_db is None:
        raise ValueError(f"{format} is read from the symbol SNR: pass snr_db or osnr_db")
    snr = 10.0 ** (snr_db / 10.0)
    if name in _PAM_FORMATS:
        return ber_pam(snr, _PAM_FORMATS[name])
    if name in _QAM_FORMATS:
        return ber_qam(snr, _QAM_FORMATS[name])
    known = sorted(["ook", *_PAM_FORMATS, *_QAM_FORMATS])
    raise ValueError(f"no closed form for {format!r}; known formats: {', '.join(known)}")


def eye_opening(grid: np.ndarray, bits: np.ndarray, *, sigmas: float = 3.0) -> tuple[float, float]:
    """Inner eye height at the best instant, and the fraction of a symbol the eye is open.

    The height is the gap between the rails once each is widened by ``sigmas``
    standard deviations -- ``(mu1 - 3 sigma1) - (mu0 + 3 sigma0)`` with the
    default -- at whichever instant it is largest. The width is the share of
    the symbol's instants at which that gap is positive, in unit intervals.

    ``grid`` is the waveform cut into symbols, ``(symbols, samples_per_symbol)``,
    and ``bits`` what each symbol carried. A noiseless rectangular NRZ eye is
    open the whole symbol at its full swing: height 1, width 1 UI for rails at
    0 and 1.
    """
    if grid.ndim != 2 or grid.shape[0] != bits.shape[0]:
        raise ValueError("grid must be (symbols, samples_per_symbol) with one bit per symbol")
    heights = []
    for column in range(grid.shape[1]):
        mean_one, std_one, mean_zero, std_zero = rail_statistics(grid[:, column], bits)
        heights.append((mean_one - sigmas * std_one) - (mean_zero + sigmas * std_zero))
    gaps = np.asarray(heights, dtype=np.float64)
    return float(gaps.max()), float(np.count_nonzero(gaps > 0.0) / gaps.shape[0])


def q_factor(mean_one: float, std_one: float, mean_zero: float, std_zero: float) -> float:
    """``Q = (mu1 - mu0) / (sigma1 + sigma0)``."""
    spread = std_one + std_zero
    if spread <= 0.0:
        return math.inf if mean_one > mean_zero else 0.0
    return (mean_one - mean_zero) / spread


def optimal_threshold(mean_one: float, std_one: float, mean_zero: float, std_zero: float) -> float:
    """Decision level that equalises the two error probabilities.

    ``V_th = (sigma0 * mu1 + sigma1 * mu0) / (sigma0 + sigma1)``. With unequal
    rail noise this sits nearer the quieter rail, which is why a real receiver's
    threshold is not simply the midpoint between the levels.
    """
    spread = std_one + std_zero
    if spread <= 0.0:
        return 0.5 * (mean_one + mean_zero)
    return (std_zero * mean_one + std_one * mean_zero) / spread


def rail_statistics(samples: np.ndarray, bits: np.ndarray) -> tuple[float, float, float, float]:
    """Mean and standard deviation of the mark and space rails.

    Returns ``(mean_one, std_one, mean_zero, std_zero)``.
    """
    marks = samples[bits.astype(bool)]
    spaces = samples[~bits.astype(bool)]
    if marks.size == 0 or spaces.size == 0:
        raise ValueError(
            "the reference sequence contains only one symbol value; a Q-factor needs both rails"
        )
    return (
        float(marks.mean()),
        float(marks.std()),
        float(spaces.mean()),
        float(spaces.std()),
    )


def blind_threshold(instants: np.ndarray, iterations: int = 32) -> float:
    """A decision threshold from the samples alone, by Lloyd's algorithm.

    :func:`measure_eye` sets its threshold from the two rails' statistics, which
    it can only separate because it was handed the transmitted bits. A receiver
    has no such thing. This is the blind counterpart: start at the mean, split
    the samples on it, move to the midpoint of the two group means, repeat until
    nothing moves — one-dimensional two-means clustering (S. P. Lloyd, "Least
    squares quantization in PCM", IEEE Trans. Inf. Theory 28(2), 1982; circulated
    from 1957).

    It converges on the midpoint of the rails rather than on the *optimal*
    threshold, which sits nearer the zero rail because a one carries more noise
    than a zero does. That is a real and quantifiable penalty rather than an
    approximation swept under a docstring — and it is also what a receiver
    without a threshold-tuning loop actually suffers.
    """
    values = np.asarray(instants, dtype=np.float64)
    if values.size == 0:
        raise ValueError("cannot find a threshold in an empty waveform")

    threshold = float(values.mean())
    for _ in range(iterations):
        high = values[values > threshold]
        low = values[values <= threshold]
        if high.size == 0 or low.size == 0:
            break
        moved = 0.5 * (float(high.mean()) + float(low.mean()))
        if moved == threshold:
            break
        threshold = moved
    return threshold


def blind_sample_offset(grid: np.ndarray) -> int:
    """The instant in the symbol where the two rails are furthest apart.

    Blind, and cheap: the variance across symbols at a fixed instant is largest
    where the eye is most open, because that is where the ones and zeros are most
    separated. It needs no reference and no clock tone, and on a rectangular
    symbol it lands in the middle where a matched decision belongs.
    """
    return int(np.argmax(np.var(np.asarray(grid, dtype=np.float64), axis=0)))


def slice_waveform(
    samples: np.ndarray,
    samples_per_symbol: int,
    *,
    sample_offset: int | None = None,
    threshold: float | None = None,
) -> tuple[np.ndarray, int, float]:
    """Decide one bit per symbol, blind. Returns ``(bits, offset, threshold)``.

    The boundary between the analogue receiver and the digital domain for direct
    detection — what :class:`~maiman.components.IQSampler` is for a coherent one.
    Until this existed the only thing that decided a bit in this library was the
    BER analyser, which decides *with the transmitted sequence in hand* and emits
    a number rather than bits. That is the right way to measure a link and no way
    at all to build one: a decoder downstream needs the bits a receiver actually
    produced, mistakes included.
    """
    if samples_per_symbol < 1:
        raise ValueError(f"samples_per_symbol must be >= 1, got {samples_per_symbol}")
    values = np.asarray(samples, dtype=np.float64)
    symbols, remainder = divmod(values.shape[0], samples_per_symbol)
    if remainder:
        raise ValueError(
            f"{values.shape[0]} samples is not a whole number of "
            f"{samples_per_symbol}-sample symbols"
        )

    grid = values.reshape(symbols, samples_per_symbol)
    offset = blind_sample_offset(grid) if sample_offset is None else int(sample_offset)
    if not 0 <= offset < samples_per_symbol:
        raise ValueError(f"sample_offset must be in [0, {samples_per_symbol}), got {offset}")

    instants = grid[:, offset]
    level = blind_threshold(instants) if threshold is None else float(threshold)
    return (instants > level).astype(np.uint8), offset, level


def measure_eye(
    samples: np.ndarray,
    bits: np.ndarray,
    samples_per_symbol: int,
    *,
    sample_offset: int | None = None,
    ignore_edges: int = 0,
) -> EyeMeasurement:
    """Take decision-circuit measurements on a received waveform.

    ``sample_offset`` selects the instant within each symbol at which the
    decision is made. Left as ``None`` it is chosen to maximise Q, which is what
    a receiver's clock recovery converges to; a fixed offset can be passed to
    study a mis-timed sampling instant.

    ``ignore_edges`` drops that many symbols from each end of the window. The
    filtering upstream is circular, so the first and last symbols carry a wrap
    from the far end of the sequence and are not representative.
    """
    if samples_per_symbol < 1:
        raise ValueError(f"samples_per_symbol must be >= 1, got {samples_per_symbol}")

    num_symbols = bits.shape[0]
    expected = num_symbols * samples_per_symbol
    if samples.shape[0] != expected:
        raise ValueError(
            f"waveform has {samples.shape[0]} samples but {num_symbols} bits at "
            f"{samples_per_symbol} samples/symbol needs {expected}"
        )

    grid = samples.astype(np.float64).reshape(num_symbols, samples_per_symbol)
    if ignore_edges > 0:
        if 2 * ignore_edges >= num_symbols:
            raise ValueError(
                f"ignore_edges={ignore_edges} would discard the whole sequence "
                f"of {num_symbols} symbols"
            )
        grid = grid[ignore_edges:-ignore_edges]
        bits = bits[ignore_edges:-ignore_edges]

    offsets = range(samples_per_symbol) if sample_offset is None else [sample_offset]
    q = -math.inf
    offset = 0
    mean_one = std_one = mean_zero = std_zero = 0.0
    for candidate in offsets:
        if not 0 <= candidate < samples_per_symbol:
            raise ValueError(f"sample_offset must be in [0, {samples_per_symbol}), got {candidate}")
        stats = rail_statistics(grid[:, candidate], bits)
        candidate_q = q_factor(*stats)
        if candidate_q > q:
            q, offset = candidate_q, candidate
            mean_one, std_one, mean_zero, std_zero = stats

    threshold = optimal_threshold(mean_one, std_one, mean_zero, std_zero)
    decided = (grid[:, offset] > threshold).astype(np.uint8)
    errors = int(np.count_nonzero(decided != bits))
    height, width = eye_opening(grid, bits)

    return EyeMeasurement(
        q_factor=q,
        mean_one=mean_one,
        mean_zero=mean_zero,
        std_one=std_one,
        std_zero=std_zero,
        threshold=threshold,
        sample_offset=offset,
        bits_evaluated=int(bits.shape[0]),
        errors=errors,
        eye_height=height,
        eye_width_ui=width,
    )


def eye_histogram(
    samples: np.ndarray,
    samples_per_symbol: int,
    symbol_rate: float,
    *,
    span_symbols: int = 2,
    time_bins: int = 128,
    amplitude_bins: int = 128,
    unit: str = "",
    interpolate: bool = False,
) -> EyeHistogram:
    """Bin a waveform into an eye diagram.

    The output size is set by ``time_bins`` and ``amplitude_bins`` alone. A run
    with a million samples and one with ten million produce the same-sized
    result, which is the point: this is where the data reduction happens, so the
    UI never receives a raw sample buffer.

    Time resolution is capped at one column per sample. A trace holds exactly
    ``span_symbols * samples_per_symbol`` samples, all landing on that many
    distinct instants, so asking for more columns than that does not reveal more
    detail — it interleaves empty columns between populated ones and renders as
    vertical banding rather than an eye. Oversampling is what buys horizontal
    resolution here, not the bin count.

    ``interpolate`` buys it the other way. The waveform is resampled between its
    samples -- by zero-padding its spectrum, which is exact for a band-limited
    waveform on the simulation's periodic window -- until a trace has at least
    ``time_bins`` instants. Each transition is then drawn as the curve it is
    rather than as a step from one sample to the next, which at 8 samples per
    symbol is most of what an eye shows. The counts then grow with the
    interpolation factor; the shape is still set by the bins alone.
    """
    if span_symbols < 1:
        raise ValueError(f"span_symbols must be >= 1, got {span_symbols}")

    trace_length = span_symbols * samples_per_symbol
    if interpolate and time_bins > trace_length and samples.shape[0] >= trace_length:
        factor = -(-time_bins // trace_length)
        samples = _band_limited_upsample(np.asarray(samples, dtype=np.float64), factor)
        samples_per_symbol *= factor
        trace_length *= factor
    num_traces = samples.shape[0] // trace_length
    if num_traces == 0:
        raise ValueError(
            f"waveform is shorter than one {span_symbols}-symbol trace "
            f"({samples.shape[0]} < {trace_length} samples)"
        )

    time_bins = min(time_bins, trace_length)

    traces = samples[: num_traces * trace_length].astype(np.float64).reshape(-1, trace_length)
    time_within_trace = np.arange(trace_length) / (samples_per_symbol * symbol_rate)

    counts, amplitude_edges, time_edges = np.histogram2d(
        traces.ravel(),
        np.tile(time_within_trace, num_traces),
        bins=(amplitude_bins, time_bins),
    )
    return EyeHistogram(
        counts=counts,
        time_edges=time_edges,
        amplitude_edges=amplitude_edges,
        unit=unit,
    )


def _band_limited_upsample(samples: np.ndarray, factor: int) -> np.ndarray:
    """``samples`` at ``factor`` times the rate, by zero-padding the spectrum.

    The window is periodic, as the simulation's is. An even length's Nyquist bin
    is split between its two images so the result stays real and unbiased.
    """
    n = samples.shape[0]
    spectrum = np.fft.rfft(samples)
    padded = np.zeros(n * factor // 2 + 1, dtype=complex)
    padded[: spectrum.shape[0]] = spectrum
    if n % 2 == 0:
        padded[n // 2] *= 0.5
    return np.fft.irfft(padded, n * factor) * factor


# --------------------------------------------------------------------------
# Constellation analysis
# --------------------------------------------------------------------------


def estimate_frequency_offset(
    received: np.ndarray, reference: np.ndarray, symbol_rate: float
) -> float:
    """Data-aided carrier frequency offset [Hz].

    The per-symbol complex gain ``e[k] = r[k] * conj(s[k])`` is constant apart
    from noise when the two carriers agree, and rotates at the offset when they
    do not. Averaging ``e[k+1] * conj(e[k])`` across the sequence and taking its
    angle gives the mean phase step per symbol, which is the offset — and
    averaging the *product* rather than the individual angles is what keeps a
    noisy symbol from contributing a wrapped phase.

    Unambiguous only for offsets below half a symbol rate, which is the same
    Nyquist limit any real estimator has.
    """
    if received.shape != reference.shape:
        raise ValueError(f"shape mismatch: received {received.shape}, reference {reference.shape}")
    if received.size < 2:
        return 0.0

    error = received.astype(np.complex128) * np.conj(reference.astype(np.complex128))
    step = complex(np.sum(error[1:] * np.conj(error[:-1])))
    if step == 0:
        return 0.0
    return float(np.angle(step)) * symbol_rate / (2.0 * math.pi)


def measure_constellation(
    received: np.ndarray,
    reference: np.ndarray,
    constellation: np.ndarray,
    *,
    symbol_rate: float = 1.0,
    remove_frequency_offset: bool = True,
    ignore_edges: int = 0,
) -> ConstellationMeasurement:
    """Take vector-signal-analyser measurements on a received symbol sequence.

    The transmitted sequence is used to remove a common complex gain — and
    optionally a carrier frequency offset — before anything is measured. This is
    *data-aided* estimation, and it is what a bench analyser does when it is given
    the reference: a constant phase rotation or a residual AGC error is a property
    of the receiver's carrier recovery, not of the link's noise, and leaving it in
    would report it as EVM.

    What is deliberately not removed: anything varying per symbol. Noise, phase
    noise and nonlinear distortion all survive, because those are what the
    measurement is for.
    """
    if received.shape != reference.shape:
        raise ValueError(f"shape mismatch: received {received.shape}, reference {reference.shape}")
    if ignore_edges > 0:
        if 2 * ignore_edges >= received.shape[0]:
            raise ValueError(
                f"ignore_edges={ignore_edges} would discard the whole sequence "
                f"of {received.shape[0]} symbols"
            )
        received = received[ignore_edges:-ignore_edges]
        reference = reference[ignore_edges:-ignore_edges]
    if received.size == 0:
        raise ValueError("cannot measure an empty symbol sequence")

    r = received.astype(np.complex128)
    s = reference.astype(np.complex128)
    points = np.asarray(constellation).astype(np.complex128)

    reference_power = float(np.mean(np.abs(s) ** 2))
    if reference_power <= 0.0:
        raise ValueError("the reference sequence carries no power")

    def corrected(offset: float) -> tuple[float, np.ndarray, complex]:
        """Derotate by ``offset``, fit out the common gain, and report the EVM."""
        rotated = r
        if offset != 0.0:
            index = np.arange(r.shape[0], dtype=np.float64)
            rotated = r * np.exp(-2j * math.pi * offset * index / symbol_rate)
        gain = complex(np.mean(rotated * np.conj(s)) / reference_power)
        if gain != 0:
            rotated = rotated / gain
        return error_vector_magnitude(rotated, s), rotated, gain

    evm, r, gain = corrected(0.0)
    offset = 0.0
    if remove_frequency_offset:
        # Estimate, apply, and keep the correction only if it actually helped.
        #
        # The estimator averages the error phasor's turn per symbol, which assumes
        # what is left after the reference is divided out is noise. Deterministic
        # distortion breaks that: it is correlated with the data, so a PRBS whose
        # symbol order is not phase-symmetric biases the average. The bias is
        # tiny — a few parts in ten thousand of the symbol rate — but a frequency
        # error accumulates, and over a few thousand symbols parts-per-ten-
        # thousand becomes radians, which turns a 14% EVM into a meaningless one.
        #
        # A coherence test does not catch this; the spurious phasor is highly
        # coherent, because the bias is systematic rather than random. Comparing
        # the two candidates does catch it, and it also gives the correction
        # stage the property one actually wants: it can never make the
        # measurement worse than leaving it alone.
        candidate = estimate_frequency_offset(r * gain, s, symbol_rate)
        if candidate != 0.0:
            candidate_evm, candidate_r, candidate_gain = corrected(candidate)
            if candidate_evm < evm:
                evm, r, gain, offset = candidate_evm, candidate_r, candidate_gain, candidate

    bits_per_symbol = int(points.shape[0]).bit_length() - 1
    decided = nearest_indices(r, points)
    transmitted = nearest_indices(s, points)
    symbol_errors = int(np.count_nonzero(decided != transmitted))
    decided_bits = indices_to_bits(decided, bits_per_symbol)
    transmitted_bits = indices_to_bits(transmitted, bits_per_symbol)
    bit_errors = int(np.count_nonzero(decided_bits != transmitted_bits))

    return ConstellationMeasurement(
        evm=evm,
        symbols_evaluated=int(r.shape[0]),
        symbol_errors=symbol_errors,
        bits_evaluated=int(r.shape[0]) * bits_per_symbol,
        bit_errors=bit_errors,
        gain=gain,
        frequency_offset=offset,
        bits_per_symbol=bits_per_symbol,
        **_information(r, s, points, transmitted),
    )


def _information(
    received: np.ndarray, sent: np.ndarray, points: np.ndarray, indices: np.ndarray
) -> dict[str, float]:
    """The entropy of what was sent and the mutual information with what arrived.

    The channel is taken as Gaussian with the measured noise, and the prior is
    how often each point was actually sent, so a shaped alphabet is credited
    with its shaping. Computed in the log domain: at high SNR every likelihood
    but one underflows.
    """
    counts = np.bincount(indices, minlength=points.shape[0]).astype(np.float64)
    prior = counts / counts.sum()
    used = prior > 0.0
    entropy = float(-np.sum(prior[used] * np.log2(prior[used])))
    variance = float(np.mean(np.abs(received - sent) ** 2))
    if variance <= 0.0:
        return {"entropy": entropy, "mutual_information": entropy}
    log_q = -(np.abs(received[:, None] - points[None, used]) ** 2) / variance
    log_mix = np.logaddexp.reduce(log_q + np.log(prior[used])[None, :], axis=1)
    log_own = -(np.abs(received - sent) ** 2) / variance
    information = float(np.mean(log_own - log_mix) / math.log(2.0))
    return {"entropy": entropy, "mutual_information": min(information, entropy)}


def constellation_histogram(
    symbols: np.ndarray,
    constellation: np.ndarray,
    *,
    bins: int = 128,
    extent: float = 1.6,
) -> ConstellationHistogram:
    """Bin a symbol sequence into a constellation diagram.

    ``extent`` is in units of the largest constellation point's magnitude, so the
    window frames the alphabet rather than the noise: a default of 1.6 leaves room
    for the scatter around the outer points without letting a handful of far
    outliers set the scale and squeeze everything into the centre.

    Symbols outside the window are dropped rather than piled into the edge bins —
    an edge bin that accumulates every outlier looks like a real cluster.
    """
    if bins < 2:
        raise ValueError(f"bins must be >= 2, got {bins}")
    if extent <= 0.0:
        raise ValueError(f"extent must be positive, got {extent}")

    points = np.asarray(constellation).astype(np.complex128)
    scale = float(np.abs(points).max()) if points.size else 1.0
    if scale <= 0.0:
        scale = 1.0
    limit = extent * scale
    edges = np.linspace(-limit, limit, bins + 1)

    values = np.asarray(symbols).astype(np.complex128)
    counts, quadrature_edges, inphase_edges = np.histogram2d(
        values.imag, values.real, bins=(edges, edges)
    )
    return ConstellationHistogram(
        counts=counts,
        inphase_edges=inphase_edges,
        quadrature_edges=quadrature_edges,
        reference=points,
    )
