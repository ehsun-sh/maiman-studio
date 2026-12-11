"""A long-period fibre grating: the core's light handed to the cladding, and lost there.

A Bragg grating's period is half a wavelength, and it couples the core mode to
itself travelling backwards. Stretch the period to hundreds of microns and the
phase matching changes partner: the core mode now couples *forwards*, to modes of
the cladding, at the wavelengths where ``(n_core - n_cladding,m) * period`` is
one wavelength. The cladding light is stripped by the coating, so what comes out
is the input with a notch cut at each of those wavelengths -- broad notches,
tens of nanometres, where a Bragg grating's are fractions of one.

Where the notches sit depends on the cladding modes, and they feel the glass-air
boundary. That is the property this device is used for: dip a long-period
grating in a liquid and its notches move, which is a refractometer with no
electronics in the fibre. Setting ``surrounding_index`` is that experiment.

Everything below is computed by :mod:`maiman.modes` -- the effective indices,
their dispersion, and the overlaps that set each notch's depth -- and nothing is
a fitted constant.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from ..circuit import SMatrix
from ..component import BoolParam, Param, PortType
from ..context import SimulationContext
from ..modes import StepIndexFibre
from ..photonics import long_period_grating, long_period_resonances
from ..signals import OpticalSignal, Signal
from .photonic import ScatteringDevice, apply_response, port_response, solve_once

#: Spectral resolution an ASE bin is averaged at [Hz]. A long-period notch is
#: tens of nanometres wide, thousands of gigahertz, so ten is far finer than any
#: feature in the response.
RESOLUTION = 10e9


class LongPeriodGrating(ScatteringDevice):
    """Couples the core mode to cladding modes, and transmits what is left.

    **What it models.** Coupled-mode theory between the core's LP01 and the first
    ``cladding_modes`` cladding modes of the same azimuthal order -- the only
    ones an untilted grating written evenly across the core can reach. The
    coupled equations for a uniform grating have constant coefficients, so they
    are solved exactly, all modes at once, by diagonalising a small matrix at
    every frequency. A notch's depth is ``cos^2(kappa L)`` at its centre, and its
    width is set by how fast the two indices part with wavelength.

    **What it does not.** By default the fields are scalar LP modes, and the
    cladding-air step is not weak: set ``vector`` and the block solves the true
    HE and EH modes of :mod:`maiman.vector_modes` instead, which moves the LP04
    notch of the default grating from 1584.1 nm to 1583.0 and adds the weak EH1m
    notches the scalar model has no modes for. It costs a few seconds. By
    default the indices are constants and only the waveguide disperses; set
    ``material_dispersion`` and the glass does too (silica cladding, germania-doped
    core, the quoted indices holding at 1550 nm), which moves the notches by
    nanometres, the first cladding mode's 4.2 nm shortward.

    **The average index the writing raises.** Compensated by default. Clear
    ``dc_compensated`` and the pedestal ``index_modulation / fringe_visibility``
    lifts each mode by its own share of it, which moves every notch long by tens
    of nanometres -- 20 nm at 1e-4 -- the reason a long-period grating's
    resonance is chased during exposure. :meth:`resonances` then reports them on
    the fibre with its core raised by the pedestal, which the notches agree with
    to half a percent.

    **Two of them.** A single grating's cladding light is taken to be lost, as it
    is under a coating. Set ``pair`` and the grating is written twice,
    ``separation`` apart over bare fibre, and the second recouples what the first
    handed to the cladding: a Mach-Zehnder inside one fibre, its notch filled
    with fringes ``lambda^2 / (dn_g d)`` apart. ``gap_loss`` is what the cladding
    modes lose on the way, which washes the fringes out.
    """

    display_name = "Long-Period Grating"
    category = "Passive"

    period = Param(500.0, unit="um", min=50.0, max=2000.0, doc="Grating period")
    length = Param(25.0, unit="mm", min=0.1, max=500.0, doc="Written length")
    index_modulation = Param(
        3e-4, unit="", min=0.0, max=1e-2, doc="Index modulation of the core, as for a Bragg grating"
    )
    dc_compensated = BoolParam(
        True, doc="The writing held the average index flat", group="Advanced"
    )
    fringe_visibility = Param(
        1.0,
        unit="",
        min=0.01,
        max=1.0,
        doc="Fringe amplitude over the average index it sits on",
        applies_when="!dc_compensated",
        group="Advanced",
    )
    core_radius = Param(4.1, unit="um", min=0.5, max=50.0, doc="Core radius", group="Fibre")
    cladding_radius = Param(
        62.5, unit="um", min=5.0, max=500.0, doc="Cladding radius", group="Fibre"
    )
    core_index = Param(
        1.4492, unit="", min=1.0, max=4.0, doc="Core refractive index", group="Fibre"
    )
    cladding_index = Param(
        1.4440, unit="", min=1.0, max=4.0, doc="Cladding refractive index", group="Fibre"
    )
    surrounding_index = Param(
        1.0,
        unit="",
        min=1.0,
        max=4.0,
        doc="What the fibre sits in: 1 is air, 1.333 water. Moves every notch",
    )
    cladding_modes = Param(
        8.0,
        unit="",
        min=1.0,
        max=40.0,
        doc="Cladding modes coupled, highest index first",
        group="Advanced",
    )
    vector = BoolParam(
        False,
        doc="Solve the true HE and EH modes instead of the scalar LP ones. Slower",
        group="Advanced",
    )
    pair = BoolParam(
        False,
        doc="Write it twice, the cladding bare between: a Mach-Zehnder inside the fibre",
        group="Pair",
    )
    separation = Param(
        50.0,
        unit="mm",
        min=0.0,
        max=1000.0,
        doc="From the end of one grating to the start of the next",
        applies_when="pair",
        group="Pair",
    )
    gap_loss = Param(
        0.0,
        unit="dB",
        min=0.0,
        max=60.0,
        doc="Power the cladding modes lose between the two",
        applies_when="pair",
        group="Pair",
    )
    material_dispersion = BoolParam(
        False,
        doc="Let the glass disperse: silica cladding, germania-doped core, "
        "the indices above holding at 1550 nm",
        group="Fibre",
    )

    inputs = {"in": PortType.OPTICAL}
    outputs = {"transmitted": PortType.OPTICAL}

    def fibre(self) -> StepIndexFibre:
        """The fibre the grating is written in, in SI units."""
        return StepIndexFibre(
            core_radius=self.si("core_radius"),
            cladding_radius=self.si("cladding_radius"),
            core_index=self.core_index,
            cladding_index=self.cladding_index,
            surrounding_index=self.surrounding_index,
            material_dispersion=self.material_dispersion,
        )

    def _coupled_modes(self) -> int:
        """How many cladding modes to couple: twice as many in the vector solver.

        ``cladding_modes`` counts the LP0m the scalar model reaches. The vector
        solver reaches the same depth in the spectrum by solving every cladding
        mode of order one, which is those modes -- as HE1m -- and the EH1m in
        between them, so it needs twice the count for the same reach.
        """
        count = int(self.cladding_modes)
        return 2 * count if self.vector else count

    def spectral_window(self) -> tuple[float, float]:
        """Half a micron of band: its notches are tens of nanometres wide and far apart."""
        return 1.2e-6, 1.7e-6

    def resonances(self, band: tuple[float, float] = (1.2e-6, 1.7e-6)) -> list[tuple[int, float]]:
        """``(cladding mode rank, wavelength [m])`` for every notch inside ``band``.

        With ``vector`` set, the rank counts order-one modes of both families,
        so the notch an LP0m cuts is an odd rank. Uncompensated, on the fibre
        with its core raised by the pedestal.
        """
        fibre = self.fibre()
        if not self.dc_compensated:
            fibre = replace(
                fibre, core_index=fibre.core_index + self.index_modulation / self.fringe_visibility
            )
        return long_period_resonances(
            fibre,
            period=self.si("period"),
            count=self._coupled_modes(),
            band=band,
            vector=self.vector,
        )

    def run(self, ctx: SimulationContext, inputs: dict[str, Signal]) -> dict[str, Signal]:
        signal: OpticalSignal = inputs["in"]
        response = port_response(self._matrix_factory(), "out", "in")
        return {"transmitted": apply_response(signal, response, resolution=RESOLUTION)}

    def _matrix_factory(self, polarization: str = "te") -> Callable[[np.ndarray], SMatrix]:
        # ``polarization`` is accepted and ignored: LP modes are the scalar
        # approximation, in which the two polarizations are degenerate.
        fibre = self.fibre()
        period = self.si("period")
        length = self.si("length")
        modulation = self.index_modulation
        count = self._coupled_modes()
        vector = self.vector
        separation = self.si("separation") if self.pair else None
        # Raw dB: the unit machinery already turns a dB parameter into a ratio.
        gap_loss = self.gap_loss
        visibility = None if self.dc_compensated else self.fringe_visibility
        return solve_once(
            lambda f: long_period_grating(
                f,
                fibre=fibre,
                period=period,
                length=length,
                index_modulation=modulation,
                cladding_modes=count,
                vector=vector,
                separation=separation,
                gap_loss_db=gap_loss,
                visibility=visibility,
            )
        )
