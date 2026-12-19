"""Maiman Studio — simulation of optical communication links and photonic systems.

Named for Theodore Maiman, who built the first working laser in May 1960.

The public surface is deliberately small. Everything the GUI will eventually do
goes through it: if a feature is not reachable from here, it does not exist.

    >>> from maiman import SimulationContext, Graph
    >>> from maiman.components import CWLaser, Fiber, PowerMeter
    >>> ctx = SimulationContext(bit_rate=10e9, samples_per_symbol=16, sequence_length=64)
    >>> g = Graph(ctx)
    >>> laser = g.add(CWLaser(power=0.0, wavelength=1550.0))
    >>> fiber = g.add(Fiber(length=80.0, attenuation=0.2))
    >>> meter = g.add(PowerMeter())
    >>> g.chain(laser, fiber, meter)
    >>> round(g.run()[meter].power_dbm, 3)
    -16.0
"""

from __future__ import annotations

from .analysis import theoretical_ber
from .component import BoolParam, Component, Param, Port, PortGroup, PortType
from .context import SimulationContext
from .graph import CycleError, Graph, GraphError, Results
from .laser import LaserParameters, LaserWaveform, integrate_rate_equations
from .netlist import (
    Netlist,
    NetlistError,
    circuit_from_netlist,
    load_netlist,
    missing_cells,
    parse_netlist,
)
from .pdk import PDK, PDKError, load_pdk, pdk_from_dict
from .project import ProjectError, flatten_subcircuits, load, save, to_python
from .registry import UnknownComponentError, manifests, registered_names
from .signals import (
    Band,
    BandPower,
    BinarySignal,
    ElectricalSignal,
    EyeHistogram,
    EyeMeasurement,
    NoiseBin,
    NoiseShape,
    OpticalSignal,
    PowerReading,
)
from .sweep import GoalSeekResult, SweepPoint, SweepResult, goal_seek, sweep
from .transient import (
    METASTABLE_LIFETIME,
    ControlledTransient,
    ErbiumSpectrum,
    GainTransient,
    PumpControl,
    SpectralTransient,
    controlled_gain_transient,
    effective_time_constant,
    gain_transient,
    saturating_power,
    saturating_weights,
    self_saturation_weight,
    self_saturation_weight_spectral,
    spectral_ase_noise_bin,
    spectral_ase_psd,
    spectral_ase_shape,
    spectral_gain_transient,
    spectral_n_sp,
    step_schedule,
)

__version__ = "0.17.0"

__all__ = [
    "METASTABLE_LIFETIME",
    "PDK",
    "Band",
    "BandPower",
    "BinarySignal",
    "BoolParam",
    "Component",
    "ControlledTransient",
    "CycleError",
    "ElectricalSignal",
    "ErbiumSpectrum",
    "EyeHistogram",
    "EyeMeasurement",
    "GainTransient",
    "GoalSeekResult",
    "Graph",
    "GraphError",
    "LaserParameters",
    "LaserWaveform",
    "Netlist",
    "NetlistError",
    "NoiseBin",
    "NoiseShape",
    "OpticalSignal",
    "PDKError",
    "Param",
    "Port",
    "PortGroup",
    "PortType",
    "PowerReading",
    "ProjectError",
    "PumpControl",
    "Results",
    "SimulationContext",
    "SpectralTransient",
    "SweepPoint",
    "SweepResult",
    "UnknownComponentError",
    "__version__",
    "circuit_from_netlist",
    "controlled_gain_transient",
    "effective_time_constant",
    "flatten_subcircuits",
    "gain_transient",
    "goal_seek",
    "integrate_rate_equations",
    "load",
    "load_netlist",
    "load_pdk",
    "manifests",
    "missing_cells",
    "parse_netlist",
    "pdk_from_dict",
    "registered_names",
    "saturating_power",
    "saturating_weights",
    "save",
    "self_saturation_weight",
    "self_saturation_weight_spectral",
    "spectral_ase_noise_bin",
    "spectral_ase_psd",
    "spectral_ase_shape",
    "spectral_gain_transient",
    "spectral_n_sp",
    "step_schedule",
    "sweep",
    "theoretical_ber",
    "to_python",
]

# Importing the built-in library is what registers it: a component becomes
# available to project files when its module is imported, and the built-ins
# should always be. Third-party components register the same way, when their
# package is imported.
from . import components as components
