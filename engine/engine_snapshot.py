from dataclasses import dataclass

@dataclass(slots=True)
class EngineSnapshot:
    photons: list[tuple[float, float, float, bool]]      # (x, y, wavelength, active)
    electrons: list[tuple[float, float, float, bool]]    # (x, y, kinetic_energy_ev, active)
    photon_energy_ev: float # [eV]
    max_kinetic_energy_ev: float # [eV]
    stopping_potential: float # [V]
    threshold_frequency: float # [1/s]
    threshold_wavelength: float # [m]
    can_emit: bool
    emitted_count: int
    collected_count: int
    returned_count: int
    photocurrent: float # [A]