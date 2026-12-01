from dataclasses import dataclass, field

from utils.constants import (ENERGY_TOLERANCE_EV, EV_TO_JOULE_FACTOR, PLANCK_CONST_EV, PLANCK_CONST_SI, SPEED_OF_LIGHT)
from utils.exceptions import InvalidMetalError

@dataclass(slots=True)
class Metal:
    name: str
    work_function: float  # [eV]
    work_function_j: float = field(init=False)

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise InvalidMetalError("Metal name must not be empty.")

        if self.work_function <= 0.0:
            raise InvalidMetalError(f"Work function must be a positive number, got: {self.work_function}")

        self.work_function_j = self.work_function * EV_TO_JOULE_FACTOR

    def calc_threshold_frequency(self) -> float:
        return self.work_function / PLANCK_CONST_EV

    def calc_threshold_wavelength(self) -> float:
        return (PLANCK_CONST_SI * SPEED_OF_LIGHT) / self.work_function_j # l = h * c / EW

    def can_emit(self, photon_energy_ev: float) -> bool:
        return photon_energy_ev + ENERGY_TOLERANCE_EV >= self.work_function

    def calc_max_kinetic_energy_ev(self, photon_energy_ev: float) -> float:
        if not self.can_emit(photon_energy_ev):
            return 0.0
        return max(0.0, photon_energy_ev - self.work_function)

    def calc_stopping_potential_v(self, photon_energy_ev: float) -> float:
        return self.calc_max_kinetic_energy_ev(photon_energy_ev)  # [eV / 1e => V]