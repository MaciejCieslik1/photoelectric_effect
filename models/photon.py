from dataclasses import dataclass

from utils.constants import PLANCK_CONST_EV, SPEED_OF_LIGHT
from utils.exceptions import InvalidSimulationParameterError


@dataclass(slots=True)
class Photon:
    x: float
    y: float
    wavelength: float
    velocity_x: float
    velocity_y: float
    active: bool = True

    def __post_init__(self) -> None:
        if self.wavelength <= 0.0:
            raise InvalidSimulationParameterError(f"Wavelength must be a positive number, got: {self.wavelength}")

    def calc_frequency(self) -> float:
        return SPEED_OF_LIGHT / self.wavelength

    def calc_energy_ev(self) -> float:
        return PLANCK_CONST_EV * self.calc_frequency()

    def update_position(self, dt: float) -> None:
        if not self.active:
            return
        if dt <= 0.0:
            raise InvalidSimulationParameterError(f"Time step dt must be positive, got: {dt}")
        self.x += self.velocity_x * dt
        self.y += self.velocity_y * dt

    def deactivate(self) -> None:
        self.active = False