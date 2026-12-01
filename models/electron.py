from dataclasses import dataclass
import math

from utils.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from utils.exceptions import InvalidSimulationParameterError

@dataclass(slots=True)
class Electron:
    x: float
    y: float
    velocity_x: float
    velocity_y: float
    kinetic_energy: float = 0.0  # [eV]
    was_emitted: bool = False
    active: bool = True

    def __post_init__(self) -> None:
        if self.kinetic_energy < 0.0:
            raise InvalidSimulationParameterError(f"Electron kinetic energy cannot be negative, got: {self.kinetic_energy}")

    def apply_kinetic_energy_ev(self, energy_ev: float, angle_rad: float = 0.0) -> None:
        self.kinetic_energy = max(0.0, energy_ev)
        self.was_emitted = self.kinetic_energy > 0.0

        energy_j = self.kinetic_energy * ELEMENTARY_CHARGE
        speed = math.sqrt((2.0 * energy_j) / ELECTRON_MASS) # v = sqrt(2 * E / m)

        self.velocity_x = speed * math.cos(angle_rad)
        self.velocity_y = speed * math.sin(angle_rad)

    def calc_speed(self) -> float:
        return math.hypot(self.velocity_x, self.velocity_y)

    def update(self, dt: float, acceleration_x: float = 0.0, acceleration_y: float = 0.0) -> None:
        if not self.active:
            return

        if dt <= 0.0:
            raise InvalidSimulationParameterError(f"Time step dt must be a positive number, got: {dt}")

        self.x += self.velocity_x * dt + 0.5 * acceleration_x * (dt ** 2) # xk = x0 + v0 * dt + 0.5 * a * dt^2
        self.y += self.velocity_y * dt + 0.5 * acceleration_y * (dt ** 2)

        self.velocity_x += acceleration_x * dt
        self.velocity_y += acceleration_y * dt

        speed_squared = self.velocity_x ** 2 + self.velocity_y ** 2
        energy_j = 0.5 * ELECTRON_MASS * speed_squared # E = 0.5 * m * v^2
        self.kinetic_energy = energy_j / ELEMENTARY_CHARGE

    def deactivate(self) -> None:
        self.active = False