import math
import random

from utils.constants import (ELECTRON_MASS, ELEMENTARY_CHARGE, MIN_LIGHT_WAVE_LENGTH, MAX_LIGHT_WAVE_LENGTH, PLANCK_CONST_EV,
                             SPEED_OF_LIGHT, WORK_FUNCTIONS_EV, )
from engine.engine_snapshot import EngineSnapshot
from utils.exceptions import InvalidSimulationParameterError, InvalidMetalError
from models.electron import Electron
from models.metal import Metal
from models.photon import Photon

class PhotoelectricEngine:
    def __init__(self,
        metal_name: str = "Cesium",
        wavelength: float = 450e-9, # [m]
        intensity: float = 1.0, # normalized intensity
        voltage: float = 0.0, # [V] positive = accelerating, negative = retarding
        electrode_distance: float = 0.05, # [m]
        chamber_height: float = 0.04, # [m]
        photons_per_second_base: float = 25.0,
        photon_speed_simulation: float = 0.15,  # [m/s] visual photon speed inside the chamber
        seed: int | None = None) -> None:

        self.validate_positive("electrode_distance", electrode_distance)
        self.validate_positive("chamber_height", chamber_height)
        self.validate_non_negative("photons_per_second_base", photons_per_second_base)
        self.validate_non_negative("photon_speed_sim", photon_speed_simulation)

        self.electrode_distance = electrode_distance
        self.chamber_height = chamber_height
        self.photons_per_second_base = photons_per_second_base
        self.photon_speed_simulation = photon_speed_simulation

        self.metal = self.create_metal(metal_name)
        self.validate_wavelength(wavelength)
        self.wavelength = wavelength
        self.validate_non_negative("intensity", intensity)
        self.intensity = intensity
        self.voltage = voltage

        self.rng = random.Random(seed)
        self.spawn_accumulator: float = 0.0

        self.photons: list[Photon] = []
        self.electrons: list[Electron] = []

        self.emitted_count: int = 0
        self.collected_count: int = 0
        self.returned_count: int = 0
        self.collected_in_window: int = 0
        self.window_time: float = 0.0 # [s]
        self.photocurrent: float = 0.0 # [A]

    @classmethod
    def validate_positive(cls, name: str, value: float) -> None:
        if value <= 0.0:
            raise InvalidSimulationParameterError(f"Parameter '{name}' must be greater than 0, got: {value}")

    @classmethod
    def validate_non_negative(cls, name: str, value: float) -> None:
        if value < 0.0:
            raise InvalidSimulationParameterError(f"Parameter '{name}' must not be negative, got: {value}")

    @staticmethod
    def create_metal(metal_name: str) -> Metal:
        if metal_name not in WORK_FUNCTIONS_EV:
            available = ", ".join(WORK_FUNCTIONS_EV.keys())
            raise InvalidMetalError(f"Unknown metal: '{metal_name}'. Available metals: {available}")

        return Metal(name=metal_name, work_function=WORK_FUNCTIONS_EV[metal_name])

    def validate_wavelength(self, wavelength: float) -> None:
        self.validate_positive("wavelength", wavelength)
        if not (MIN_LIGHT_WAVE_LENGTH <= wavelength <= MAX_LIGHT_WAVE_LENGTH):
            message = f"Wavelength {wavelength:.3e} m is outside allowed range {MIN_LIGHT_WAVE_LENGTH:.3e}, {MAX_LIGHT_WAVE_LENGTH:.3e}]m"
            raise InvalidSimulationParameterError(message)

    def reset(self) -> None:
        self.photons.clear()
        self.electrons.clear()
        self.spawn_accumulator = 0.0
        self.emitted_count = 0
        self.collected_count = 0
        self.returned_count = 0
        self.collected_in_window = 0
        self.window_time = 0.0
        self.photocurrent = 0.0

    def current_photon_energy_ev(self) -> float:
        frequency = SPEED_OF_LIGHT / self.wavelength # f [1/s] = c / s
        return PLANCK_CONST_EV * frequency  # E [eV] = h * f

    def calc_electron_acceleration_x(self) -> float:
        # a [m/s^2] = e * U / (d * m)
        return ELEMENTARY_CHARGE * self.voltage / (self.electrode_distance * ELECTRON_MASS)

    def proceed_step(self, dt: float) -> None:
        self.validate_non_negative("dt", dt)
        if dt == 0.0:
            return

        self.spawn_photons(dt)
        self.update_photons(dt)
        self.update_electrons(dt)
        self.update_photocurrent(dt)
        self.cleanup_inactive()

    def spawn_photons(self, dt: float) -> None:
        PHOTON_SPAWN_X_RATIO = 0.85
        PHOTON_SPAWN_Y_MIN_RATIO = 0.15
        PHOTON_SPAWN_Y_MAX_RATIO = 0.85
        PHOTON_TARGET_Y_MIN_RATIO = 0.2
        PHOTON_TARGET_Y_MAX_RATIO = 0.8
        X_STARTING_COORD = 0.0

        rate = self.photons_per_second_base * self.intensity
        self.spawn_accumulator += rate * dt

        while self.spawn_accumulator >= 1.0:
            self.spawn_accumulator -= 1.0

            spawn_x = self.electrode_distance * PHOTON_SPAWN_X_RATIO
            spawn_y = self.rng.uniform(self.chamber_height * PHOTON_SPAWN_Y_MIN_RATIO, self.chamber_height * PHOTON_SPAWN_Y_MAX_RATIO)
            target_y = self.rng.uniform(self.chamber_height * PHOTON_TARGET_Y_MIN_RATIO, self.chamber_height * PHOTON_TARGET_Y_MAX_RATIO)

            dx = X_STARTING_COORD - spawn_x
            dy = target_y - spawn_y
            dist = math.hypot(dx, dy) or 1.0

            vx = self.photon_speed_simulation * (dx / dist)
            vy = self.photon_speed_simulation * (dy / dist)

            self.photons.append(Photon(x=spawn_x, y=spawn_y, wavelength=self.wavelength, velocity_x=vx, velocity_y=vy, active=True))

    def update_photons(self, dt: float) -> None:
        for photon in self.photons:
            if not photon.active:
                continue
            photon.update_position(dt)

            if photon.x <= 0.0:
                photon.x = 0.0
                photon.deactivate()
                self.try_emit_electron(y_position=photon.y, photon_energy_ev=photon.calc_energy_ev())

    def try_emit_electron(self, y_position: float, photon_energy_ev: float) -> None:
        ELECTRON_SPAWN_DISPERSION = 0.25 # [rad] = around 14.3 degree
        ELECTRON_CATHODE_SPAWN_OFFSET = 0.0005

        if not self.metal.can_emit(photon_energy_ev):
            return

        kinetic_energy_max = self.metal.calc_max_kinetic_energy_ev(photon_energy_ev)
        angle_rad = self.rng.uniform(-ELECTRON_SPAWN_DISPERSION, ELECTRON_SPAWN_DISPERSION)

        electron = Electron(x=ELECTRON_CATHODE_SPAWN_OFFSET, y=y_position, velocity_x=0.0, velocity_y=0.0)
        electron.apply_kinetic_energy_ev(energy_ev=kinetic_energy_max, angle_rad=angle_rad)
        self.electrons.append(electron)
        self.emitted_count += 1

    def update_electrons(self, dt: float) -> None:
        acceleration_x = self.calc_electron_acceleration_x()

        for electron in self.electrons:
            if not electron.active:
                continue

            electron.update(dt=dt, acceleration_x=acceleration_x, acceleration_y=0.0)

            if electron.x >= self.electrode_distance:
                electron.deactivate()
                self.collected_count += 1
                self.collected_in_window += 1

            elif electron.x <= 0.0:
                electron.deactivate()
                self.returned_count += 1

            elif electron.y < 0.0 or electron.y > self.chamber_height:
                electron.deactivate()

    def update_photocurrent(self, dt: float) -> None:
        WINDOW_DURATION = 0.25

        self.window_time += dt
        if self.window_time >= WINDOW_DURATION:
            rate_electrons_per_second = self.collected_in_window / self.window_time
            self.photocurrent = rate_electrons_per_second * ELEMENTARY_CHARGE
            self.collected_in_window = 0
            self.window_time = 0.0

    def cleanup_inactive(self) -> None:
        self.photons = [photon for photon in self.photons if photon.active]
        self.electrons = [electron for electron in self.electrons if electron.active]

    def get_snapshot(self) -> EngineSnapshot:
        energy_ev = self.current_photon_energy_ev()

        return EngineSnapshot(
            photons=[(photon.x, photon.y, photon.wavelength, photon.active) for photon in self.photons],
            electrons=[(electron.x, electron.y, electron.kinetic_energy, electron.active) for electron in self.electrons],
            photon_energy_ev=energy_ev,
            max_kinetic_energy_ev=self.metal.calc_max_kinetic_energy_ev(energy_ev),
            stopping_potential=self.metal.calc_stopping_potential_v(energy_ev),
            threshold_frequency=self.metal.calc_threshold_frequency(),
            threshold_wavelength=self.metal.calc_threshold_wavelength(),
            can_emit=self.metal.can_emit(energy_ev),
            emitted_count=self.emitted_count,
            collected_count=self.collected_count,
            returned_count=self.returned_count,
            photocurrent=self.photocurrent,
        )