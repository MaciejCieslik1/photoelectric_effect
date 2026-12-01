import math
import pytest
from utils.constants import (ELECTRON_MASS, ELEMENTARY_CHARGE, MAX_LIGHT_WAVE_LENGTH, MIN_LIGHT_WAVE_LENGTH,
    PLANCK_CONST_EV, SPEED_OF_LIGHT, WORK_FUNCTIONS_EV,)
from engine.engine_snapshot import EngineSnapshot
from engine.photoelectric_engine import PhotoelectricEngine
from utils.exceptions import InvalidMetalError, InvalidSimulationParameterError
from models.electron import Electron
from models.photon import Photon

CESIUM_WORK_FUNCTION = WORK_FUNCTIONS_EV["Cesium"]

def photon_energy_ev(wavelength: float) -> float:
    return PLANCK_CONST_EV * SPEED_OF_LIGHT / wavelength

def make_engine(**kwargs) -> PhotoelectricEngine:
    kwargs.setdefault("seed", 1)
    return PhotoelectricEngine(**kwargs)

def make_photon_near_cathode(wavelength: float = 450e-9, y: float = 0.02) -> Photon:
    return Photon(x=0.5e-9, y=y, wavelength=wavelength, velocity_x=-1.0, velocity_y=0.0)

@pytest.fixture
def engine() -> PhotoelectricEngine:
    return make_engine()


class TestInitialization:
    def test_default_parameters(self, engine):
        assert engine.metal.name == "Cesium"
        assert engine.metal.work_function == pytest.approx(CESIUM_WORK_FUNCTION)
        assert engine.wavelength == 450e-9
        assert engine.intensity == 1.0
        assert engine.voltage == 0.0

    def test_initial_state_is_empty(self, engine):
        assert engine.photons == []
        assert engine.electrons == []
        assert engine.emitted_count == 0
        assert engine.collected_count == 0
        assert engine.returned_count == 0
        assert engine.collected_in_window == 0
        assert engine.window_time == 0.0
        assert engine.photocurrent == 0.0
        assert engine.spawn_accumulator == 0.0

    @pytest.mark.parametrize("metal_name", list(WORK_FUNCTIONS_EV))
    def test_all_known_metals_can_be_created(self, metal_name):
        eng = make_engine(metal_name=metal_name)
        assert eng.metal.name == metal_name
        assert eng.metal.work_function == pytest.approx(WORK_FUNCTIONS_EV[metal_name])

    def test_unknown_metal_raises(self):
        with pytest.raises(InvalidMetalError) as exc:
            make_engine(metal_name="Unobtainium")
        assert "Cesium" in str(exc.value)

    @pytest.mark.parametrize("name", ["", "cesium", "CESIUM"])
    def test_metal_name_is_case_sensitive(self, name):
        with pytest.raises(InvalidMetalError):
            make_engine(metal_name=name)

    @pytest.mark.parametrize("wavelength", [MIN_LIGHT_WAVE_LENGTH, MAX_LIGHT_WAVE_LENGTH, 550e-9])
    def test_valid_wavelengths(self, wavelength):
        assert make_engine(wavelength=wavelength).wavelength == wavelength

    @pytest.mark.parametrize("wavelength", [0.0, -450e-9, MIN_LIGHT_WAVE_LENGTH * 0.99, MAX_LIGHT_WAVE_LENGTH * 1.01, 1e-3])
    def test_invalid_wavelengths(self, wavelength):
        with pytest.raises(InvalidSimulationParameterError):
            make_engine(wavelength=wavelength)

    @pytest.mark.parametrize("param, value", [("electrode_distance", 0.0), ("electrode_distance", -0.01), ("chamber_height", 0.0),
            ("chamber_height", -0.01), ("photons_per_second_base", -1.0), ("photon_speed_simulation", -0.1), ("intensity", -0.5)])
    def test_invalid_numeric_parameters(self, param, value):
        with pytest.raises(InvalidSimulationParameterError):
            make_engine(**{param: value})

    def test_zero_intensity_and_zero_rate_are_allowed(self):
        make_engine(intensity=0.0)
        make_engine(photons_per_second_base=0.0)

    @pytest.mark.parametrize("voltage", [-10.0, 0.0, 10.0])
    def test_voltage_of_any_sign_is_allowed(self, voltage):
        assert make_engine(voltage=voltage).voltage == voltage

    def test_exceptions_are_value_errors(self):
        with pytest.raises(ValueError):
            make_engine(electrode_distance=-1.0)
        with pytest.raises(ValueError):
            make_engine(metal_name="X")


class TestPhysics:
    @pytest.mark.parametrize("wavelength", [380e-9, 450e-9, 550e-9, 780e-9])
    def test_photon_energy(self, wavelength):
        eng = make_engine(wavelength=wavelength)
        assert eng.current_photon_energy_ev() == pytest.approx(photon_energy_ev(wavelength))

    def test_shorter_wavelength_means_higher_energy(self):
        blue = make_engine(wavelength=400e-9).current_photon_energy_ev()
        red = make_engine(wavelength=700e-9).current_photon_energy_ev()
        assert blue > red

    def test_acceleration_formula(self):
        eng = make_engine(voltage=2.0, electrode_distance=0.05)
        expected = ELEMENTARY_CHARGE * 2.0 / (0.05 * ELECTRON_MASS)
        assert eng.calc_electron_acceleration_x() == pytest.approx(expected)

    def test_acceleration_is_zero_without_voltage(self):
        assert make_engine(voltage=0.0).calc_electron_acceleration_x() == 0.0

    def test_acceleration_sign_follows_voltage(self):
        assert make_engine(voltage=1.0).calc_electron_acceleration_x() > 0.0
        assert make_engine(voltage=-1.0).calc_electron_acceleration_x() < 0.0

    def test_acceleration_scales_inversely_with_distance(self):
        near = make_engine(voltage=1.0, electrode_distance=0.02).calc_electron_acceleration_x()
        far = make_engine(voltage=1.0, electrode_distance=0.04).calc_electron_acceleration_x()
        assert near == pytest.approx(2.0 * far)

class TestSpawnPhotons:
    def test_number_of_spawned_photons_matches_rate(self):
        eng = make_engine(photons_per_second_base=20.0, photon_speed_simulation=0.01)
        eng.spawn_photons(0.25)
        assert len(eng.photons) == 5

    def test_intensity_scales_spawn_rate(self):
        eng = make_engine(photons_per_second_base=20.0, intensity=2.0, photon_speed_simulation=0.01)
        eng.spawn_photons(0.25)
        assert len(eng.photons) == 10

    def test_zero_intensity_spawns_nothing(self):
        eng = make_engine(intensity=0.0)
        eng.spawn_photons(10.0)
        assert eng.photons == []

    def test_accumulator_carries_fraction_between_steps(self):
        eng = make_engine(photons_per_second_base=1.0)
        eng.spawn_photons(0.5)
        assert len(eng.photons) == 0
        assert eng.spawn_accumulator == pytest.approx(0.5)
        eng.spawn_photons(0.5)
        assert len(eng.photons) == 1
        assert eng.spawn_accumulator == pytest.approx(0.0)

    def test_spawned_photon_properties(self):
        eng = make_engine(photons_per_second_base=100.0, photon_speed_simulation=0.15)
        eng.spawn_photons(0.5)
        assert len(eng.photons) == 50

        for photon in eng.photons:
            assert photon.active
            assert photon.wavelength == eng.wavelength
            assert photon.x == pytest.approx(eng.electrode_distance * 0.85)
            assert eng.chamber_height * 0.15 <= photon.y <= eng.chamber_height * 0.85
            assert math.hypot(photon.velocity_x, photon.velocity_y) == pytest.approx(0.15)
            assert photon.velocity_x < 0.0

    def test_same_seed_gives_same_photons(self):
        a = make_engine(seed=123, photons_per_second_base=50.0)
        b = make_engine(seed=123, photons_per_second_base=50.0)
        a.spawn_photons(0.2)
        b.spawn_photons(0.2)
        assert [(p.y, p.velocity_y) for p in a.photons] == [(p.y, p.velocity_y) for p in b.photons]

    def test_different_seeds_give_different_photons(self):
        a = make_engine(seed=1, photons_per_second_base=50.0)
        b = make_engine(seed=2, photons_per_second_base=50.0)
        a.spawn_photons(0.2)
        b.spawn_photons(0.2)
        assert [p.y for p in a.photons] != [p.y for p in b.photons]


class TestUpdatePhotons:
    def test_photon_moves_and_stays_active(self, engine):
        photon = Photon(x=0.04, y=0.02, wavelength=450e-9, velocity_x=-0.1, velocity_y=0.05)
        engine.photons.append(photon)
        engine.update_photons(0.1)
        assert photon.active
        assert photon.x == pytest.approx(0.03)
        assert photon.y == pytest.approx(0.025)
        assert engine.electrons == []

    def test_photon_reaching_cathode_emits_electron(self, engine):
        photon = Photon(x=0.001, y=0.02, wavelength=450e-9, velocity_x=-1.0, velocity_y=0.0)
        engine.photons.append(photon)
        engine.update_photons(0.01)

        assert not photon.active
        assert photon.x == 0.0
        assert engine.emitted_count == 1
        assert len(engine.electrons) == 1

        electron = engine.electrons[0]
        expected_ek = photon_energy_ev(450e-9) - CESIUM_WORK_FUNCTION
        assert electron.kinetic_energy == pytest.approx(expected_ek)
        assert electron.y == pytest.approx(0.02)
        assert electron.x == pytest.approx(0.0005)
        assert electron.velocity_x > 0.0
        assert abs(math.atan2(electron.velocity_y, electron.velocity_x)) <= 0.25 + 1e-12

    def test_photon_below_threshold_is_absorbed_without_emission(self):
        eng = make_engine(metal_name="Platinum", wavelength=450e-9)
        photon = Photon(x=0.001, y=0.02, wavelength=450e-9, velocity_x=-1.0, velocity_y=0.0)
        eng.photons.append(photon)
        eng.update_photons(0.01)

        assert not photon.active
        assert eng.emitted_count == 0
        assert eng.electrons == []

    def test_inactive_photon_is_ignored(self, engine):
        photon = Photon(x=0.001, y=0.02, wavelength=450e-9, velocity_x=-1.0, velocity_y=0.0, active=False)
        engine.photons.append(photon)
        engine.update_photons(0.01)
        assert photon.x == 0.001
        assert engine.emitted_count == 0

    def test_electron_emission_angle_is_reproducible(self):
        results = []
        for _ in range(2):
            eng = make_engine(seed=7)
            eng.try_emit_electron(y_position=0.02, photon_energy_ev=photon_energy_ev(450e-9))
            results.append((eng.electrons[0].velocity_x, eng.electrons[0].velocity_y))
        assert results[0] == results[1]

class TestUpdateElectrons:
    def test_electron_reaching_anode_is_collected(self, engine):
        electron = Electron(x=engine.electrode_distance - 1e-4, y=0.02, velocity_x=1e6, velocity_y=0.0)
        engine.electrons.append(electron)
        engine.update_electrons(1e-6)

        assert not electron.active
        assert engine.collected_count == 1
        assert engine.collected_in_window == 1
        assert engine.returned_count == 0

    def test_electron_returning_to_cathode_is_counted_as_returned(self, engine):
        electron = Electron(x=1e-4, y=0.02, velocity_x=-1e6, velocity_y=0.0)
        engine.electrons.append(electron)
        engine.update_electrons(1e-6)

        assert not electron.active
        assert engine.returned_count == 1
        assert engine.collected_count == 0

    @pytest.mark.parametrize("velocity_y", [1e6, -1e6])
    def test_electron_leaving_chamber_is_deactivated_but_not_counted(self, engine, velocity_y):
        electron = Electron(x=0.02, y=0.02, velocity_x=0.0, velocity_y=velocity_y)
        engine.electrons.append(electron)
        engine.update_electrons(1e-6)

        assert not electron.active
        assert engine.collected_count == 0
        assert engine.returned_count == 0

    def test_electron_inside_chamber_stays_active(self, engine):
        electron = Electron(x=0.02, y=0.02, velocity_x=1e3, velocity_y=0.0)
        engine.electrons.append(electron)
        engine.update_electrons(1e-9)
        assert electron.active
        assert electron.x > 0.02

    def test_inactive_electron_is_ignored(self, engine):
        electron = Electron(x=0.02, y=0.02, velocity_x=1e9, velocity_y=0.0, active=False)
        engine.electrons.append(electron)
        engine.update_electrons(1.0)
        assert electron.x == 0.02
        assert engine.collected_count == 0

    def test_positive_voltage_accelerates_electron(self):
        eng = make_engine(voltage=5.0)
        electron = Electron(x=0.01, y=0.02, velocity_x=0.0, velocity_y=0.0)
        eng.electrons.append(electron)
        eng.update_electrons(1e-9)
        assert electron.velocity_x > 0.0
        assert electron.x > 0.01

    def test_negative_voltage_decelerates_electron(self):
        eng = make_engine(voltage=-5.0)
        electron = Electron(x=0.01, y=0.02, velocity_x=1e5, velocity_y=0.0)
        eng.electrons.append(electron)
        eng.update_electrons(1e-9)
        assert electron.velocity_x < 1e5

class TestPhotocurrent:
    def test_photocurrent_is_computed_after_window(self, engine):
        engine.collected_in_window = 10
        engine.update_photocurrent(0.25)
        assert engine.photocurrent == pytest.approx(10 / 0.25 * ELEMENTARY_CHARGE)
        assert engine.collected_in_window == 0
        assert engine.window_time == 0.0

    def test_photocurrent_unchanged_before_window_ends(self, engine):
        engine.collected_in_window = 10
        engine.update_photocurrent(0.1)
        assert engine.photocurrent == 0.0
        assert engine.collected_in_window == 10
        assert engine.window_time == pytest.approx(0.1)

    def test_window_accumulates_over_multiple_steps(self, engine):
        engine.collected_in_window = 5
        engine.update_photocurrent(0.1)
        engine.update_photocurrent(0.1)
        assert engine.photocurrent == 0.0
        engine.update_photocurrent(0.1)
        assert engine.photocurrent == pytest.approx(5 / 0.3 * ELEMENTARY_CHARGE)

    def test_photocurrent_drops_to_zero_when_nothing_collected(self, engine):
        engine.photocurrent = 1e-12
        engine.collected_in_window = 0
        engine.update_photocurrent(0.25)
        assert engine.photocurrent == 0.0


class TestCleanupAndReset:
    def test_cleanup_removes_inactive_objects(self, engine):
        active_photon = Photon(x=0.01, y=0.01, wavelength=450e-9, velocity_x=-0.1, velocity_y=0.0)
        dead_photon = Photon(x=0.0, y=0.01, wavelength=450e-9, velocity_x=-0.1, velocity_y=0.0, active=False)
        active_electron = Electron(x=0.01, y=0.01, velocity_x=0.0, velocity_y=0.0)
        dead_electron = Electron(x=0.01, y=0.01, velocity_x=0.0, velocity_y=0.0, active=False)
        engine.photons.extend([active_photon, dead_photon])
        engine.electrons.extend([active_electron, dead_electron])

        engine.cleanup_inactive()

        assert engine.photons == [active_photon]
        assert engine.electrons == [active_electron]

    def test_reset_clears_state(self):
        eng = make_engine(photons_per_second_base=100.0)
        eng.spawn_photons(0.1)
        eng.electrons.append(Electron(x=0.01, y=0.01, velocity_x=0.0, velocity_y=0.0))
        eng.emitted_count = 3
        eng.collected_count = 2
        eng.returned_count = 1
        eng.collected_in_window = 2
        eng.window_time = 0.1
        eng.photocurrent = 1e-15
        eng.spawn_accumulator = 0.7

        eng.reset()

        assert eng.photons == []
        assert eng.electrons == []
        assert eng.emitted_count == 0
        assert eng.collected_count == 0
        assert eng.returned_count == 0
        assert eng.collected_in_window == 0
        assert eng.window_time == 0.0
        assert eng.photocurrent == 0.0
        assert eng.spawn_accumulator == 0.0

    def test_reset_keeps_configuration(self):
        eng = make_engine(metal_name="Zinc", wavelength=380e-9, intensity=2.0, voltage=-1.5)
        eng.reset()
        assert eng.metal.name == "Zinc"
        assert eng.wavelength == 380e-9
        assert eng.intensity == 2.0
        assert eng.voltage == -1.5


class TestProceedStep:
    def test_negative_dt_raises(self, engine):
        with pytest.raises(InvalidSimulationParameterError):
            engine.proceed_step(-0.01)

    def test_zero_dt_does_nothing(self, engine):
        before = engine.get_snapshot()
        engine.proceed_step(0.0)
        assert engine.get_snapshot() == before
        assert engine.spawn_accumulator == 0.0

    def test_step_spawns_photons(self):
        eng = make_engine(photons_per_second_base=20.0, photon_speed_simulation=0.01)
        eng.proceed_step(0.25)
        assert len(eng.photons) == 5

    def test_photons_eventually_reach_cathode_and_emit_electrons(self):
        eng = make_engine(photons_per_second_base=50.0, photon_speed_simulation=0.15, voltage=5.0)
        for _ in range(100):
            eng.proceed_step(0.01)
        assert eng.emitted_count > 0

    def test_no_emission_when_photon_energy_below_work_function(self):
        eng = make_engine(metal_name="Platinum", wavelength=450e-9, photons_per_second_base=50.0)
        for _ in range(100):
            eng.proceed_step(0.01)
        assert eng.emitted_count == 0
        assert eng.electrons == []

    def test_inactive_objects_are_removed_after_step(self):
        eng = make_engine(intensity=0.0, voltage=5.0)
        eng.photons.append(make_photon_near_cathode())
        eng.proceed_step(1e-9)
        assert all(p.active for p in eng.photons)
        assert all(e.active for e in eng.electrons)
        assert eng.photons == []
        assert eng.emitted_count == 1

class TestElectronTransport:
    @staticmethod
    def run_single_photon(voltage: float, steps: int = 1000, dt: float = 1e-9, **kwargs) -> PhotoelectricEngine:
        eng = make_engine(intensity=0.0, voltage=voltage, **kwargs)
        eng.photons.append(make_photon_near_cathode(eng.wavelength))
        for _ in range(steps):
            eng.proceed_step(dt)
        return eng

    def test_zero_voltage_electron_reaches_anode(self):
        eng = self.run_single_photon(voltage=0.0)
        assert eng.emitted_count == 1
        assert eng.collected_count == 1
        assert eng.returned_count == 0

    def test_accelerating_voltage_collects_electron(self):
        eng = self.run_single_photon(voltage=5.0)
        assert eng.collected_count == 1
        assert eng.returned_count == 0

    def test_voltage_below_stopping_potential_still_collects(self):
        stopping = photon_energy_ev(450e-9) - CESIUM_WORK_FUNCTION
        eng = self.run_single_photon(voltage=-0.5 * stopping)
        assert eng.collected_count == 1

    def test_voltage_above_stopping_potential_blocks_electron(self):
        eng = self.run_single_photon(voltage=-3.0)
        assert eng.collected_count == 0
        assert eng.returned_count == 1

    def test_every_emitted_electron_is_accounted_for(self):
        eng = self.run_single_photon(voltage=-3.0)
        assert eng.emitted_count == eng.collected_count + eng.returned_count + len(eng.electrons)

class TestPhotocurrentEndToEnd:
    def test_photocurrent_after_collected_electron(self):
        eng = make_engine(intensity=0.0, voltage=0.0)
        eng.photons.append(make_photon_near_cathode(eng.wavelength))
        for _ in range(1000):
            eng.proceed_step(1e-9)

        assert eng.collected_count == 1
        assert eng.photocurrent == 0.0

        eng.proceed_step(0.25)
        total_time = 1000 * 1e-9 + 0.25
        assert eng.photocurrent == pytest.approx(ELEMENTARY_CHARGE / total_time, rel=1e-6)
        assert eng.collected_in_window == 0

    def test_photocurrent_is_zero_when_electron_is_blocked(self):
        eng = make_engine(intensity=0.0, voltage=-3.0)
        eng.photons.append(make_photon_near_cathode(eng.wavelength))
        for _ in range(1000):
            eng.proceed_step(1e-9)
        eng.proceed_step(0.25)

        assert eng.collected_count == 0
        assert eng.photocurrent == 0.0


class TestEmissionTolerance:
    def test_photon_energy_equal_to_work_function_emits_zero_energy_electron(self, engine):
        engine.try_emit_electron(y_position=0.02, photon_energy_ev=CESIUM_WORK_FUNCTION)
        assert engine.emitted_count == 1
        electron = engine.electrons[0]
        assert electron.kinetic_energy == 0.0
        assert electron.velocity_x == 0.0
        assert electron.velocity_y == 0.0

    def test_photon_energy_within_tolerance_emits(self, engine):
        engine.try_emit_electron(y_position=0.02, photon_energy_ev=CESIUM_WORK_FUNCTION - 1e-13)
        assert engine.emitted_count == 1
        assert engine.electrons[0].kinetic_energy == 0.0

    def test_photon_energy_outside_tolerance_does_not_emit(self, engine):
        engine.try_emit_electron(y_position=0.02, photon_energy_ev=CESIUM_WORK_FUNCTION - 1e-9)
        assert engine.emitted_count == 0
        assert engine.electrons == []

class TestBoundaryConditions:
    def test_electron_exactly_at_anode_is_collected(self, engine):
        electron = Electron(x=engine.electrode_distance, y=0.02, velocity_x=0.0, velocity_y=0.0)
        engine.electrons.append(electron)
        engine.update_electrons(1e-9)
        assert not electron.active
        assert engine.collected_count == 1

    def test_electron_exactly_at_cathode_is_returned(self, engine):
        electron = Electron(x=0.0, y=0.02, velocity_x=0.0, velocity_y=0.0)
        engine.electrons.append(electron)
        engine.update_electrons(1e-9)
        assert not electron.active
        assert engine.returned_count == 1

    @pytest.mark.parametrize("y", [0.0, 0.04])
    def test_electron_exactly_on_wall_stays_active(self, engine, y):
        electron = Electron(x=0.02, y=y, velocity_x=0.0, velocity_y=0.0)
        engine.electrons.append(electron)
        engine.update_electrons(1e-9)
        assert electron.active

    def test_photon_exactly_at_cathode_emits(self, engine):
        photon = Photon(x=0.0, y=0.02, wavelength=450e-9, velocity_x=0.0, velocity_y=0.0)
        engine.photons.append(photon)
        engine.update_photons(1e-9)
        assert not photon.active
        assert engine.emitted_count == 1

    def test_electrode_distance_smaller_than_spawn_offset(self):
        eng = make_engine(electrode_distance=0.0004)
        eng.try_emit_electron(y_position=0.02, photon_energy_ev=photon_energy_ev(450e-9))
        eng.update_electrons(1e-9)
        assert eng.collected_count == 1

class TestZeroPhotonSpeed:
    def test_photons_do_not_move_and_nothing_is_emitted(self):
        eng = make_engine(photon_speed_simulation=0.0, photons_per_second_base=20.0)
        for _ in range(10):
            eng.proceed_step(0.25)

        assert len(eng.photons) > 0
        assert all(p.x == pytest.approx(eng.electrode_distance * 0.85) for p in eng.photons)
        assert eng.emitted_count == 0

class TestRuntimeParameterChanges:
    def test_voltage_change_affects_acceleration(self, engine):
        engine.voltage = 2.0
        expected = ELEMENTARY_CHARGE * 2.0 / (engine.electrode_distance * ELECTRON_MASS)
        assert engine.calc_electron_acceleration_x() == pytest.approx(expected)

    def test_wavelength_change_affects_snapshot_and_new_photons(self):
        eng = make_engine(wavelength=450e-9, photons_per_second_base=20.0, photon_speed_simulation=0.01)
        eng.wavelength = 700e-9

        assert eng.get_snapshot().can_emit is False
        eng.spawn_photons(0.25)
        assert all(p.wavelength == 700e-9 for p in eng.photons)

    def test_already_spawned_photon_keeps_its_wavelength(self, engine):
        photon = Photon(x=0.001, y=0.02, wavelength=450e-9, velocity_x=-1.0, velocity_y=0.0)
        engine.photons.append(photon)
        engine.wavelength = 700e-9
        engine.update_photons(0.01)
        assert engine.emitted_count == 1

    def test_intensity_change_affects_spawn_rate(self):
        eng = make_engine(photons_per_second_base=20.0, photon_speed_simulation=0.01)
        eng.intensity = 0.0
        eng.spawn_photons(0.25)
        assert eng.photons == []
        eng.intensity = 1.0
        eng.spawn_photons(0.25)
        assert len(eng.photons) == 5


class TestResetAndRng:
    def test_reset_does_not_restart_random_sequence(self):
        eng = make_engine(seed=5, photons_per_second_base=50.0)
        eng.spawn_photons(0.2)
        first = [p.y for p in eng.photons]

        eng.reset()
        eng.spawn_photons(0.2)
        second = [p.y for p in eng.photons]

        assert first != second

class TestSnapshot:
    def test_snapshot_type(self, engine):
        assert isinstance(engine.get_snapshot(), EngineSnapshot)

    def test_snapshot_values_for_emitting_case(self):
        eng = make_engine(metal_name="Cesium", wavelength=450e-9)
        snap = eng.get_snapshot()
        energy = photon_energy_ev(450e-9)

        assert snap.photon_energy_ev == pytest.approx(energy)
        assert snap.max_kinetic_energy_ev == pytest.approx(energy - CESIUM_WORK_FUNCTION)
        assert snap.stopping_potential == pytest.approx(energy - CESIUM_WORK_FUNCTION)
        assert snap.threshold_frequency == pytest.approx(CESIUM_WORK_FUNCTION / PLANCK_CONST_EV)
        assert snap.can_emit is True
        assert snap.emitted_count == 0
        assert snap.collected_count == 0
        assert snap.returned_count == 0
        assert snap.photocurrent == 0.0
        assert snap.photons == []
        assert snap.electrons == []

    def test_snapshot_values_for_non_emitting_case(self):
        eng = make_engine(metal_name="Platinum", wavelength=450e-9)
        snap = eng.get_snapshot()
        assert snap.can_emit is False
        assert snap.max_kinetic_energy_ev == 0.0
        assert snap.stopping_potential == 0.0

    def test_threshold_wavelength_and_frequency_are_consistent(self, engine):
        snap = engine.get_snapshot()
        assert snap.threshold_wavelength == pytest.approx(SPEED_OF_LIGHT / snap.threshold_frequency, rel=1e-6)

    @pytest.mark.parametrize("wavelength, expected", [(500e-9, True), (570e-9, True), (600e-9, False), (700e-9, False)])
    def test_can_emit_depends_on_wavelength(self, wavelength, expected):
        eng = make_engine(metal_name="Cesium", wavelength=wavelength)
        assert eng.get_snapshot().can_emit is expected

    def test_snapshot_contains_photon_and_electron_tuples(self, engine):
        engine.photons.append(Photon(x=0.01, y=0.02, wavelength=450e-9, velocity_x=-0.1, velocity_y=0.0))
        electron = Electron(x=0.03, y=0.01, velocity_x=0.0, velocity_y=0.0, kinetic_energy=0.5)
        engine.electrons.append(electron)

        snap = engine.get_snapshot()

        assert snap.photons == [(0.01, 0.02, 450e-9, True)]
        assert snap.electrons == [(0.03, 0.01, 0.5, True)]

    def test_snapshot_is_independent_of_engine_lists(self, engine):
        engine.photons.append(Photon(x=0.01, y=0.02, wavelength=450e-9, velocity_x=-0.1, velocity_y=0.0))
        snap = engine.get_snapshot()
        snap.photons.clear()
        assert len(engine.photons) == 1

    def test_snapshot_reflects_counters(self, engine):
        engine.emitted_count = 4
        engine.collected_count = 3
        engine.returned_count = 1
        engine.photocurrent = 2.5e-13
        snap = engine.get_snapshot()
        assert (snap.emitted_count, snap.collected_count, snap.returned_count) == (4, 3, 1)
        assert snap.photocurrent == 2.5e-13