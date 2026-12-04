"""
Unit test of the Intelligent Driver Model and IdmController

Author: Aditya Maheshwari
"""

from math import sqrt
from pathlib import Path
import sys
import pytest

sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/control/idm")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/state")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/vehicle")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/obstacle")
sys.path.append(str(Path(__file__).absolute().parent) + "/../src/components/course/cubic_spline_course")
from idm_controller import IdmController, calculate_desired_gap_m, calculate_idm_accel_mps2
from state import State
from vehicle_specification import VehicleSpecification
from obstacle import Obstacle
from cubic_spline_course import CubicSplineCourse


# T[s], s_0[m], a[m/s2], b[m/s2]
PARAMS = dict(time_headway_s=1.5, min_gap_m=2.0, max_accel_mps2=1.0, comfort_decel_mps2=2.0)
DESIRED_SPEED_MPS = 40 / 3.6


def test_desired_gap():
    # s* = s_0 + v T + v dv / (2 sqrt(a b)) = 2 + 15 + 10 * 2 / (2 sqrt(2))
    assert calculate_desired_gap_m(10.0, 2.0, **PARAMS) == pytest.approx(2.0 + 15.0 + 10.0 / sqrt(2.0))


def test_free_road():
    # without a lead vehicle, a_cmd = a [1 - (v / v_0)^4]
    for speed_mps in [0.0, 5.0, DESIRED_SPEED_MPS, 15.0]:
        expected = 1.0 * (1 - (speed_mps / DESIRED_SPEED_MPS) ** 4)
        assert calculate_idm_accel_mps2(speed_mps, DESIRED_SPEED_MPS, None, 0.0, **PARAMS) == pytest.approx(expected)


def test_lead_vehicle_far_away_is_almost_a_free_road():
    free_road = calculate_idm_accel_mps2(5.0, DESIRED_SPEED_MPS, None, 0.0, **PARAMS)
    far_away = calculate_idm_accel_mps2(5.0, DESIRED_SPEED_MPS, 1000.0, 0.0, **PARAMS)
    assert far_away == pytest.approx(free_road, abs=1e-3)


def test_at_desired_gap_only_free_road_term_is_left():
    # at s = s* with dv = 0, the interaction term is 1, so a_cmd = -a (v / v_0)^4,
    # which is close to zero only when v is well below v_0
    speed_mps = 5.0
    desired_gap_m = calculate_desired_gap_m(speed_mps, 0.0, **PARAMS)
    accel_mps2 = calculate_idm_accel_mps2(speed_mps, DESIRED_SPEED_MPS, desired_gap_m, 0.0, **PARAMS)
    assert accel_mps2 == pytest.approx(-1.0 * (speed_mps / DESIRED_SPEED_MPS) ** 4)
    assert abs(accel_mps2) < 0.05


def test_equilibrium_gap_gives_zero_acceleration():
    # the gap where the vehicle keeps its speed: s_e = s* / sqrt(1 - (v / v_0)^4)
    speed_mps = 8.0
    desired_gap_m = calculate_desired_gap_m(speed_mps, 0.0, **PARAMS)
    equilibrium_gap_m = desired_gap_m / sqrt(1 - (speed_mps / DESIRED_SPEED_MPS) ** 4)
    accel_mps2 = calculate_idm_accel_mps2(speed_mps, DESIRED_SPEED_MPS, equilibrium_gap_m, 0.0, **PARAMS)
    assert accel_mps2 == pytest.approx(0.0, abs=1e-9)


def test_closing_in_brakes_harder():
    same_speed = calculate_idm_accel_mps2(8.0, DESIRED_SPEED_MPS, 15.0, 0.0, **PARAMS)
    closing_in = calculate_idm_accel_mps2(8.0, DESIRED_SPEED_MPS, 15.0, 4.0, **PARAMS)
    assert closing_in < same_speed < 0.0


def make_controller(lead_x_m, lead_speed_mps=0.0):
    spec = VehicleSpecification()
    course = CubicSplineCourse([0, 50, 100, 150], [0, 0, 0, 0], 40)
    lead = Obstacle(State(x_m=lead_x_m, speed_mps=lead_speed_mps), length_m=1.5, width_m=0.75)
    return IdmController(spec, course, lead, **PARAMS), spec


def test_gap_is_from_front_edge_to_lead_rear():
    controller, spec = make_controller(lead_x_m=30.0)
    controller.update(State(speed_mps=5.0), 0.1)
    assert controller.get_gap_m() == pytest.approx(30.0 - spec.f_edge_m - 1.5)


def test_lead_vehicle_behind_is_ignored():
    controller, _ = make_controller(lead_x_m=-30.0)
    state = State(speed_mps=5.0)
    controller.update(state, 0.1)
    assert controller.get_gap_m() is None
    assert controller.get_target_accel_mps2() == pytest.approx(1.0 * (1 - (5.0 / DESIRED_SPEED_MPS) ** 4))


def test_stopped_vehicle_does_not_reverse():
    # stopped 1 m behind a stopped lead vehicle (gap < s_0): IDM wants to brake,
    # but the speed is already 0, so the controller commands no deceleration
    front_edge_m = VehicleSpecification().f_edge_m
    controller, _ = make_controller(lead_x_m=front_edge_m + 1.0 + 1.5)
    controller.update(State(speed_mps=0.0), 0.1)
    assert controller.get_gap_m() == pytest.approx(1.0)
    assert controller.get_target_accel_mps2() == pytest.approx(0.0)
