"""
idm_controller.py

Author: Aditya Maheshwari
"""

import sys
from pathlib import Path
from math import cos, sin, sqrt

sys.path.append(str(Path(__file__).absolute().parent) + "/../pure_pursuit")
from pure_pursuit_controller import PurePursuitController


def calculate_desired_gap_m(speed_mps: float, speed_diff_mps: float,
                            time_headway_s: float, min_gap_m: float,
                            max_accel_mps2: float, comfort_decel_mps2: float) -> float:
    """
    Function to calculate the gap[m] the vehicle wants to keep to the lead vehicle
    s* = s_0 + v * T + v * dv / (2 * sqrt(a * b))
    The first two terms are a standstill gap plus a time headway.
    The last term grows when the vehicle closes in on the lead vehicle (dv > 0),
    so that it starts braking early enough to need no more than b.
    speed_mps: Vehicle's speed v[m/s]
    speed_diff_mps: Approaching speed dv = v - v_lead[m/s], positive when closing in
    time_headway_s: Time headway T[s]
    min_gap_m: Minimum gap s_0[m] kept even at standstill
    max_accel_mps2: Maximum acceleration a[m/s2]
    comfort_decel_mps2: Comfortable deceleration b[m/s2], a positive value
    """

    return min_gap_m + speed_mps * time_headway_s + \
        speed_mps * speed_diff_mps / (2 * sqrt(max_accel_mps2 * comfort_decel_mps2))


def calculate_idm_accel_mps2(speed_mps: float, desired_speed_mps: float,
                             gap_m: float | None, speed_diff_mps: float,
                             time_headway_s: float, min_gap_m: float,
                             max_accel_mps2: float, comfort_decel_mps2: float) -> float:
    """
    Function to calculate acceleration[m/s2] by the Intelligent Driver Model
    a_cmd = a * [1 - (v / v_0)^4 - (s* / s)^2]
    (v / v_0)^4 is the free road term: the vehicle speeds up to v_0 and
    no further. (s* / s)^2 is the interaction term: it brakes when the gap s
    is smaller than the desired gap s*.
    This function doesn't depend on steering, so that other planners can use it.
    speed_mps: Vehicle's speed v[m/s]
    desired_speed_mps: Desired speed v_0[m/s] on a free road, must be positive
    gap_m: Gap s[m] from the vehicle's front to the lead vehicle's rear, None without a lead vehicle
    speed_diff_mps: Approaching speed dv = v - v_lead[m/s], positive when closing in
    time_headway_s: Time headway T[s]
    min_gap_m: Minimum gap s_0[m] kept even at standstill
    max_accel_mps2: Maximum acceleration a[m/s2]
    comfort_decel_mps2: Comfortable deceleration b[m/s2], a positive value
    """

    free_road_term = (speed_mps / desired_speed_mps) ** 4

    interaction_term = 0.0
    if gap_m is not None:
        desired_gap_m = calculate_desired_gap_m(speed_mps, speed_diff_mps, time_headway_s,
                                                min_gap_m, max_accel_mps2, comfort_decel_mps2)
        # the gap is 0 or less only after a collision; keep the division finite
        interaction_term = (max(desired_gap_m, 0.0) / max(gap_m, 0.1)) ** 2

    return max_accel_mps2 * (1 - free_road_term - interaction_term)


class IdmController:
    """
    Controller class for car following by the Intelligent Driver Model (IDM)

    The steering comes from a Pure Pursuit controller inside this class.
    Only the acceleration is replaced: IDM decides it from the vehicle's speed,
    the gap to the lead vehicle and the speed difference to it.
    The desired speed v_0 is the course's target speed.

    Limits
        The gap and the lead vehicle's speed come from the lead obstacle's
        true state. Perceiving it with a LiDAR and tracking it is left for later.
        The gap is measured along the vehicle's heading, so this works on a
        straight course or a gentle curve, not when the lead vehicle is
        around a sharp corner.

    Reference
        M. Treiber, A. Hennecke, D. Helbing, "Congested traffic states in
        empirical observations and microscopic simulations",
        Physical Review E, 62(2), pp. 1805-1824, 2000.
    """

    def __init__(self, spec, course=None, lead_obstacle=None,
                 time_headway_s: float = 1.5, min_gap_m: float = 2.0,
                 max_accel_mps2: float = 1.0, comfort_decel_mps2: float = 2.0,
                 color: str = 'g') -> None:
        """
        Constructor
        spec: Vehicle specification object
        course: Course data and logic object
        lead_obstacle: Obstacle object driving ahead on the course, None for a free road
        time_headway_s: Time headway T[s], how many seconds behind the lead vehicle to drive
        min_gap_m: Minimum gap s_0[m] kept even at standstill
        max_accel_mps2: Maximum acceleration a[m/s2]
        comfort_decel_mps2: Comfortable deceleration b[m/s2], a positive value
        color: Color of drawing target point and gap line
        """

        self.TIME_HEADWAY_S = time_headway_s
        self.MIN_GAP_M = min_gap_m
        self.MAX_ACCEL_MPS2 = max_accel_mps2
        self.COMFORT_DECEL_MPS2 = comfort_decel_mps2
        # length[m] from vehicle's origin to front edge of its body
        self.FRONT_EDGE_M = spec.f_edge_m
        self.DRAW_COLOR = color

        self.pure_pursuit = PurePursuitController(spec, course, color)
        self.lead_obstacle = lead_obstacle

        self.gap_m = None
        self.target_accel_mps2 = 0.0

    def _calculate_gap_m(self, state) -> float | None:
        """
        Private function to calculate gap[m] to the lead vehicle
        The distance between the two origins along the vehicle's heading,
        minus the length from the vehicle's origin to its front edge and
        the lead obstacle's half length. None when there is no lead vehicle ahead.
        state: Vehicle's state object
        """

        if not self.lead_obstacle: return None

        lead_state = self.lead_obstacle.state
        diff_x_m = lead_state.get_x_m() - state.get_x_m()
        diff_y_m = lead_state.get_y_m() - state.get_y_m()
        yaw_rad = state.get_yaw_rad()
        distance_m = cos(yaw_rad) * diff_x_m + sin(yaw_rad) * diff_y_m
        if distance_m <= 0.0: return None  # behind the vehicle

        return distance_m - self.FRONT_EDGE_M - self.lead_obstacle.length_m

    def update(self, state, time_s: float) -> None:
        """
        Function to update data for car following
        state: Vehicle's state object
        time_s: Simulation interval time[sec]
        """

        self.pure_pursuit.update(state, time_s)
        self.gap_m = self._calculate_gap_m(state)

        desired_speed_mps = self.pure_pursuit.target_speed_mps
        if desired_speed_mps <= 0.0:
            # the course's target speed falls to 0 at its end, where IDM's
            # free road term isn't defined: stop with Pure Pursuit's speed control
            self.target_accel_mps2 = self.pure_pursuit.get_target_accel_mps2()
            return

        speed_mps = state.get_speed_mps()
        lead_speed_mps = self.lead_obstacle.state.get_speed_mps() if self.lead_obstacle else speed_mps
        accel_mps2 = calculate_idm_accel_mps2(speed_mps, desired_speed_mps,
                                              self.gap_m, speed_mps - lead_speed_mps,
                                              self.TIME_HEADWAY_S, self.MIN_GAP_M,
                                              self.MAX_ACCEL_MPS2, self.COMFORT_DECEL_MPS2)
        # IDM drives forward only: don't brake below zero speed in this step
        self.target_accel_mps2 = max(accel_mps2, -speed_mps / time_s)

    def get_target_accel_mps2(self) -> float:
        """
        Function to get acceleration input[m/s2]
        """

        return self.target_accel_mps2

    def get_target_steer_rad(self) -> float:
        """
        Function to get steering angle input[rad]
        """

        return self.pure_pursuit.get_target_steer_rad()

    def get_target_yaw_rate_rps(self) -> float:
        """
        Function to get yaw rate input[rad/s]
        """

        return self.pure_pursuit.get_target_yaw_rate_rps()

    def get_gap_m(self) -> float | None:
        """
        Function to get gap[m] to the lead vehicle, None when there is no lead vehicle ahead
        """

        return self.gap_m

    def draw(self, axes, elems) -> None:
        """
        Function to draw target point on course
        axes: Axes object of figure
        elems: plot object's list
        """

        self.pure_pursuit.draw(axes, elems)
