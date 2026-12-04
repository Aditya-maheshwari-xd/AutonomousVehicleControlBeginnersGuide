"""
idm_car_following.py

Title: Car Following with the Intelligent Driver Model
Description: Keeps a safe gap behind a braking lead vehicle with IDM, next to a constant target speed that hits it
Author: Aditya Maheshwari
"""

# import path setting
import sys
from pathlib import Path

import matplotlib.pyplot as plt

abs_dir_path = str(Path(__file__).absolute().parent)
relative_path = "/../../../components/"

sys.path.append(abs_dir_path + relative_path + "visualization")
sys.path.append(abs_dir_path + relative_path + "state")
sys.path.append(abs_dir_path + relative_path + "vehicle")
sys.path.append(abs_dir_path + relative_path + "obstacle")
sys.path.append(abs_dir_path + relative_path + "course/cubic_spline_course")
sys.path.append(abs_dir_path + relative_path + "control/pure_pursuit")
sys.path.append(abs_dir_path + relative_path + "control/idm")


# import component modules
from global_xy_visualizer import GlobalXYVisualizer
from min_max import MinMax
from time_parameters import TimeParameters
from vehicle_specification import VehicleSpecification
from state import State
from four_wheels_vehicle import FourWheelsVehicle
from obstacle import Obstacle
from cubic_spline_course import CubicSplineCourse
from pure_pursuit_controller import PurePursuitController
from idm_controller import IdmController


# flag to show plot figure
# when executed as unit test, this flag is set as false
show_plot = True

# IDM parameters
TIME_HEADWAY_S = 1.5
MIN_GAP_M = 2.0

# both vehicles start at the lead vehicle's speed, 20[m] behind it
START_SPEED_MPS = 30 / 3.6
LEAD_START_GAP_M = 20.0
LANE_Y_M = {"IDM": 0.0, "Constant target speed": -6.0}


class BrakingLeadVehicle(Obstacle):
    """
    Lead vehicle that drives at a constant speed, brakes hard and accelerates again
    Obstacle has a constant acceleration, so this class changes it by time.
    """

    # (start time[s], acceleration[m/s2]) of each phase
    ACCEL_PHASES = [(0.0, 0.0), (4.0, -5.0), (5.2, 1.5), (9.2, 0.0)]

    def __init__(self, state, length_m: float, width_m: float) -> None:
        """
        Constructor
        state: Lead vehicle's state object
        length_m: Half of the lead vehicle's longitudinal size[m]
        width_m: Half of the lead vehicle's lateral size[m]
        """

        super().__init__(state, length_m=length_m, width_m=width_m)
        self.elapsed_time_s = 0.0

    def update(self, time_s: float) -> None:
        """
        Function to update lead vehicle's acceleration and state
        time_s: Time interval value[sec]
        """

        for start_time_s, accel_mps2 in self.ACCEL_PHASES:
            if self.elapsed_time_s >= start_time_s: self.accel_mps2 = accel_mps2
        super().update(time_s)
        # round, or adding 0.1 forty times gives 3.9999... and a phase starts one step late
        self.elapsed_time_s = round(self.elapsed_time_s + time_s, 6)


class GapRecorder:
    """
    Records the gap and both speeds of one lane over time, and shows the gap on the plot
    """

    def __init__(self, label: str, vehicle, lead_vehicle) -> None:
        """
        Constructor
        label: Name of the lane's speed control
        vehicle: Following vehicle object
        lead_vehicle: Lead vehicle object driving ahead on the same straight lane
        """

        self.label = label
        self.vehicle = vehicle
        self.lead_vehicle = lead_vehicle

        self.time_s = [0.0]
        self.gap_m = [self._gap_m()]
        self.speed_mps = [vehicle.state.get_speed_mps()]
        self.lead_speed_mps = [lead_vehicle.state.get_speed_mps()]
        self.accel_mps2 = []

    def _gap_m(self) -> float:
        """
        Private function to calculate the gap[m] from the vehicle's front edge to the lead vehicle's rear
        Negative after a collision. The lanes are straight along the x axis.
        """

        return self.lead_vehicle.state.get_x_m() - self.lead_vehicle.length_m - \
            (self.vehicle.state.get_x_m() + self.vehicle.spec.f_edge_m)

    def update(self, time_s: float) -> None:
        """
        Function to record the data after the vehicles moved
        time_s: Time interval value[sec]
        """

        self.time_s.append(self.time_s[-1] + time_s)
        self.gap_m.append(self._gap_m())
        self.speed_mps.append(self.vehicle.state.get_speed_mps())
        self.lead_speed_mps.append(self.lead_vehicle.state.get_speed_mps())
        self.accel_mps2.append((self.speed_mps[-1] - self.speed_mps[-2]) / time_s)

    def draw(self, axes, elems) -> None:
        """
        Function to show the lane's name and the current gap under the vehicle
        axes: Axes object of figure
        elems: List of plot objects
        """

        text = axes.text(self.vehicle.state.get_x_m() + self.vehicle.spec.f_edge_m,
                         self.vehicle.state.get_y_m() - 2.5,
                         f"{self.label}: gap {self.gap_m[-1]:.1f} m", fontsize=11, ha='right')
        elems.append(text)


def plot_gap_and_speed(recorders: list[GapRecorder]):
    """
    Function to plot the gap and the speeds of each lane against time in a new figure
    recorders: GapRecorder object of each lane
    Return the figure
    """

    figure, (gap_axes, speed_axes) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for recorder, color in zip(recorders, ['g', 'r']):
        gap_axes.plot(recorder.time_s, recorder.gap_m, color=color, label=recorder.label)
        speed_axes.plot(recorder.time_s, recorder.speed_mps, color=color, label=recorder.label)
    speed_axes.plot(recorders[0].time_s, recorders[0].lead_speed_mps, color='k', ls='--', label="Lead vehicle")
    gap_axes.axhline(MIN_GAP_M, color='gray', ls=':', label="Minimum gap $s_0$")
    gap_axes.axhline(0.0, color='k', lw=0.8)
    gap_axes.set_ylabel("Gap[m]")
    gap_axes.legend()
    gap_axes.grid(True)
    speed_axes.set_xlabel("Time[s]")
    speed_axes.set_ylabel("Speed[m/s]")
    speed_axes.legend()
    speed_axes.grid(True)
    figure.tight_layout()
    return figure


def main():
    """
    Main process function

    Returns the GapRecorder of the IDM lane and of the constant target speed lane,
    so that a test can check the gap
    """

    # set simulation parameters
    x_lim, y_lim = MinMax(-5, 155), MinMax(-15, 10)
    gif_path = str(Path(__file__).absolute().parent / "idm_car_following.gif")
    vis = GlobalXYVisualizer(x_lim, y_lim, TimeParameters(span_sec=12), gif_name=gif_path)

    recorders = []
    for label, lane_y_m in LANE_Y_M.items():
        # create a straight course for each lane
        course = CubicSplineCourse([0, 50, 100, 150], [lane_y_m] * 4, 40)
        vis.add_object(course)

        # the vehicle is zoomed in around the IDM lane, which is added first and drawn last
        spec = VehicleSpecification(area_size_m=20.0, x_lim=x_lim, y_lim=y_lim,
                                    color='g' if label == "IDM" else 'r')

        # lead vehicle of the same size as the following vehicle
        half_length_m = (spec.f_edge_m + spec.r_edge_m) / 2
        lead_state = State(x_m=spec.f_edge_m + LEAD_START_GAP_M + half_length_m, y_m=lane_y_m,
                           speed_mps=START_SPEED_MPS)
        lead_vehicle = BrakingLeadVehicle(lead_state, length_m=half_length_m, width_m=spec.width_m)
        vis.add_object(lead_vehicle)

        # create controller instance: IDM, or Pure Pursuit alone with its constant target speed
        if label == "IDM":
            controller = IdmController(spec, course, lead_vehicle,
                                       time_headway_s=TIME_HEADWAY_S, min_gap_m=MIN_GAP_M)
        else:
            controller = PurePursuitController(spec, course, color='r')

        state = State(y_m=lane_y_m, speed_mps=START_SPEED_MPS, color=spec.color)
        vehicle = FourWheelsVehicle(state, spec, controller=controller, show_zoom=(label == "IDM"))
        recorder = GapRecorder(label, vehicle, lead_vehicle)
        recorders.append((vehicle, recorder))

    # the zoomed vehicle is drawn last, so that it decides the shown area
    for vehicle, recorder in reversed(recorders):
        vis.add_object(vehicle)
    for vehicle, recorder in recorders:
        vis.add_object(recorder)

    # plot figure is not shown when executed as unit test
    if not show_plot: vis.not_show_plot()

    # show plot figure
    vis.draw()

    recorders = [recorder for _, recorder in recorders]
    if show_plot:
        plot_gap_and_speed(recorders)
        plt.show()

    return recorders


# execute main process
if __name__ == "__main__":
    main()
