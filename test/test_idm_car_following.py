"""
Test of car following simulation by the Intelligent Driver Model

Author: Aditya Maheshwari
"""

from pathlib import Path
import sys
import pytest

sys.path.append(str(Path(__file__).absolute().parent) + "/../src/simulations/path_tracking/idm_car_following")
import idm_car_following


def test_simulation():
    idm_car_following.show_plot = False

    idm, constant_speed = idm_car_following.main()

    # IDM keeps more than the minimum gap while the lead vehicle brakes hard
    assert min(idm.gap_m) > idm_car_following.MIN_GAP_M
    # the constant target speed ignores the lead vehicle and drives into it
    assert min(constant_speed.gap_m) < 0.0
