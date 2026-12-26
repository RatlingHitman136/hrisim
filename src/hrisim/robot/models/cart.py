"""A small cart with two driven wheels, 50 cm long and 22 kg heavy. Our own, not a real product."""

import math
from pathlib import Path

from hrisim.robot.description import Driving, Link, Robot

RADIUS, HALF_TRACK = 0.08, 0.2  # of the wheels, and half the distance between them, in meters
WHEEL = (((0, -0.02, 0), (0, 0.02, 0), 0.081),)

CART = Robot(
    name="cart",
    file=lambda: Path(__file__).with_name("cart.xml"),
    fixed_base=False,
    start_height=RADIUS,
    joints=("left", "right"),
    lower=(-math.inf, -math.inf),  # wheels turn as far as they like
    upper=(math.inf, math.inf),
    max_velocity=(20.0, 20.0),
    max_torque=(20.0, 20.0),
    deceleration=40.0,
    motor_inertia=(0.02, 0.02),
    velocity_gain=(10.0, 10.0),
    home=(0.0, 0.0),
    driving=Driving(
        top_speed=(1.0, 0.0, 0.0, 2.0),  # forward and turning. It cannot move sideways
        acceleration=(1.5, 0.0, 0.0, 6.0),
        braking=(3.0, 0.0, 0.0, 8.0),
        wheels=((1 / RADIUS, 0.0, 0.0, -HALF_TRACK / RADIUS), (1 / RADIUS, 0.0, 0.0, HALF_TRACK / RADIUS)),
    ),
    links=(
        Link("box", "box", (((-0.13, 0, 0.05), (0.13, 0, 0.05), 0.23),)),
        Link("left_wheel", "left_wheel", WHEEL),
        Link("right_wheel", "right_wheel", WHEEL),
    ),
)
