"""Crazyflie 2, a drone with four rotors that weighs 27 grams and is 14 cm wide."""

from pathlib import Path

from hrisim.robot.description import Driving, Link, Robot, Rotors

ARM = 0.0325  # meters from the middle to each rotor, along x and along y

CRAZYFLIE = Robot(
    name="crazyflie_2",
    file=lambda: Path(__file__).with_name("crazyflie_2.xml"),
    fixed_base=False,
    start_height=1.0,
    driving=Driving(
        top_speed=(2.0, 2.0, 1.0, 2.0),
        acceleration=(4.0, 4.0, 3.0, 6.0),
        braking=(4.0, 4.0, 3.0, 6.0),
    ),
    rotors=Rotors(
        places=((ARM, ARM), (-ARM, ARM), (-ARM, -ARM), (ARM, -ARM)),
        twists=(0.006, -0.006, 0.006, -0.006),
        max_thrust=0.15,
        lag=0.02,
    ),
    # One ball, because it looks the same from every side: leaning does not bring it closer to a zone.
    links=(Link("body", "body", (((0, 0, 0), (0, 0, 0), 0.07),)),),
)
