"""Unitree Go2, a robot dog with twelve motors, 15 kg heavy. It walks with the policy that comes with Newton's model of it."""

from hrisim.robot.description import Driving, Link, Robot, Walking


def _asset(path):
    def file():
        import newton

        return newton.utils.download_asset("unitree_go2") / path

    return file


LEGS = {"FL": "front_left", "FR": "front_right", "RL": "rear_left", "RR": "rear_right"}
# Fitted to the visible shapes and to the collision shapes of all four legs. The comments say how far they stick out at most.
TRUNK = (((-0.1, 0, 0), (0.267, 0, 0), 0.116),)  # 80 mm, above and below. The head belongs to it
HIP = (((-0.013, 0, 0), (0, 0.058, 0), 0.064),)  # 42 mm
THIGH = (((0, -0.02, 0), (0, -0.01, 0), 0.062), ((0, 0, -0.05), (0, 0, -0.19), 0.042))  # 44 mm
SHIN = (((0, 0, 0.01), (0.016, 0, -0.175), 0.024), ((0.011, 0, -0.185), (-0.005, 0, -0.218), 0.024))  # 22 mm, with the foot


def _leg(leg):
    """The links of one leg. All legs are the same part, mirrored."""
    x, y = -1 if leg[0] == "R" else 1, -1 if leg[1] == "R" else 1
    mirrored = lambda capsules: tuple(((a[0] * x, a[1] * y, a[2]), (b[0] * x, b[1] * y, b[2]), r) for a, b, r in capsules)
    return (
        Link(f"{LEGS[leg]}_hip", f"{leg}_hip", mirrored(HIP)),
        Link(f"{LEGS[leg]}_thigh", f"{leg}_thigh", mirrored(THIGH)),
        Link(f"{LEGS[leg]}_shin", f"{leg}_calf", SHIN),
    )


GO2 = Robot(
    name="unitree_go2",
    file=_asset("usd/go2.usda"),
    fixed_base=False,
    start_height=0.36,
    joints=tuple(f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf")),
    lower=(-1.05, -1.57, -2.72) * 2 + (-1.05, -0.52, -2.72) * 2,
    upper=(1.05, 3.49, -0.84) * 2 + (1.05, 4.54, -0.84) * 2,
    max_velocity=(30.1, 30.1, 15.7) * 4,
    max_torque=(23.7, 23.7, 45.43) * 4,
    deceleration=100.0,
    motor_inertia=(0.1,) * 12,  # more than the real motors have, but the policy was trained with it
    velocity_gain=(1.0,) * 12,
    home=(0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5),
    driving=Driving(
        top_speed=(0.8, 0.4, 0.0, 1.0),
        acceleration=(3.0, 3.0, 0.0, 3.0),
        braking=(3.0, 3.0, 0.0, 3.0),
    ),
    walking=Walking(policy=_asset("rl_policies/mjw_go2.pt"), rate_hz=50, action_scale=0.25, stiffness=(50.0,) * 12),
    links=(Link("trunk", "base", TRUNK), *(link for leg in LEGS for link in _leg(leg))),
)
