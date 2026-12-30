"""Franka FR3 with the Franka hand."""

import math

from hrisim.robot.description import Link, Robot


def _file():
    import newton

    return newton.utils.download_asset("franka_emika_panda") / "urdf/fr3_franka_hand.urdf"


# Fitted with `python -m hrisim.robot.fit`. The comment says how far the capsules stick out of the real link at most.
CAPSULES = {
    "base": (  # 55 mm
        ((0.0064, -0.0237, 0.0649), (-0.0746, -0.0239, 0.0434), 0.095),
        ((0.0081, 0.0222, 0.0625), (-0.0786, 0.0263, 0.0431), 0.094),
    ),
    "link_1": (  # 26 mm
        ((0.0016, -0.0531, 0.0022), (0.0003, -0.0002, -0.1393), 0.078),
    ),
    "link_2": (  # 26 mm
        ((-0.0003, -0.1412, 0.0002), (0.0014, 0.002, 0.0531), 0.078),
    ),
    "link_3": (  # 31 mm
        ((-0.001, 0.0023, -0.083), (0.0806, 0.0493, -0.0056), 0.069),
        ((0.0024, -0.0164, -0.0768), (0.0793, 0.021, -0.0022), 0.066),
    ),
    "link_4": (  # 33 mm
        ((0.0, 0.0015, 0.0413), (-0.0789, 0.0845, 0.001), 0.072),
    ),
    "link_5": (  # 30 mm
        ((0.0007, 0.0637, 0.0029), (-0.001, 0.0277, -0.1656), 0.069),
        ((0.0027, -0.001, -0.2222), (0.0013, 0.0205, -0.1929), 0.07),
    ),
    "link_6": (  # 29 mm
        ((0.0027, 0.0002, 0.0163), (0.0837, 0.0281, 0.0009), 0.061),
        ((0.0864, -0.0262, 0.0024), (0.0024, -0.0211, 0.0057), 0.054),
    ),
    "link_7": (  # 28 mm
        ((-0.0131, -0.0093, 0.0729), (0.0313, 0.0405, 0.079), 0.047),
        ((0.0509, 0.0269, 0.0818), (-0.0017, -0.0331, 0.0762), 0.036),
    ),
    "hand": (  # 21 mm
        ((0.0003, -0.0738, 0.002), (-0.0009, 0.0776, 0.0065), 0.033),
        ((-0.0008, 0.0762, 0.034), (0.0007, -0.0773, 0.0331), 0.04),
    ),
    "left_finger": (  # 16 mm
        ((0.0, 0.0143, 0.0073), (0.0, 0.0087, 0.042), 0.019),
    ),
    "right_finger": (  # 16 mm
        ((0.0, 0.0143, 0.0073), (0.0, 0.0087, 0.042), 0.019),
    ),
}


def _link(name, body):
    return Link(name, body, CAPSULES.get(name, ()))


FR3 = Robot(
    name="franka_fr3",
    file=_file,
    joints=tuple(f"fr3_joint{i}" for i in range(1, 8)),
    lower=(-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159),
    upper=(2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159),
    max_velocity=(2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26),
    max_torque=(87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0),
    deceleration=10.0,  # rad/s², how hard every joint brakes in a protective stop
    # The robot file leaves out the motors. Without their inertia the light wrist joints chatter.
    # Values from Newton's example_robot_panda_hydro.py.
    motor_inertia=(0.3, 0.3, 0.3, 0.3, 0.11, 0.11, 0.11),
    velocity_gain=(100.0, 100.0, 100.0, 100.0, 30.0, 30.0, 30.0),
    # Ten times the damping, as for the Panda in ManiSkill and the FR3 in MuJoCo Menagerie.
    position_gain=(1000.0, 1000.0, 1000.0, 1000.0, 300.0, 300.0, 300.0),
    home=(0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4),
    finger_joints=("fr3_finger_joint1", "fr3_finger_joint2"),
    finger_travel=0.04,
    finger_inertia=0.15,
    finger_gains=(1000.0, 30.0),
    end_effector="fr3_hand_tcp",
    floor=-0.75,  # it stands on a table
    links=(
        Link("base", "fr3_link0", CAPSULES["base"], still=True),
        *(_link(f"link_{i}", f"fr3_link{i}") for i in range(1, 8)),
        _link("hand", "fr3_hand"),
        _link("left_finger", "fr3_leftfinger"),
        _link("right_finger", "fr3_rightfinger"),
        _link("payload", "fr3_hand_tcp"),
    ),
)
