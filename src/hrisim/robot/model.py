"""Reads a robot's model file into Newton, and adds what its description says beyond the file."""

from pathlib import Path

import newton


def add_file(builder, robot):
    """Add the bodies of a robot's model file. Returns their names, the first one being the base."""
    path = Path(robot.file())
    if path.suffix == ".urdf":
        builder.add_urdf(path, floating=not robot.fixed_base, enable_self_collisions=False)
    elif path.suffix == ".xml":
        builder.add_mjcf(str(path), floating=not robot.fixed_base, enable_self_collisions=False)
    else:
        from pxr import UsdUtils

        quiet = UsdUtils.CoalescingDiagnosticDelegate()  # it swallows some hundred warnings about materials
        builder.add_usd(str(path), enable_self_collisions=False)
        del quiet
    return [label.split("/")[-1] for label in builder.body_label]


def add_robot(builder, robot, torque=False):
    """Add one robot to a Newton model builder, with the parts that its file leaves out.

    With `torque`, the commanded joints get no drive: the controller's torques move them.
    """
    bodies, names = add_file(builder, robot), [label.split("/")[-1] for label in builder.joint_label]
    for i, joint in enumerate(robot.joints + robot.finger_joints):
        dof, commanded = builder.joint_qd_start[names.index(joint)], i < len(robot.joints)
        mode = (newton.JointTargetMode.NONE if torque else newton.JointTargetMode.VELOCITY) if commanded else newton.JointTargetMode.POSITION
        builder.joint_target_mode[dof] = int(mode)
        builder.joint_target_ke[dof] = 0.0 if commanded else robot.finger_gains[0]
        builder.joint_target_kd[dof] = (0.0 if torque else robot.velocity_gain[i]) if commanded else robot.finger_gains[1]
        builder.joint_armature[dof] = robot.motor_inertia[i] if commanded else robot.finger_inertia
        if commanded:
            builder.joint_effort_limit[dof] = robot.max_torque[i]
    return bodies


def joint_columns(builder):
    """The name of the joint behind each speed in the file. A free base has six of them, a fixed joint none."""
    names, starts = [label.split("/")[-1] for label in builder.joint_label], [int(i) for i in builder.joint_qd_start] + [builder.joint_dof_count]
    return tuple(name for name, a, b in zip(names, starts, starts[1:]) for _ in range(b - a))


def places(builder, joints):
    """Where these joints are among the coordinates and among the speeds of one environment, as two slices."""
    if not joints:
        return slice(0, 0), slice(0, 0)
    names = [label.split("/")[-1] for label in builder.joint_label]
    found = []
    for starts in (builder.joint_q_start, builder.joint_qd_start):
        at = [int(starts[names.index(joint)]) for joint in joints]
        if at != list(range(at[0], at[0] + len(at))):
            raise ValueError(f"the joints {', '.join(joints)} do not follow one another in the robot's file")
        found.append(slice(at[0], at[0] + len(at)))
    return found
