"""Inspect the eight IK branches for each target in a parallel batch."""

import numpy as np

from spherical_wrist import Robot

from _common import create_rx160_robot, staubli_rx160, translation


def main() -> None:
    shaped = create_rx160_robot(first_collision_only=True)
    robot = Robot(
        staubli_rx160(),
        degrees=True,
        constraints=shaped.constraints,
        base=translation(0.4, 0.7, 0.0),
        tool=translation(0.0, 0.0, 0.5),
    )
    # J5 at zero gives a wrist singularity. The last target is outside reach.
    poses = [
        robot.forward((10, 20, -70, 30, 20, 10)),
        robot.forward((10, 20, -70, 30, 0, 10)),
        translation(100, 100, 100),
    ]
    results = robot.ik_multiple(poses)
    shaped_results = shaped.ik_multiple(poses)
    for name, slots, shaped_slots in zip(
        ("regular pose", "wrist singularity", "outside reach"), results, shaped_results
    ):
        print(f"\n{name}")
        for slot in slots:
            branch = slot.branch
            label = f"{branch.index}  {branch.shoulder}/{branch.elbow}/{branch.wrist}"
            print(f"  {label:32} {slot.geometry}", end="")
            if slot.geometry == "verified":
                print(f"  joints (deg) {np.round(slot.joints, 2).tolist()}", end="")
                if slot.singularities:
                    print(f"  singularities {slot.singularities}", end="")
            print()

        # Detailed IK preserves every branch. Check candidate geometry and
        # limits before passing its joints to the mesh collision checker.
        collision_free = [
            slot.branch.index
            for slot in shaped_slots
            if slot.geometry == "verified"
            and not slot.violated_joints
            and not shaped.collides(slot.joints)
        ]
        print(f"  Collision-free branches within joint limits {collision_free}")


if __name__ == "__main__":
    main()
