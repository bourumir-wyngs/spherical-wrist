"""Inspect the eight IK branches for each target in a parallel batch."""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
from scipy.spatial.transform import RigidTransform

from spherical_wrist import IKResult, KinematicsWithShape, Robot

from _common import create_rx160_robot, staubli_rx160, translation


def solve_chunks(
    solver: Robot | KinematicsWithShape,
    targets: np.ndarray,
    count: int,
    chunk_size: int,
) -> list[list[IKResult]]:
    """Repeat a few targets to demonstrate large batches with bounded memory."""
    samples: list[list[IKResult]] = []
    elapsed = 0.0
    for start in range(0, count, chunk_size):
        indices = np.arange(start, min(start + chunk_size, count)) % len(targets)
        poses = RigidTransform.from_matrix(targets[indices])
        began = perf_counter()
        results = solver.ik_multiple(poses)
        elapsed += perf_counter() - began

        # Every pose keeps its input index, and every branch keeps its slot.
        # Keep only the first occurrence of each target for display below.
        samples.extend(results[: len(targets) - len(samples)])
    print(f"{type(solver).__name__} solved {count:,} poses in {elapsed:.3f} s")
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--chunk-size", type=int, default=2_000)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")

    shaped = create_rx160_robot(first_collision_only=True)
    robot = Robot(
        staubli_rx160(),
        degrees=True,
        constraints=shaped.constraints,
        base=translation(0.4, 0.7, 0.0),
        tool=translation(0.0, 0.0, 0.5),
    )
    # J5 at zero gives a wrist singularity. The last target is outside reach.
    targets = np.stack(
        [
            robot.forward((10, 20, -70, 30, 20, 10)).as_matrix(),
            robot.forward((10, 20, -70, 30, 0, 10)).as_matrix(),
            translation(100, 100, 100).as_matrix(),
        ]
    )
    if args.count < len(targets):
        parser.error(f"--count must be at least {len(targets)} to include every target")

    samples = solve_chunks(robot, targets, args.count, args.chunk_size)
    shaped_samples = solve_chunks(shaped, targets, args.count, args.chunk_size)
    for name, slots, shaped_slots in zip(
        ("regular pose", "wrist singularity", "outside reach"), samples, shaped_samples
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
