"""Import a FANUC M-6iB Xacro model and compute its home tool position."""

from pathlib import Path

from spherical_wrist import import_xacro


def main() -> None:
    assets = Path(__file__).resolve().parent / "assets" / "fanuc"

    # The entry file instantiates the arm with prefix="arm_". Its macro uses
    # $(find fanuc_resources) to include the robot's material definitions.
    chain = import_xacro(
        assets / "m6ib.xacro",
        base_link="arm_base_link",
        tip_link="arm_tool0",
        packages={"fanuc_resources": assets / "fanuc_resources"},
        degrees=True,
    )
    for joint, limit in enumerate(chain.limits, start=1):
        if limit.kind == "bounded":
            print(f"J{joint} limits (deg): {limit.lower:.1f} to {limit.upper:.1f}")

    robot = chain.to_robot()
    home = robot.forward((0, 0, 0, 0, 0, 0))
    print("Home tool0 position in arm_base_link (m):", home.translation.round(3))


if __name__ == "__main__":
    main()
