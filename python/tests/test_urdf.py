"""URDF imports checked against direct physical-joint transforms."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import RigidTransform, Rotation

from spherical_wrist import BY_CONSTRAINTS, Robot, UrdfChain, from_urdf_chain, import_xacro


# Synthetic geometry, with a flipped elbow frame and a fixed adapter that
# restores the downstream frame. Joint names deliberately carry no indices.
URDF = f"""<robot name="test_arm" version="1.0">
  <link name="cell"/>
  <link name="base"/>
  <link name="waist_link"/>
  <link name="upper_arm"/>
  <link name="forearm"/>
  <link name="adapter_link"/>
  <link name="wrist_roll"/>
  <link name="wrist_pitch"/>
  <link name="flange"/>
  <link name="tip"/>
  <link name="finger"/>
  <joint name="mount" type="fixed">
    <parent link="cell"/><child link="base"/>
    <origin xyz="0.3 -0.2 1.1" rpy="0.7 -0.4 0.2"/>
  </joint>
  <joint name="waist" type="continuous">
    <parent link="base"/><child link="waist_link"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="shoulder" type="revolute">
    <parent link="waist_link"/><child link="upper_arm"/>
    <origin xyz="0.1 0 0.4"/><axis xyz="0 1 0"/>
    <limit lower="-0.8" upper="1.2"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper_arm"/><child link="forearm"/>
    <origin xyz="0 0 0.5" rpy="0 0 {np.pi}"/><axis xyz="0 1 0"/>
    <limit effort="20" velocity="3"/>
  </joint>
  <joint name="adapter" type="fixed">
    <parent link="forearm"/><child link="adapter_link"/>
    <origin rpy="0 0 {-np.pi}"/>
  </joint>
  <joint name="roll" type="revolute">
    <parent link="adapter_link"/><child link="wrist_roll"/>
    <origin xyz="0 0 0.08"/><axis xyz="1 0 0"/>
    <limit lower="{-np.pi}" upper="{np.pi}"/>
  </joint>
  <joint name="pitch" type="revolute">
    <parent link="wrist_roll"/><child link="wrist_pitch"/>
    <origin xyz="0.45 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-1.4" upper="1.5"/>
  </joint>
  <joint name="flange_roll" type="revolute">
    <parent link="wrist_pitch"/><child link="flange"/>
    <origin xyz="0.09 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-9" upper="8"/>
  </joint>
  <joint name="probe" type="fixed">
    <parent link="flange"/><child link="tip"/>
    <origin xyz="0.02 -0.03 0.07" rpy="0.2 0.1 -0.3"/>
  </joint>
  <joint name="gripper" type="prismatic">
    <parent link="tip"/><child link="finger"/><origin xyz="unused"/>
  </joint>
  <transmission name="drive"><joint name="shoulder"/></transmission>
</robot>"""


def _transform(xyz=(0, 0, 0), rpy=(0, 0, 0)) -> np.ndarray:
    return RigidTransform.from_components(
        translation=xyz, rotation=Rotation.from_euler("xyz", rpy)
    ).as_matrix()


def _physical_forward(joints, *, mounted=True, tool=True) -> np.ndarray:
    """Compose URDF origins and local-axis rotations, without OPW parameters."""
    result = _transform((0.3, -0.2, 1.1), (0.7, -0.4, 0.2)) if mounted else np.eye(4)
    for index, (xyz, rpy, axis) in enumerate(
        [
            ((0, 0, 0), (0, 0, 0), (0, 0, 1)),
            ((0.1, 0, 0.4), (0, 0, 0), (0, 1, 0)),
            ((0, 0, 0.5), (0, 0, np.pi), (0, 1, 0)),
            ((0, 0, 0.08), (0, 0, 0), (1, 0, 0)),
            ((0.45, 0, 0), (0, 0, 0), (0, 1, 0)),
            ((0.09, 0, 0), (0, 0, 0), (1, 0, 0)),
        ]
    ):
        if index == 3:
            result = result @ _transform(rpy=(0, 0, -np.pi))
        rotation = np.eye(4)
        rotation[:3, :3] = Rotation.from_rotvec(np.asarray(axis) * joints[index]).as_matrix()
        result = result @ _transform(xyz, rpy) @ rotation
    if tool:
        result = result @ _transform((0.02, -0.03, 0.07), (0.2, 0.1, -0.3))
    return result


def _shoulder_limit(kind: str, bounds: tuple[float, float] | None) -> str:
    document = ET.fromstring(URDF)
    joint = document.find("joint[@name='shoulder']")
    assert joint is not None
    joint.set("type", kind)
    limit = joint.find("limit")
    assert limit is not None
    joint.remove(limit)
    if bounds is not None:
        ET.SubElement(joint, "limit", lower=str(bounds[0]), upper=str(bounds[1]))
    return ET.tostring(document, encoding="unicode")


@pytest.mark.parametrize("degrees", [True, False], ids=["degrees", "radians"])
def test_chain_metadata_and_forward_inverse(degrees: bool) -> None:
    chain = from_urdf_chain(URDF, "cell", "tip", degrees=degrees)
    assert isinstance(chain, UrdfChain)
    assert chain.degrees is degrees
    assert isinstance(chain.base, RigidTransform)
    assert isinstance(chain.tool, RigidTransform)
    assert chain.kinematic_model.flip_axes[2]
    assert chain.kinematic_model.c2 == pytest.approx(0.5)
    assert chain.kinematic_model.c3 == pytest.approx(0.45)
    assert chain.kinematic_model.offsets[2] == pytest.approx(-90 if degrees else -np.pi / 2)
    assert [limit.kind for limit in chain.limits] == [
        "continuous",
        "bounded",
        "unspecified",
        "bounded",
        "bounded",
        "bounded",
    ]
    assert chain.limits[0].lower is None and chain.limits[0].upper is None
    assert chain.limits[2].lower is None and chain.limits[2].upper is None
    scale = 180 / np.pi if degrees else 1
    assert chain.limits[1].lower == pytest.approx(-0.8 * scale)
    assert chain.limits[1].upper == pytest.approx(1.2 * scale)

    robot = chain.to_robot(sorting_weight=BY_CONSTRAINTS)
    assert robot.degrees is degrees
    assert robot.constraints.sorting_weight == BY_CONSTRAINTS
    assert np.allclose(
        robot.forward((0,) * 6).as_matrix(), _physical_forward((0,) * 6), atol=1e-10
    )
    for radians in [(0.2, 0.3, -0.4, 0.5, -0.6, 0.7), (-0.5, 0.6, 0.2, -0.4, 0.3, -0.8)]:
        joints = tuple(np.asarray(radians) * scale)
        pose = robot.forward(joints)
        assert np.allclose(pose.as_matrix(), _physical_forward(radians), atol=1e-10)
        solutions = robot.inverse(pose, current_joints=joints)
        assert any(np.allclose(solution, joints, atol=1e-7) for solution in solutions)
        assert all(
            robot.constraints.compliant(solution, radians=not degrees)
            for solution in solutions
        )

    raw = Robot(chain.kinematic_model, degrees=degrees)
    expected = (
        chain.base.as_matrix()
        @ raw.forward((0,) * 6).as_matrix()
        @ chain.tool.as_matrix()
    )
    assert np.allclose(expected, _physical_forward((0,) * 6), atol=1e-10)


@pytest.mark.parametrize("base,tip", [("cell", "tip"), ("base", "tip"), ("base", "flange")])
def test_robot_convenience_import_selects_base_and_tip(base: str, tip: str) -> None:
    robot = Robot.from_urdf(URDF, base, tip, degrees=False)
    joints = (0.2, 0.3, -0.4, 0.5, -0.6, 0.7)
    assert np.allclose(
        robot.forward(joints).as_matrix(),
        _physical_forward(joints, mounted=base == "cell", tool=tip == "tip"),
        atol=1e-10,
    )


def test_robot_file_import_accepts_path_and_reports_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "robot.urdf"
    path.write_text(URDF, encoding="utf-8")
    robot = Robot.from_urdf_file(path, "cell", "tip")
    assert robot.degrees is True
    assert np.allclose(
        robot.forward((0,) * 6).as_matrix(), _physical_forward((0,) * 6), atol=1e-10
    )
    with pytest.raises(FileNotFoundError):
        Robot.from_urdf_file(tmp_path / "missing.urdf", "cell", "tip")


def test_xacro_expands_package_include_and_macro(tmp_path: Path) -> None:
    macro = tmp_path / "arm.xacro"
    arm = URDF.split(">", 1)[1].rsplit("</robot>", 1)[0]
    arm = arm.replace('"cell"', '"${prefix}cell"').replace("0.45 0 0", "${length} 0 0")
    macro.write_text(
        '<robot xmlns:xacro="http://wiki.ros.org/xacro">'
        f'<xacro:macro name="arm" params="prefix length">{arm}</xacro:macro></robot>',
        encoding="utf-8",
    )
    main = tmp_path / "robot.xacro"
    main.write_text(
        '<robot name="test" xmlns:xacro="http://wiki.ros.org/xacro">'
        '<xacro:include filename="$(find support)/arm.xacro"/>'
        '<xacro:arm prefix="test_" length="${0.15 * 3}"/></robot>',
        encoding="utf-8",
    )
    packages = {"support": tmp_path}
    chain = import_xacro(main, "test_cell", "tip", packages=packages, degrees=False)
    assert isinstance(chain, UrdfChain)
    assert chain.kinematic_model.c3 == pytest.approx(0.45)
    assert chain.limits[1].upper == pytest.approx(1.2)
    robot = Robot.from_xacro(
        str(main), "test_cell", "tip", packages=packages, sorting_weight=BY_CONSTRAINTS
    )
    assert robot.constraints.sorting_weight == BY_CONSTRAINTS
    joints = (0.2, 0.3, -0.4, 0.5, -0.6, 0.7)
    assert np.allclose(robot.forward(np.rad2deg(joints)).as_matrix(), _physical_forward(joints))
    assert np.allclose(chain.to_robot().forward(joints).as_matrix(), _physical_forward(joints))

    with pytest.raises(ValueError, match="support"):
        import_xacro(main, "test_cell", "tip")
    with pytest.raises(ValueError, match="base_missing"):
        import_xacro(main, "base_missing", "tip", packages=packages)


def test_xacro_rejects_partial_position_limits(tmp_path: Path) -> None:
    path = tmp_path / "partial.xacro"
    path.write_text(URDF.replace('lower="-0.8" ', ""), encoding="utf-8")
    with pytest.raises(ValueError, match="both position limits"):
        import_xacro(path, "cell", "tip")


@pytest.mark.parametrize(
    "kind,bounds,expected_kind,accepted,rejected",
    [
        ("revolute", None, "unspecified", [0, 20], []),
        ("continuous", None, "continuous", [0, 20], []),
        ("continuous", (0, 2 * np.pi), "continuous", [-20, 20], []),
        ("revolute", (-np.pi, np.pi), "bounded", [-np.pi, np.pi], [-3 * np.pi, 3 * np.pi]),
        ("revolute", (-9, 8), "bounded", [-9, 8], [-9.1, 8.1]),
        ("revolute", (0, 0.5), "bounded", [0.2, 2 * np.pi + 0.2], [0.6]),
    ],
)
def test_imported_limits_preserve_solver_semantics(
    kind, bounds, expected_kind, accepted, rejected
) -> None:
    chain = from_urdf_chain(_shoulder_limit(kind, bounds), "base", "flange", degrees=False)
    assert chain.limits[1].kind == expected_kind
    if expected_kind == "bounded":
        assert (chain.limits[1].lower, chain.limits[1].upper) == bounds
    for constraints in [chain.constraints(), chain.to_robot().constraints]:
        for angle in accepted:
            assert constraints.compliant((0, angle, 0, 0, 0, 0), radians=True)
        for angle in rejected:
            assert not constraints.compliant((0, angle, 0, 0, 0, 0), radians=True)


def test_zero_width_revolute_limit_is_inspectable_but_not_solvable() -> None:
    xml = _shoulder_limit("revolute", (0.2, 0.2))
    chain = from_urdf_chain(xml, "base", "flange", degrees=False)
    assert chain.limits[1].lower == chain.limits[1].upper == 0.2
    for convert in [chain.constraints, chain.to_robot]:
        with pytest.raises(ValueError, match="J2"):
            convert()
    with pytest.raises(ValueError, match="J2"):
        Robot.from_urdf(xml, "base", "flange")


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_sorting_weight_is_rejected(weight: float) -> None:
    chain = from_urdf_chain(URDF, "cell", "tip")
    for convert in [chain.constraints, chain.to_robot]:
        with pytest.raises(ValueError, match="sorting_weight"):
            convert(sorting_weight=weight)
    with pytest.raises(ValueError, match="sorting_weight"):
        Robot.from_urdf(URDF, "cell", "tip", sorting_weight=weight)


@pytest.mark.parametrize(
    "base,tip",
    [
        ("missing", "tip"),
        ("cell", "missing"),
        ("tip", "cell"),
        ("base", "wrist_pitch"),
        ("cell", "finger"),
    ],
)
def test_bad_chain_selection_raises_value_error(base: str, tip: str) -> None:
    with pytest.raises(ValueError):
        from_urdf_chain(URDF, base, tip)


@pytest.mark.parametrize(
    "xml",
    [
        "<broken>",
        URDF.replace('xyz="0.09 0 0"', 'xyz="0.09 0.01 0"'),
        URDF.replace(
            '<joint name="shoulder" type="revolute">',
            '<joint name="shoulder" type="revolute"><mimic joint="waist"/>',
        ),
    ],
    ids=["xml", "offset-wrist", "mimic"],
)
def test_invalid_or_unsupported_urdf_raises_value_error(xml: str) -> None:
    with pytest.raises(ValueError):
        Robot.from_urdf(xml, "cell", "tip")
