# Importing URDF and Xacro

Load a six-axis OPW arm from an expanded URDF 1.0 document. Choose the base
and tip by their exact link names; the base must be an ancestor of the tip.
The importer follows that path and derives the geometry, axis directions,
joint zero offsets, limits, and base/tool transforms.

```python
from spherical_wrist import Robot

robot = Robot.from_urdf_file(
    "robot.urdf", "base_link", "tool0", degrees=True,
)
pose = robot.forward((0, 0, 0, 0, 0, 0))
solutions = robot.inverse(pose)
```

Use `Robot.from_urdf(xml, base_link, tip_link, *, degrees=True,
sorting_weight=BY_PREV)` when the XML is already a string. Both constructors
use the chain importer introduced in `rs-opw-kinematics` 3.1.0.

## Importing a Xacro File

Pass the main file that instantiates the arm to `Robot.from_xacro`. Use the
link names produced by macro expansion, including any prefix. Map package
names used by `$(find package)` to absolute package directories.

```python
from pathlib import Path
from spherical_wrist import Robot

support = Path("fanuc_resources").resolve()
robot = Robot.from_xacro(
    "m6ib.xacro", "arm_base_link", "arm_tool0",
    packages={"fanuc_resources": support},
)
```

Try the [runnable Python example with the bundled FANUC model](../python/examples/xacro_import.py).

`import_xacro(path, base_link, tip_link, *, packages=None, degrees=True)`
returns an inspectable `UrdfChain`. Both entry points expand macros,
expressions and relative includes in Rust. Relative includes resolve from
their containing file. Package lookup uses only the supplied mapping.
Choose trusted input files because includes and YAML loads can read files
outside the package directories.

The Xacro importer requires both position bounds or neither. Explicit
revolute bounds must be finite and strictly increasing. Invalid package
mappings, file or expansion errors, and invalid chains raise `ValueError`.

## Inspect The Imported Chain

`from_urdf_chain` returns an inspectable `UrdfChain` before creating a robot:

```python
from pathlib import Path
from spherical_wrist import from_urdf_chain

xml = Path("robot.urdf").read_text(encoding="utf-8")
chain = from_urdf_chain(xml, "base_link", "tool0", degrees=True)

print(chain.kinematic_model)
for joint, limit in enumerate(chain.limits, start=1):
    print(joint, limit.kind, limit.lower, limit.upper)

robot = chain.to_robot()
constraints = chain.constraints()
```

The chain has read-only properties `degrees`, `kinematic_model`, `base`,
`tool`, and `limits`. `base` and `tool` are SciPy `RigidTransform` values.
`limits` is a tuple of six `UrdfJointLimit` values in base-to-tip rotary joint
order. Each limit has read-only `kind`, `lower`, and `upper` properties.
`chain.constraints(sorting_weight=BY_PREV)` builds solver constraints;
`chain.to_robot(sorting_weight=BY_PREV)` builds the configured `Robot`.

URDF distances are meters, so imported model dimensions and pose translations
are meters. URDF angles are read as radians. With the default `degrees=True`,
the exposed model offsets, limit endpoints, and robot joint inputs and outputs
are degrees. Use `degrees=False` for radians in those values. The returned
`Constraints` keeps its usual per-method `radians` argument, independent of
the chain's angle setting.

## Base And Tip Frames

Fixed joints can appear before J1, between moving joints, and after J6.
Their translations and rotations are composed into the imported chain,
including mounting transforms, adapters, and the chosen tool tip.

`chain.base` is the OPW base pose in the requested base link, and `chain.tool`
is the requested tip pose in the OPW flange frame. The resulting forward pose
is the requested tip in the requested base:

```text
chain.base * OPW.forward(joints) * chain.tool
```

The same transforms are used for inverse kinematics. `to_robot()` stores the
imported tip as the constructor tool, so the existing restriction against
combining a constructor tool with a per-call `tool` or `ee_transform` applies.
To configure a different tip or world placement, construct a `Robot` from
`chain.kinematic_model`, `chain.constraints()`, and explicitly composed
base/tool transforms; keep `degrees=chain.degrees`.

## Joint Limits

`chain.limits` exposes the imported limit classification before conversion
to the solver's constraint representation:

| `kind` | Meaning | `lower`, `upper` |
| --- | --- | --- |
| `"bounded"` | Explicit position bounds | Floats in the selected angle unit |
| `"continuous"` | Continuous joint with unrestricted rotation | `None`, `None` |
| `"unspecified"` | Revolute joint with no position bounds | `None`, `None` |

A revolute joint with neither bound is unspecified, including one with only
effort/velocity limits. If it supplies just one position bound, the other
defaults to zero. A continuous joint is unrestricted when a bound is missing,
the endpoints are equal, or the span is exactly one turn. Other explicit
continuous ranges are classified as bounded.

When building constraints or a robot, continuous and unspecified limits allow
any turn. Positive bounded spans below 360° repeat each turn: for example,
360° to 370° admits both 5° and 365°. Spans above 360° impose absolute travel
limits.

An explicit revolute span of exactly 360° also imposes absolute stops. The
importer moves one solver endpoint outward by a minimal floating-point amount
to preserve this behavior: ordinary `Constraints` treats exactly 360° as
unrestricted. `chain.limits` retains the declared endpoints, so it is the
appropriate source for displaying imported bounds.

A revolute joint with equal lower and upper bounds remains inspectable in
`chain.limits`, but `constraints()`, `to_robot()`, and the `Robot` import
constructors reject it. The solver cannot represent a locked joint with those
endpoints because it interprets them as unrestricted rotation.

## Supported Geometry And Scope

The selected path must contain exactly six independent `revolute` or
`continuous` joints with OPW geometry:

- J2 and J3 are parallel; J1 is perpendicular to J2, and J4 to J3.
- The three wrist axes meet at one point; J5 is perpendicular to J4 and J6.
- The arm and wrist can be bent at joint zero. Mount and tool orientations
  can be arbitrary.

Joint names and XML declaration order do not determine axis order; the link
path does. Side branches, such as gripper fingers, are ignored. A rotary
mimic joint on the selected path is rejected, as are prismatic joints,
unsupported geometry, and ambiguous or incomplete paths. Inputs must contain
finite numeric values; joint axes must be unit vectors.
Invalid URDF raises `ValueError`; file access failures from
`Robot.from_urdf_file` propagate as `OSError` subclasses.

This imports kinematics and position limits. It does not import visual or
collision meshes, resolve mesh package paths, or construct a
`KinematicsWithShape`. Intermediate poses from `forward_with_joint_poses`
use OPW joint frames, which may differ from URDF link and mesh frames.
Transform meshes into the expected local frames before using the
[mesh and collision API](meshes-and-collisions.md).
