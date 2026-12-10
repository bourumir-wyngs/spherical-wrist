# API Reference

This page is a compact map of the public Python API. Use IDE tooltips and the
Python wrapper docstrings for exact signatures.

## Types

`Joints`
: Tuple of six floats: J1 through J6.

`TcpBox`
: Three `(min, max)` pairs for visualization TCP controls: x, y, z.

`KinematicModel`
: OPW geometry parameters, offsets, and axis flips.

`Robot`
: Kinematics-only robot.

`UrdfChain`
: Imported OPW model, base/tool transforms, and six position limits.

`UrdfJointLimit`
: Imported limit with `kind` (`"bounded"`, `"continuous"`, or `"unspecified"`)
  and optional `lower`/`upper` endpoints.

`Frame`
: Working-frame retargeting transform. Build with `Frame.from_tie(...)` when
  the measured target tie points may include uniform scale.

`KinematicsWithShape`
: Robot with six joint meshes and optional collision geometry.

`Mesh`
: Triangle mesh with loading, transforms, and pairwise collision checks.

`Constraints`
: Joint limits and IK sorting preference.
  Starting with version 0.0.4, ranges wider than 360° define absolute limits on joint 
  travel. This supports joints that can rotate through multiple yet limited number of turns.
  Use a range of exactly 360° (for example, `-180°` to `180°`) for an
  unrestricted joint, or exactly `2 * pi` radians with `radians=True`.
  See [Joint Constraints](quickstart.md#joint-constraints) for an example.

`SafetyDistances`
: Collision/proximity policy for robot, tool, base, and environment pairs.

`RRTPlanner`
: Joint-space collision-free planner.

`CartesianPlanner`
: Cartesian TCP stroke planner.

`AnnotatedJoints`
: Cartesian planner output item with `joints`, `flags`, and `move_into`.

`VisualizationHandle`
: Non-blocking visualization window control handle.

`Jacobian`
: Numerical 6x6 TCP Jacobian for one robot joint configuration.

`BatchPoseError`
: `ValueError` subclass raised when bulk inverse validation rejects a pose
  matrix. Its integer `pose_index` is the zero-based index in the supplied
  batch; `__cause__` is the original validation `ValueError`. Import it from
  `spherical_wrist`. If several poses are invalid, parallel validation may
  report any one of their indices. Whole-batch shape and type errors remain
  ordinary `ValueError` or `TypeError` exceptions without `pose_index`.

## Constants

Joint and collision object angle indices in a pose array:

- `J1`, `J2`, `J3`, `J4`, `J5`, `J6`
- `J_TOOL`
- `J_BASE`

Constraint sorting:

- `BY_PREV`
- `BY_CONSTRAINTS`
- `CONSTRAINT_CENTERED`

Safety:

- `NEVER_COLLIDES`
- `TOUCH_ONLY`
- `CHECK_MODE_ALL`
- `CHECK_MODE_FIRST_COLLISION_ONLY`
- `CHECK_MODE_NO_CHECK`

Cartesian path flags:

- `PATH_FLAG_ONBOARDING`
- `PATH_FLAG_TRACE`
- `PATH_FLAG_LIN_INTERP`
- `PATH_FLAG_LAND`
- `PATH_FLAG_LANDING`
- `PATH_FLAG_PARK`
- `PATH_FLAG_PARKING`
- `PATH_FLAG_FORWARDS`
- `PATH_FLAG_BACKWARDS`
- `PATH_FLAG_RECONFIGURING`
- `PATH_FLAG_ORIGINAL`
- `PATH_FLAG_DEBUG`

Move kinds:

- `MOVE_KIND_JOINT`
- `MOVE_KIND_CARTESIAN`

## `Robot`

```python
Robot(
    kinematic_model,
    degrees=True,
    tool=None,
    base=None,
    frame=None,
    parallelogram=None,
    constraints=None,
)
```

Main methods:

- `from_urdf(xml, base_link, tip_link, *, degrees=True, sorting_weight=BY_PREV)`
- `from_urdf_file(path, base_link, tip_link, *, degrees=True, sorting_weight=BY_PREV)`
- `from_xacro(path, base_link, tip_link, *, packages=None, degrees=True, sorting_weight=BY_PREV)`
- `forward(joints, tool=None, ee_transform=None)`
- `inverse(pose, current_joints=None, tool=None, ee_transform=None)`
- `inverse_multiple(poses, ee_transform=None, *, tool=None)`
- `branch(joints) -> Branch | None`
- `ik(pose, reference=None, ee_transform=None, *, tool=None) -> list[IKResult]`
- `ik_multiple(poses, reference=None, ee_transform=None, *, tool=None) -> list[list[IKResult]]`
- `inverse_continuing(pose, previous_joints, tool=None, ee_transform=None)`
- `inverse_5dof(pose, j6=0.0, tool=None, ee_transform=None)`
- `inverse_continuing_5dof(pose, previous_joints, tool=None, ee_transform=None)`
- `forward_with_joint_poses(joints)`

`frame` accepts either a SciPy `RigidTransform` or `Frame.from_tie(...)`.
Base and tool transforms are rigid. A `Frame` may include uniform scale and is
applied to the final TCP pose.

`branch` identifies a joint configuration by its shoulder, elbow and wrist
choices. `ik` and `ik_multiple` return eight slots per pose indexed by
`Branch.index`. Each `IKResult` includes the branch, joints, geometry status,
joint-limit diagnostics, singularities, recovery methods and branch family.
See the [result field reference](bulk-inverse.md#inspecting-configurations).

`inverse_multiple` accepts a SciPy `RigidTransform` stack or a sequence of
transforms and returns `list[list[Joints]]`, with one list of constraint-filtered
solutions per input pose. A single transform produces one output list; an empty
sequence returns `[]`. Empty per-pose lists represent targets with no valid
solutions. Every pose is solved independently using the behavior of
`inverse(pose)` with its default `current_joints=None`. Solving runs in parallel
in Rust with the GIL released. See
[Bulk Inverse Kinematics](bulk-inverse.md) for input examples, memory usage,
and handling `BatchPoseError` by pose index.

## URDF and Xacro Import

```python
from_urdf_chain(xml, base_link, tip_link, *, degrees=True) -> UrdfChain
import_xacro(path, base_link, tip_link, *, packages=None, degrees=True) -> UrdfChain
```

Read-only chain properties: `degrees`, `kinematic_model`, `base`, `tool`,
`limits`. Model offsets and limit endpoints use the selected angle unit;
base/tool transforms are SciPy `RigidTransform` values with translations in
meters. Limit endpoints are `None` for unrestricted joints.

- `chain.constraints(sorting_weight=BY_PREV) -> Constraints`
- `chain.to_robot(sorting_weight=BY_PREV) -> Robot`

See [Importing URDF](urdf.md) for path selection, supported geometry,
base/tool composition, and conversion of raw bounds into solver constraints.

## `Frame`

```python
Frame.from_tie(
    original_tie_points,
    target_tie_points,
)
```

`original_tie_points` and `target_tie_points` must each have shape `(3, 3)`.
Each row is one `[x, y, z]` tie point. The target points may be translated,
rotated, and uniformly scaled relative to the original points. Non-uniform
scale and shear are rejected.

Main properties and methods:

- `scale`
- `translation`
- `as_matrix()`
- `transform_pose(pose)`
- `inverse_transform_pose(pose)`

## `KinematicsWithShape`

```python
KinematicsWithShape(
    kinematic_model,
    joint_meshes,
    degrees=True,
    constraints=None,
    base=None,
    tool=None,
    parallelogram=None,
    base_mesh=None,
    tool_mesh=None,
    environment=(),
    safety=None,
    first_collision_only=False,
)
```

Main methods:

- `forward`
- `inverse`
- `inverse_multiple(poses)`
- `branch(joints)`
- `ik(pose, reference=None)`
- `ik_multiple(poses, reference=None)`
- `inverse_continuing`
- `inverse_5dof`
- `inverse_continuing_5dof`
- `forward_with_joint_poses`
- `collides`
- `collision_details`
- `near`
- `non_colliding_offsets`
- `positioned_robot`
- `visualize`

`inverse_multiple` uses the same input and output format as the `Robot` method
and additionally filters solutions using the shaped robot's configured
collision and safety policy. Setting safety mode to `"no_check"` disables
collision checks, as it does for scalar `inverse`.

`ik` and `ik_multiple` retain all analytical branches. Check a verified
candidate's `violated_joints` and call `collides(candidate.joints)` to
determine whether the configuration is usable in the current scene.

## Planners

```python
RRTPlanner(
    step_size_joint_space=3.0,
    max_try=2000,
    debug=False,
    radians=False,
    smooth=0,
)
```

```python
CartesianPlanner(
    check_step_m=0.02,
    check_step_rad=3.0,
    max_transition_cost=3.0,
    transition_coefficients=None,
    linear_recursion_depth=8,
    rrt=None,
    allow_reconfigure=True,
    max_solutions_await=3,
    include_linear_interpolation=True,
    debug=False,
    radians=False,
)
```

See [Path Planning](path-planning.md) for how to use them.

## `Jacobian`

```python
Jacobian(robot, joints, epsilon=1e-6, tool=None, ee_transform=None)
```

Main methods:

- `matrix(radians=False)`
- `velocities(linear_velocity, angular_velocity=(0.0, 0.0, 0.0), radians=False)`
- `velocities_fixed(vx, vy, vz, radians=False)`
- `velocities_from_vector(twist, radians=False)`
- `torques(force, torque=(0.0, 0.0, 0.0), radians=False)`
- `torques_from_vector(wrench, radians=False)`

See [Jacobian](jacobian.md) for row order, units, and examples.
