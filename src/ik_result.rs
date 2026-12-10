use super::*;
use rs_opw_kinematics::ik_result::{
    Branch as RsBranch, Elbow, GeometryStatus, IKResult as RsIKResult, Recovery, Shoulder,
    Singularity, Wrist,
};

/// One analytical configuration of the shoulder, elbow and wrist in OPW model coordinates.
#[pyclass(frozen, eq, hash, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Branch(pub(crate) RsBranch);

#[pymethods]
impl Branch {
    /// Zero-based position in the eight ordered IK results.
    #[getter]
    fn index(&self) -> usize {
        self.0.index()
    }

    /// Shoulder radial root, either "first" or "second".
    #[getter]
    fn shoulder(&self) -> &'static str {
        match self.0.shoulder() {
            Shoulder::First => "first",
            Shoulder::Second => "second",
        }
    }

    /// Elbow root, either "positive" or "negative".
    #[getter]
    fn elbow(&self) -> &'static str {
        match self.0.elbow() {
            Elbow::Positive => "positive",
            Elbow::Negative => "negative",
        }
    }

    /// Wrist bend, either "principal" or "flipped".
    #[getter]
    fn wrist(&self) -> &'static str {
        match self.0.wrist() {
            Wrist::Principal => "principal",
            Wrist::Flipped => "flipped",
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Branch(index={}, shoulder={:?}, elbow={:?}, wrist={:?})",
            self.index(),
            self.shoulder(),
            self.elbow(),
            self.wrist()
        )
    }
}

/// The stored joints and diagnostics for one of the eight analytical IK branches.
#[pyclass(frozen)]
pub(crate) struct IKResult {
    slot: RsIKResult,
    degrees: bool,
}

#[pymethods]
impl IKResult {
    /// Six angles in the robot's units, or six NaNs when there is no candidate.
    #[getter]
    fn joints(&self) -> bulk_inverse::JointTuple {
        array_to_tuple(angles_from_radians(self.slot.joints, !self.degrees))
    }

    /// Analytical configuration assigned to this slot, including when it has no root.
    #[getter]
    fn branch(&self) -> Branch {
        Branch(self.slot.meta.branch)
    }

    /// Outcome of solving and verifying the pose equations, independent of joint limits.
    #[getter]
    fn geometry(&self) -> &'static str {
        match self.slot.meta.geometry {
            GeometryStatus::Verified => "verified",
            GeometryStatus::NoRealRoot => "no_real_root",
            GeometryStatus::FailedPoseCheck => "failed_pose_check",
            GeometryStatus::NoRepresentativeFound => "no_representative_found",
            GeometryStatus::InvalidInput => "invalid_input",
            GeometryStatus::Unsupported => "unsupported",
        }
    }

    /// Singularities identified in OPW model coordinates.
    #[getter]
    fn singularities(&self) -> Vec<&'static str> {
        self.slot
            .meta
            .singularities
            .iter()
            .map(|value| match value {
                Singularity::FreeJ1 => "free_j1",
                Singularity::FreeJ2 => "free_j2",
                Singularity::ExtendedElbow => "extended_elbow",
                Singularity::FoldedElbow => "folded_elbow",
                Singularity::ShoulderCylinderBoundary => "shoulder_cylinder_boundary",
                Singularity::WristZero => "wrist_zero",
                Singularity::WristPi => "wrist_pi",
            })
            .collect()
    }

    /// Methods used to select representative angles at a singularity.
    #[getter]
    fn recovery(&self) -> Vec<&'static str> {
        self.slot
            .meta
            .recovery
            .iter()
            .map(|value| match value {
                Recovery::FreeJ1Search => "free_j1_search",
                Recovery::FreeJ2Search => "free_j2_search",
                Recovery::WristPhase => "wrist_phase",
            })
            .collect()
    }

    /// Ordered branch indices in the same geometric family, empty for an unidentified family.
    #[getter]
    fn family(&self) -> Vec<usize> {
        self.slot.meta.family.iter().map(RsBranch::index).collect()
    }

    /// Zero-based indices of joints with evaluated limits.
    #[getter]
    fn checked_joints(&self) -> Vec<usize> {
        self.slot.meta.limits.checked().iter().collect()
    }

    /// Zero-based indices of joints outside their evaluated limits.
    #[getter]
    fn violated_joints(&self) -> Vec<usize> {
        self.slot.meta.limits.violated().iter().collect()
    }

    /// Zero-based joint index giving the smallest measured limit margin, or None.
    #[getter]
    fn limiting_joint(&self) -> Option<usize> {
        self.slot.meta.limiting_joint()
    }

    /// Smallest signed limit clearance in the robot's angle units. Negative values
    /// indicate violations, +inf indicates no effective limits, and NaN is unevaluated.
    #[getter]
    fn limit_margin(&self) -> f64 {
        angle_from_internal(self.slot.limit_margin_rad, !self.degrees)
    }
}

pub(crate) fn solve_ik(
    robot: &dyn Kinematics,
    pose: &Pose,
    reference: Option<&Joints>,
    degrees: bool,
) -> [IKResult; 8] {
    robot
        .ik(pose, reference)
        .map(|slot| IKResult { slot, degrees })
}
