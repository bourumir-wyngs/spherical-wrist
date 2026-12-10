use super::*;
use rs_opw_kinematics::urdf::{UrdfChain as RsUrdfChain, UrdfJointLimit};
use std::collections::BTreeMap;
use std::path::PathBuf;

type JointLimit = (&'static str, Option<f64>, Option<f64>);

/// Imported geometry, frames, and declared limits for a selected URDF chain.
#[pyclass(frozen)]
pub(crate) struct UrdfChain {
    chain: RsUrdfChain,
    degrees: bool,
}

#[pyfunction]
#[pyo3(signature = (xml, base_link, tip_link, degrees=true))]
pub(crate) fn from_urdf_chain(
    xml: &str,
    base_link: &str,
    tip_link: &str,
    degrees: bool,
) -> PyResult<UrdfChain> {
    let chain = rs_opw_kinematics::urdf::from_urdf_chain(xml, base_link, tip_link)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(UrdfChain { chain, degrees })
}

#[pyfunction]
#[pyo3(signature = (path, base_link, tip_link, packages, degrees=true))]
pub(crate) fn import_xacro(
    py: Python<'_>,
    path: PathBuf,
    base_link: &str,
    tip_link: &str,
    packages: BTreeMap<String, PathBuf>,
    degrees: bool,
) -> PyResult<UrdfChain> {
    let chain = py
        .detach(|| {
            let directories: Vec<_> = packages
                .iter()
                .map(|(name, dir)| (name.as_str(), dir.as_path()))
                .collect();
            rs_opw_kinematics::urdf::import_xacro(path, base_link, tip_link, &directories)
        })
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(UrdfChain { chain, degrees })
}

#[pymethods]
impl UrdfChain {
    #[getter]
    fn degrees(&self) -> bool {
        self.degrees
    }

    #[getter]
    fn kinematic_model(&self) -> KinematicModel {
        KinematicModel::from_parameters(self.chain.parameters, self.degrees)
    }

    #[getter]
    fn base(&self) -> [[f64; 4]; 4] {
        pose_to_matrix(self.chain.base)
    }

    #[getter]
    fn tool(&self) -> [[f64; 4]; 4] {
        pose_to_matrix(self.chain.tool)
    }

    #[getter]
    fn limits(&self) -> PyResult<Vec<JointLimit>> {
        self.chain
            .limits
            .iter()
            .map(|limit| match *limit {
                UrdfJointLimit::Unspecified => Ok(("unspecified", None, None)),
                UrdfJointLimit::Continuous => Ok(("continuous", None, None)),
                UrdfJointLimit::Bounded { lower, upper } => {
                    let convert = |angle: f64| {
                        if self.degrees {
                            angle.to_degrees()
                        } else {
                            angle
                        }
                    };
                    Ok(("bounded", Some(convert(lower)), Some(convert(upper))))
                }
                _ => Err(PyValueError::new_err("unsupported URDF joint limit kind")),
            })
            .collect()
    }

    #[pyo3(signature = (sorting_weight=BY_PREV))]
    fn constraints(&self, sorting_weight: f64) -> PyResult<Constraints> {
        if !sorting_weight.is_finite() {
            return Err(PyValueError::new_err("sorting_weight must be finite"));
        }
        // Use the importer's conversion, including its exact-one-turn handling,
        // rather than reconstructing solver limits from the displayed metadata.
        let robot = self
            .chain
            .to_robot(sorting_weight)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        robot
            .constraints()
            .as_ref()
            .copied()
            .map(Constraints::from_rs_constraints)
            .ok_or_else(|| PyValueError::new_err("URDF solver did not provide joint constraints"))
    }
}
