use itertools::Itertools;
use numpy::{PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::types::PyModuleMethods;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::sync::Mutex;

use kn_graph::dtype::{DBool, DTensor};
use kn_graph::optimizer::optimize_graph;
use kn_graph::shape::{infer_batch_size, ConcreteShape};
use kn_graph::{graph::Graph, onnx::load_graph_from_onnx_bytes};
use kn_runtime::{CudaDevice, Device, PreparedGraph};

#[pymodule]
fn kyanite(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGraph>()?;
    m.add_class::<PyPrepared>()?;

    Ok(())
}

#[pyclass(name = "Graph")]
struct PyGraph {
    inner: Graph,
}

#[pyclass(name = "Prepared")]
struct PyPrepared {
    inner: Mutex<PreparedGraph>,
}

#[pymethods]
impl PyGraph {
    #[staticmethod]
    fn from_bytes(bytes: &[u8]) -> PyResult<Self> {
        match load_graph_from_onnx_bytes(bytes) {
            Ok(inner) => Ok(PyGraph { inner }),
            Err(e) => Err(PyRuntimeError::new_err(e.to_string())),
        }
    }

    fn optimize(&self) -> PyGraph {
        PyGraph {
            inner: optimize_graph(&self.inner, Default::default()),
        }
    }

    fn infer_batch_size<'py>(&self, inputs: Vec<Bound<'py, PyUntypedArray>>) -> PyResult<Option<usize>> {
        let expected = self.inner.input_shapes();
        let actual = inputs
            .iter()
            .map(|a| ConcreteShape::new(a.shape().to_owned()))
            .collect_vec();

        infer_batch_size(&expected, &actual)
            .map_err(|e| PyRuntimeError::new_err(format!("Could not infer batch size: {:?}", e)))
    }

    fn prepare(&self, device: &str, batch_size: usize) -> PyResult<PyPrepared> {
        let device = parse_device(device).map_err(|err| match err {
            DeviceError::InvalidString => PyTypeError::new_err(format!("Invalid device string: '{}'", device)),
            DeviceError::NoCudaDevice => PyRuntimeError::new_err("No CUDA device found"),
            DeviceError::InvalidCudaIndex => PyRuntimeError::new_err("Invalid CUDA device index"),
        })?;

        let inner = device.prepare(self.inner.clone(), batch_size);
        Ok(PyPrepared {
            inner: Mutex::new(inner),
        })
    }
}

#[pymethods]
impl PyPrepared {
    fn eval<'py>(
        &mut self,
        inputs: Vec<Bound<'py, PyUntypedArray>>,
        py: Python<'py>,
    ) -> PyResult<Vec<Bound<'py, PyUntypedArray>>> {
        let inputs_dtensor: Vec<_> = inputs.into_iter().map(|t| array_to_tensor(py, &t)).try_collect()?;
        let mut inner = self.inner.lock().unwrap();
        let outputs_dtensor = inner.eval(&inputs_dtensor);
        let outputs = outputs_dtensor
            .into_iter()
            .map(|t| tensor_to_array(py, t))
            .collect_vec();
        Ok(outputs)
    }
}

fn array_to_tensor(py: Python, array: &Bound<'_, PyUntypedArray>) -> Result<DTensor, PyErr> {
    macro_rules! branch {
        ($ty:ident, $wrap: ident) => {
            if array.dtype().is_equiv_to(&numpy::dtype::<$ty>(py)) {
                let array = array.cast::<numpy::PyArrayDyn<$ty>>()?;
                let view = unsafe { array.as_array() };
                return Ok(DTensor::$wrap(view.into_owned().into_shared()));
            }
        };
    }

    branch!(f32, F32);
    branch!(f64, F64);
    branch!(i8, I8);
    branch!(i16, I16);
    branch!(i32, I32);
    branch!(i64, I64);
    branch!(u8, U8);
    branch!(u16, U16);
    branch!(u32, U32);
    branch!(u64, U64);

    // bool needs slightly different code
    if array.dtype().is_equiv_to(&numpy::dtype::<bool>(py)) {
        let array = array.cast::<PyArrayDyn<bool>>()?;
        let view = unsafe { array.as_array() };
        let owned = view.mapv(DBool);
        return Ok(DTensor::Bool(owned.into_shared()));
    }

    Err(PyTypeError::new_err(format!(
        "Unsupported dtype {:?} for input tensor",
        array.dtype()
    )))
}

fn tensor_to_array(py: Python, tensor: DTensor) -> Bound<PyUntypedArray> {
    match tensor {
        DTensor::F32(tensor) => PyArrayDyn::from_array(py, &tensor).as_untyped().clone(),
        DTensor::F64(tensor) => PyArrayDyn::from_array(py, &tensor).as_untyped().clone(),
        DTensor::I8(tensor) => PyArrayDyn::from_array(py, &tensor).as_untyped().clone(),
        DTensor::I16(tensor) => PyArrayDyn::from_array(py, &tensor).as_untyped().clone(),
        DTensor::I32(tensor) => PyArrayDyn::from_array(py, &tensor).as_untyped().clone(),
        DTensor::I64(tensor) => PyArrayDyn::from_array(py, &tensor).as_untyped().clone(),
        DTensor::U8(tensor) => PyArrayDyn::from_array(py, &tensor).as_untyped().clone(),
        DTensor::U16(tensor) => PyArrayDyn::from_array(py, &tensor).as_untyped().clone(),
        DTensor::U32(tensor) => PyArrayDyn::from_array(py, &tensor).as_untyped().clone(),
        DTensor::U64(tensor) => PyArrayDyn::from_array(py, &tensor).as_untyped().clone(),
        DTensor::Bool(tensor) => {
            let tensor = tensor.mapv(|b| b.0);
            PyArrayDyn::from_array(py, &tensor).as_untyped().clone()
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub enum DeviceError {
    InvalidString,
    NoCudaDevice,
    InvalidCudaIndex,
}

fn parse_device(device: &str) -> Result<Device, DeviceError> {
    let device = device.to_lowercase();

    if device == "best" {
        return Ok(Device::best());
    }
    if device == "cpu" {
        return Ok(Device::Cpu);
    }
    if device == "cuda" {
        return Device::first_cuda().ok_or(DeviceError::NoCudaDevice);
    }

    if let Some(("cuda", index)) = device.split_once(':') {
        if let Ok(index) = index.parse() {
            return match CudaDevice::new(index) {
                Ok(device) => Ok(Device::Cuda(device)),
                Err(_) => Err(DeviceError::InvalidCudaIndex),
            };
        }
    }

    Err(DeviceError::InvalidString)
}
