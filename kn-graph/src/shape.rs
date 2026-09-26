use std::convert::TryInto;
use std::fmt::{Debug, Display, Formatter};
use std::ops::ControlFlow;

use itertools::{enumerate, Itertools};

#[macro_export]
macro_rules! shape {
    [$($(*)? $value:expr),* $(,)?] => {
        $crate::shape::Shape::new(vec![$($crate::shape::Size::from($value)),*])
    };
}

/// A shape with each dimension corresponding to [Size].
///
/// Use one of the constructor [Shape::new], one of the utilities [Shape::single], [Shape::fixed], [Shape::ones] or
/// the the `shape!` macro to conveniently construct one:
/// ```
/// # use kn_graph::shape;
/// # use kn_graph::shape::{Shape, Size};
/// // these are all equivalent
/// shape![Size::BATCH, 16, 8, 8];
/// Shape::new(vec![Size::BATCH, 16.into(), 8.into(), 8.into()]);
/// Shape::new(vec![Size::BATCH, Size::fixed(16), Size::fixed(8), Size::fixed(8)]);
/// ```
#[derive(Clone, Eq, PartialEq, Hash)]
pub struct Shape {
    pub dims: Vec<Size>,
}

/// A size expression of the form `F * pow(batch_size, N)`.
///
/// Can represent fixed sizes, sizes proportional to the batch size or any other higher power of the batch size.
#[derive(Copy, Clone, Eq, PartialEq, Hash)]
pub struct Size {
    batch_exp: u32,
    fixed_factor: usize,
}

/// A shape with each dimension being a fixed `usize`.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct ConcreteShape {
    pub dims: Vec<usize>,
}

// TODO unify all shape types into a generic "Shape<S>"
//  what about strides?
impl Shape {
    pub const SCALAR: Shape = Shape { dims: vec![] };

    pub fn new(dims: Vec<Size>) -> Shape {
        Shape { dims }
    }

    pub fn single(size: Size) -> Shape {
        Shape { dims: vec![size] }
    }

    pub fn fixed(dims: &[usize]) -> Shape {
        let dims = dims.iter().map(|&d| Size::fixed(d)).collect_vec();
        Shape { dims }
    }

    pub fn ones(rank: usize) -> Shape {
        Shape::new(vec![Size::ONE; rank])
    }

    pub fn zeros(rank: usize) -> Shape {
        Shape::new(vec![Size::ZERO; rank])
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn assert_has_axis(&self, axis: usize) {
        assert!(axis < self.rank(), "Axis {} out of bounds for {:?}", axis, self);
    }

    pub fn as_fixed(&self) -> Option<ConcreteShape> {
        self.dims
            .iter()
            .map(|d| d.try_unwrap_fixed().ok_or(()))
            .try_collect()
            .ok()
            .map(ConcreteShape::new)
    }

    pub fn unwrap_fixed(&self, what: &str) -> ConcreteShape {
        let dims = self.dims.iter().map(|d| d.unwrap_fixed(what)).collect_vec();
        ConcreteShape { dims }
    }

    pub fn eval(&self, batch_size: usize) -> ConcreteShape {
        let dims = self.dims.iter().map(|d| d.eval(batch_size)).collect_vec();
        ConcreteShape { dims }
    }

    pub fn size(&self) -> Size {
        self.dims.iter().copied().product()
    }

    pub fn unwrap_1(&self) -> Size {
        assert_eq!(1, self.dims.len(), "Expected rank 1 shape");
        self.dims[0]
    }

    pub fn unwrap_2(&self) -> [Size; 2] {
        self.dims
            .as_slice()
            .try_into()
            .unwrap_or_else(|_| panic!("Expected rank 2 shape, got {:?}", self))
    }

    pub fn unwrap_3(&self) -> [Size; 3] {
        self.dims
            .as_slice()
            .try_into()
            .unwrap_or_else(|_| panic!("Expected rank 3 shape, got {:?}", self))
    }

    pub fn unwrap_4(&self) -> [Size; 4] {
        self.dims
            .as_slice()
            .try_into()
            .unwrap_or_else(|_| panic!("Expected rank 4 shape, got {:?}", self))
    }

    pub fn concat(mut self, other: &Shape) -> Shape {
        self.dims.extend_from_slice(&other.dims);
        self
    }

    pub fn batched(&self) -> Shape {
        shape![Size::BATCH].concat(self)
    }

    /// Build a new shape with the shape at `axis` replaced by `replacement`, the rest are kept as-is.
    pub fn replace(&self, axis: usize, replacement: Shape) -> Shape {
        self.replace_all(&[axis], replacement)
    }

    pub fn replace_all(&self, axes: &[usize], replacement: Shape) -> Shape {
        // validate axes
        assert!(axes.iter().all_unique(), "Axes must be unique, got {:?}", axes);

        for &axis in axes {
            self.assert_has_axis(axis);
        }

        // construct new shape
        let mut dims = vec![];
        for i in 0..self.rank() {
            if axes.contains(&i) {
                dims.extend_from_slice(&replacement.dims);
            } else {
                dims.push(self[i])
            }
        }

        Shape::new(dims)
    }

    /// Build a new shape with the shape at `axis` kept and all other axes replaced by `rest`.
    pub fn keep(&self, axis: usize, rest: Size) -> Shape {
        self.assert_has_axis(axis);

        let mut dims = self.dims.clone();
        for (i, d) in enumerate(&mut dims) {
            if i != axis {
                *d = rest;
            }
        }
        Shape::new(dims)
    }

    pub fn repeat_unary(&self, axis: usize, new_size: Size) -> Shape {
        self.assert_has_axis(axis);

        assert_eq!(
            self.dims[axis],
            Size::ONE,
            "Repeated axis {} must have length 1 for {:?}",
            axis,
            self
        );

        let mut dims = self.dims.clone();
        dims[axis] = new_size;
        Shape::new(dims)
    }

    pub fn insert(&self, axis: usize, size: Size) -> Shape {
        assert!(
            axis <= self.rank(),
            "Axis {} out of bounds for inserting into {:?}",
            axis,
            self
        );

        let mut dims = self.dims.clone();
        dims.insert(axis, size);
        Shape::new(dims)
    }

    pub fn split(&self, index: usize) -> (Shape, Shape) {
        assert!(
            index <= self.rank(),
            "Split index {} out of bounds for {:?}",
            index,
            self
        );

        let body = self.dims[..index].to_vec();
        let tail = self.dims[index..].to_vec();

        (Shape::new(body), Shape::new(tail))
    }
}

impl From<usize> for Size {
    fn from(fixed_factor: usize) -> Self {
        Size::fixed(fixed_factor)
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum DivResult {
    Exact(Size),
    Remainder(usize),
    Impossible,
}

impl Size {
    pub const ZERO: Size = Size::new(0, 0);
    pub const ONE: Size = Size::new(0, 1);
    pub const BATCH: Size = Size::new(1, 1);

    pub const fn new(batch_exp: u32, fixed_factor: usize) -> Size {
        if fixed_factor == 0 {
            Size {
                batch_exp: 0,
                fixed_factor: 0,
            }
        } else {
            Size {
                batch_exp,
                fixed_factor,
            }
        }
    }

    pub const fn fixed(size: usize) -> Size {
        Size {
            batch_exp: 0,
            fixed_factor: size,
        }
    }

    pub const fn is_zero(&self) -> bool {
        matches!(
            self,
            Size {
                batch_exp: 0,
                fixed_factor: 0
            }
        )
    }

    pub const fn components_factor_exp(self) -> (usize, u32) {
        (self.fixed_factor, self.batch_exp)
    }

    pub fn eval(self, batch_size: usize) -> usize {
        batch_size.pow(self.batch_exp) * self.fixed_factor
    }

    pub fn try_unwrap_fixed(self) -> Option<usize> {
        if self.batch_exp == 0 {
            Some(self.fixed_factor)
        } else {
            None
        }
    }

    #[track_caller]
    pub fn unwrap_fixed(self, what: &str) -> usize {
        assert_eq!(0, self.batch_exp, "{} must be fixed, but got size {:?}", what, self);
        self.fixed_factor
    }

    pub fn floor_div(self, rhs: Self) -> Option<Self> {
        if self.batch_exp < rhs.batch_exp {
            None
        } else {
            Some(Size::new(
                self.batch_exp - rhs.batch_exp,
                self.fixed_factor / rhs.fixed_factor,
            ))
        }
    }

    pub fn div_rem(self, rhs: impl Into<Size>) -> DivResult {
        let rhs = rhs.into();
        let fixed_rem = self.fixed_factor % rhs.fixed_factor;
        if self.batch_exp < rhs.batch_exp {
            DivResult::Impossible
        } else if fixed_rem != 0 {
            DivResult::Remainder(fixed_rem)
        } else {
            DivResult::Exact(Size::new(
                self.batch_exp - rhs.batch_exp,
                self.fixed_factor / rhs.fixed_factor,
            ))
        }
    }
}

impl ConcreteShape {
    pub fn new(dims: Vec<usize>) -> Self {
        ConcreteShape { dims }
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn size(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn unwrap_2(&self) -> [usize; 2] {
        self.dims.as_slice().try_into().expect("Expected rank 2 shape")
    }

    pub fn unwrap_3(&self) -> [usize; 3] {
        self.dims.as_slice().try_into().expect("Expected rank 2 shape")
    }

    pub fn unwrap_4(&self) -> [usize; 4] {
        self.dims.as_slice().try_into().expect("Expected rank 4 shape")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShapeMismatch {
    DifferentLength,
    ConstantMismatch,
    BatchConflict,
    ImpossibleBatchValue,
}

/// Infer what the batch size should be for the given input shapes.
///
/// Returns:
/// * `Ok(Some(batch_size))` if the batch size can be inferred
/// * `Ok(None)` if any batch size would fit
/// * `Err(ShapeMismatch)` if no batch size would fit,
///   either because there are conflicting requirements or because there is some other shape mismatch
pub fn infer_batch_size(expected: &[Shape], actual: &[ConcreteShape]) -> Result<Option<usize>, ShapeMismatch> {
    infer_batch_size_dims(
        expected.iter().flat_map(|s| s.dims.iter().copied()),
        actual.iter().flat_map(|s| s.dims.iter().copied()),
    )
}

/// Same as [infer_batch_size], except for individual dimensions.
pub fn infer_batch_size_dims(
    expected: impl IntoIterator<Item = Size>,
    actuals: impl IntoIterator<Item = usize>,
) -> Result<Option<usize>, ShapeMismatch> {
    let mut shapes = expected.into_iter();
    let mut actuals = actuals.into_iter();

    let mut batch_size = None;

    loop {
        let (expected, actual) = match (shapes.next(), actuals.next()) {
            (Some(shape), Some(actual)) => (shape, actual),
            (None, None) => return Ok(batch_size),
            _ => return Err(ShapeMismatch::DifferentLength),
        };

        let (factor, exp) = expected.components_factor_exp();

        if exp == 0 {
            // constant dim, check match
            if actual != factor {
                return Err(ShapeMismatch::ConstantMismatch);
            }
        } else {
            // dim containing batch
            if let Some(batch_size) = batch_size {
                // we already know the batch size, check match
                if actual != expected.eval(batch_size) {
                    return Err(ShapeMismatch::BatchConflict);
                }
            } else {
                // we don't know the batch size, compute it
                let batch_size_approx = (actual as f64 / factor as f64).powf(1.0 / exp as f64) as usize;

                let deltas = [0, 1, -1, 2, -2];
                let batch_size_exact = deltas
                    .iter()
                    .find_map(|&delta| {
                        let cand = batch_size_approx.checked_add_signed(delta).unwrap();
                        if factor * cand.pow(exp) == actual {
                            Some(cand)
                        } else {
                            None
                        }
                    })
                    .ok_or(ShapeMismatch::ImpossibleBatchValue)?;

                batch_size = Some(batch_size_exact);
            }
        }
    }
}

impl<R: Into<Size>> std::ops::Add<R> for Size {
    type Output = Option<Size>;

    fn add(self, rhs: R) -> Self::Output {
        let rhs = rhs.into();
        if self == Size::ZERO {
            return Some(rhs);
        }
        if rhs == Size::ZERO {
            return Some(self);
        }
        if self.batch_exp != rhs.batch_exp {
            return None;
        }

        Some(Size::new(self.batch_exp, self.fixed_factor + rhs.fixed_factor))
    }
}

impl<R: Into<Size>> std::ops::Sub<R> for Size {
    type Output = Option<Size>;

    fn sub(self, rhs: R) -> Self::Output {
        let rhs = rhs.into();
        if rhs == Size::ZERO {
            return Some(self);
        }

        if self.batch_exp != rhs.batch_exp || self.fixed_factor < rhs.fixed_factor {
            return None;
        }

        Some(Size::new(self.batch_exp, self.fixed_factor - rhs.fixed_factor))
    }
}

impl<R: Into<Size>> std::ops::Mul<R> for Size {
    type Output = Size;

    fn mul(self, rhs: R) -> Self::Output {
        let rhs = rhs.into();
        Size::new(self.batch_exp + rhs.batch_exp, self.fixed_factor * rhs.fixed_factor)
    }
}

impl<R: Into<Size>> std::ops::Div<R> for Size {
    type Output = Option<Size>;

    fn div(self, rhs: R) -> Self::Output {
        match self.div_rem(rhs) {
            DivResult::Exact(s) => Some(s),
            DivResult::Remainder(_) | DivResult::Impossible => None,
        }
    }
}

impl<R: Into<Size>> std::ops::Rem<R> for Size {
    type Output = Option<usize>;

    fn rem(self, rhs: R) -> Self::Output {
        match self.div_rem(rhs) {
            DivResult::Exact(_) => Some(0),
            DivResult::Remainder(r) => Some(r),
            DivResult::Impossible => None,
        }
    }
}

impl std::iter::Sum<Size> for Option<Size> {
    fn sum<I: Iterator<Item = Size>>(mut iter: I) -> Self {
        let result = iter.try_fold(Size::ZERO, |a, s| match a + s {
            Some(v) => ControlFlow::Continue(v),
            None => ControlFlow::Break(()),
        });

        match result {
            ControlFlow::Continue(v) => Some(v),
            ControlFlow::Break(()) => None,
        }
    }
}

impl std::iter::Product for Size {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Size::fixed(1), |a, s| a * s)
    }
}

impl std::ops::Index<usize> for Shape {
    type Output = Size;

    fn index(&self, axis: usize) -> &Self::Output {
        self.assert_has_axis(axis);
        &self.dims[axis]
    }
}

impl Debug for Shape {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "Shape{}", self)
    }
}

impl Debug for Size {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "Size({})", self)
    }
}

impl Display for Shape {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        fmt_shape_impl(f, &self.dims)
    }
}

impl Display for Size {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match (self.fixed_factor, self.batch_exp) {
            (a, 0) => write!(f, "{}", a),
            (1, 1) => write!(f, "B"),
            (a, 1) => write!(f, "{}B", a),
            (1, b) => write!(f, "B^{}", b),
            (a, b) => write!(f, "{}B^{}", a, b),
        }
    }
}

impl Display for ConcreteShape {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        fmt_shape_impl(f, &self.dims)
    }
}

fn fmt_shape_impl(f: &mut Formatter, dims: &[impl Display]) -> Result<(), std::fmt::Error> {
    write!(f, "(")?;
    for (i, d) in enumerate(dims) {
        if i != 0 {
            write!(f, " x ")?;
        }
        write!(f, "{d}")?;
    }
    write!(f, ")")?;
    Ok(())
}
