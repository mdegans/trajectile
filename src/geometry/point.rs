use bytemuck::{Pod, Zeroable};
use num::Float;

use crate::{model::vertex::HasVertexFormat, object::state};

#[allow(non_camel_case_types)]
pub type vec1<T> = Point<state::Good, T, 1>;
#[allow(non_camel_case_types)]
pub type vec2<T> = Point<state::Good, T, 2>;
#[allow(non_camel_case_types)]
pub type vec3<T> = Point<state::Good, T, 3>;
#[allow(non_camel_case_types)]
pub type vec4<T> = Point<state::Good, T, 4>;

/// A simple [`Point`] type. It wraps an array and provides methods like
/// pairwise distance and dot product.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Hash, Eq)]
#[repr(transparent)]
pub struct Point<S, T, const ND: usize> {
    pub data: [T; ND],
    pub state: std::marker::PhantomData<S>,
}

// Safety: It's safer to restrict the types that can be used with Point to
// those that have a format that can be used with wgpu.
unsafe impl<T, const ND: usize> Pod for Point<state::Good, T, ND>
where
    Self: HasVertexFormat + Copy,
    [T; ND]: Pod + Zeroable,
{
}

unsafe impl<T, const ND: usize> Zeroable for Point<state::Good, T, ND>
where
    Self: HasVertexFormat + Copy,
    [T; ND]: Pod + Zeroable,
{
}

impl<S, T, const ND: usize> std::ops::Deref for Point<S, T, ND>
where
    S: state::Read,
    [T; ND]: Pod + Zeroable,
{
    type Target = [T; ND];

    /// [`Point`] implements [`Deref`] to the underlying array so it's easy to
    /// access the underlying data directly.
    ///
    /// [`Deref`]: std::ops::Deref
    /// [`DerfMut`]: std::ops::DerefMut
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T, const ND: usize> FromIterator<T> for Point<state::Initial, T, ND>
where
    [T; ND]: Pod + Zeroable,
    T: Default + Copy,
{
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut data = [T::default(); ND];
        for (i, x) in iter.into_iter().enumerate() {
            data[i] = x;
        }
        Self {
            data,
            state: std::marker::PhantomData,
        }
    }
}

impl<const ND: usize> TryFrom<[f32; ND]> for Point<state::Good, f32, ND> {
    type Error = Point<state::Bad, f32, ND>;

    /// A [`Point`] in a [`Good`] state can be created from an array of floats
    /// directly. This is a convenience method to avoid having to create a
    /// intermediary [`Point`] in the [`Initial`] state. Initial state makes
    /// sense for [`BBox`]es, but not for [`Point`]s.
    ///
    /// [`Good`]: crate::object::state::Good
    /// [`Initial`]: crate::object::state::Initial
    /// [`BBox`]: crate::geometry::b_box::BBox
    fn try_from(data: [f32; ND]) -> Result<Self, Self::Error> {
        if data.iter().all(|x| !x.is_nan() && !x.is_infinite()) {
            Ok(Point {
                data,
                state: std::marker::PhantomData,
            })
        } else {
            Err(Point {
                data,
                state: std::marker::PhantomData,
            })
        }
    }
}

impl<T, const ND: usize> TryFrom<Point<state::Initial, T, ND>>
    for Point<state::Good, T, ND>
where
    [T; ND]: Pod
        + Zeroable
        + TryInto<Point<state::Good, T, ND>, Error = Point<state::Bad, T, ND>>,
{
    type Error = Point<state::Bad, T, ND>;

    /// A [`Point`] in the [`Initial`] state can be converted into a [`Good`]
    /// [`Point`] if it is actually Good. This is a convenience method to avoid
    /// having to convert back to an array of floats and then into a [`Point`].
    ///
    /// [`Good`]: crate::object::state::Good
    /// [`Initial`]: crate::object::state::Initial
    fn try_from(
        point: Point<state::Initial, T, ND>,
    ) -> Result<Self, Self::Error> {
        point.data.try_into()
    }
}

impl<T, const ND: usize> std::fmt::Display for Point<state::Bad, T, ND>
where
    Self: std::fmt::Debug,
    T: std::fmt::Debug,
    [T; ND]: Pod + Zeroable,
{
    /// A [`Point`] in the [`Bad`] state has an error message.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} is not a Good {}.", self.data, stringify!(Point))
    }
}

impl<F, const ND: usize> Point<state::Good, F, ND>
where
    F: Float,
    [F; ND]: Pod + Zeroable,
{
    /// Euclidean distance between two [`Point`]s.
    ///
    /// The Ok variant is guaranteed to not be NaN or infinite.
    pub fn distance(self, other: Self) -> Result<F, F>
    where
        F: std::iter::Sum<F>,
    {
        let d = self.distance_unchecked(other);
        if !d.is_nan() && !d.is_infinite() {
            Ok(d)
        } else {
            Err(d)
        }
    }

    /// Euclidean distance between two [`Point`]s.
    ///
    /// The result may be NaN or infinite.
    pub fn distance_unchecked(self, other: Self) -> F
    where
        F: std::iter::Sum<F>,
    {
        self.data
            .into_iter()
            .zip(other.data.into_iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<F>()
            .sqrt()
    }

    /// Dot product between two [`Point`]s.
    ///
    /// The Ok variant is guaranteed to not be NaN or infinite.
    pub fn dot(self, other: Self) -> Result<F, F>
    where
        F: std::iter::Sum<F>,
    {
        let d = self.dot_unchecked(other);
        if !d.is_nan() && !d.is_infinite() {
            Ok(d)
        } else {
            Err(d)
        }
    }

    /// Dot product between two [`Point`]s.
    ///
    /// The result may be NaN or infinite.
    pub fn dot_unchecked(self, other: Self) -> F
    where
        F: std::iter::Sum<F>,
    {
        self.data
            .into_iter()
            .zip(other.data.into_iter())
            .map(|(a, b)| a * b)
            .sum()
    }
}

impl<S, T, const ND: usize> Into<[T; ND]> for Point<S, T, ND>
where
    S: state::Read,
    T: Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    fn into(self) -> [T; ND] {
        self.data
    }
}

impl<T, const ND: usize> From<Point<state::Bad, T, ND>>
    for Point<state::Initial, T, ND>
where
    T: Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    /// A [`Point`] in the [`Bad`] state can be converted back into an
    /// [`Initial`] [`Point`]. Care should be taken not to propagate [`Bad`]
    /// [`Point`]s, since they may contain NaN or infinite values. This is so
    /// if a number goes out of bounds, it can be fixed and converted back into
    /// a [`Good`] [`Point`].
    ///
    /// [`Bad`]: crate::object::state::Bad
    /// [`Good`]: crate::object::state::Good
    /// [`Initial`]: crate::object::state::Initial
    fn from(point: Point<state::Bad, T, ND>) -> Self {
        Point {
            data: point.data,
            state: std::marker::PhantomData,
        }
    }
}

impl<T, const ND: usize> From<Point<state::Good, T, ND>>
    for Point<state::Initial, T, ND>
where
    // this does not work, but it would be nice if it did.
    // conflicting implementations of trait `From<point::Point<_, _, _>>` for type `point::Point<_, _, _>`
    // conflicting implementation in crate `core`:
    //- impl<T> From<T> for T;rustc
    // S: state::Read,
    T: Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    /// A [`Point`] in [`Good`] state can become [`Initial`] (and writable)
    /// again.
    ///
    /// [`Good`]: crate::object::state::Good
    /// [`Initial`]: crate::object::state::Initial
    fn from(point: Point<state::Good, T, ND>) -> Self {
        Point {
            data: point.data,
            state: std::marker::PhantomData,
        }
    }
}

impl<T, const ND: usize> From<Point<state::Good, T, ND>>
    for Point<state::Bad, T, ND>
where
    T: Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    /// A [`Point`] in [`Good`] state can be marked as [`Bad`]. A [`Point`]
    /// may be marked [`Bad`] if it is a member of a [`BBox`] that is [`Bad`].
    ///
    /// [`Bad`]: crate::object::state::Bad
    /// [`BBox`]: crate::geometry::b_box::BBox
    /// [`Good`]: crate::object::state::Good
    /// [`Initial`]: crate::object::state::Initial
    fn from(point: Point<state::Good, T, ND>) -> Self {
        Point {
            data: point.data,
            state: std::marker::PhantomData,
        }
    }
}

impl<S, T, const ND: usize> IntoIterator for Point<S, T, ND>
where
    S: state::Read,
    T: Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    type Item = T;
    type IntoIter = std::array::IntoIter<T, ND>;

    /// A [`Point`] in a [`Read`] state can be converted into an iterator over
    /// `[T; ND]`.
    ///
    /// [`Read`]: crate::object::state::Read
    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter()
    }
}

/// A [`Point`] in a [`Read`] state can be indexed into by usize.
///
/// [`Readable`]: crate::object::state::Readable
impl<S, T, const ND: usize> std::ops::Index<usize> for Point<S, T, ND>
where
    S: state::Read,
    T: Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

/// A [`Point`] in a [`Readable`] and [`Writable`] [`State`] can be indexed into
/// mutably using a [usize].
///
/// [`Readable`]: crate::object::state::Readable
/// [`State`]: crate::object::state::State
/// [`Writable`]: crate::object::state::Writable
impl<S, T, const ND: usize> std::ops::IndexMut<usize> for Point<S, T, ND>
where
    S: state::Write + state::Read,
    T: Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    /// A [`Point`] is mutable by index in the [`Initial`] state.
    ///
    /// [`Initial`]: crate::object::state::Initial
    fn index_mut(&mut self, index: usize) -> &mut T {
        &mut self.data[index]
    }
}

// Error is implemented for the Bad state where T has Debug, Pod, and Zeroable.
impl<T, const ND: usize> std::error::Error for Point<state::Bad, T, ND>
where
    T: std::fmt::Debug + Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
}

impl From<[u8; 2]> for vec2<u8> {
    fn from(data: [u8; 2]) -> Self {
        Self {
            data,
            state: std::marker::PhantomData,
        }
    }
}

impl From<[u8; 4]> for vec4<u8> {
    fn from(data: [u8; 4]) -> Self {
        Self {
            data,
            state: std::marker::PhantomData,
        }
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for vec4<f32>
where
    [f32; 4]: serde::Serialize + Pod + Zeroable,
{
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        self.data.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for vec2<f32>
where
    [f32; 2]: serde::Serialize + Pod + Zeroable,
{
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        self.data.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for vec4<u8>
where
    [u8; 4]: serde::Serialize + Pod + Zeroable,
{
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        self.data.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for vec2<u8> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        self.data.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for vec4<f32>
where
    [f32; 4]: serde::Deserialize<'de> + Pod + Zeroable,
{
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Self, D::Error> {
        let data: [f32; 4] = serde::Deserialize::deserialize(deserializer)?;
        Ok(Point::try_from(data).map_err(serde::de::Error::custom)?)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for vec2<f32>
where
    [f32; 2]: serde::Deserialize<'de> + Pod + Zeroable,
{
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Self, D::Error> {
        let data: [f32; 2] = serde::Deserialize::deserialize(deserializer)?;
        Ok(Point::try_from(data).map_err(serde::de::Error::custom)?)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for vec4<u8>
where
    [u8; 4]: serde::Deserialize<'de> + Pod + Zeroable,
{
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Self, D::Error> {
        let data: [u8; 4] = serde::Deserialize::deserialize(deserializer)?;
        Ok(Point::try_from(data).map_err(serde::de::Error::custom)?)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for vec2<u8> {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Self, D::Error> {
        let data: [u8; 2] = serde::Deserialize::deserialize(deserializer)?;
        Ok(Self::from(data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_point_example() {
        // A point in the Initial state can be created from an iterator.
        let mut initial = Point::from_iter([1.0, 2.0, 3.0]);

        // A point in the Initial state can be written to.
        initial[0] = 4.0;
        initial[1] = 5.0;
        initial[2] = 6.0;

        // A point in the Initial state can be read.
        assert_eq!(initial[0], 4.0);
        assert_eq!(initial[1], 5.0);
        assert_eq!(initial[2], 6.0);

        // The inner array is also Deref'd, so this works too.
        assert_eq!(initial.get(3), None);

        // A Good, immutable point can be created from the initial point.
        let mut good = Point::try_from(initial).unwrap();
        debug_assert!(good[0] == 4.0);
        debug_assert!(good[1] == 5.0);
        debug_assert!(good[2] == 6.0);

        // As well as directly from an array for convenience.
        good = [1.0, 2.0, 3.0].try_into().unwrap();
        debug_assert!(good[0] == 1.0);
        debug_assert!(good[1] == 2.0);
        debug_assert!(good[2] == 3.0);

        // Only Good points can be assigned to Good points, because they're
        // actually different types.
        good = Point::try_from([1.0, 2.0, 3.0]).unwrap();

        // Indexing still works.
        assert_eq!(good[0], 1.0);
        assert_eq!(good[1], 2.0);
        assert_eq!(good[2], 3.0);
        assert_eq!(good.get(3), None);

        // But attempting to mutate a Good point will not compile.
        // Good[2] = 3.0;

        // Good can once again become mutable by transitioning back into
        // Initial.
        initial = good.into();
        initial[2] = 4.0;
        good = initial.try_into().unwrap();
        assert_eq!(good[2], 4.0);

        // Type annotations are not necessary, but may be required in some
        // cases. In these cases, `vec2`, `vec3`, and `vec4` can be used for
        // brevity. They are aliases for a point in the Good state.
        let mut good: vec3<f32> = [1.0, 2.0, 3.0].try_into().unwrap();
        assert_eq!(good[0], 1.0);
        assert_eq!(good[1], 2.0);
        assert_eq!(good[2], 3.0);

        // Validation failure creates a Bad point which implements Error.
        let mut bad = Point::try_from([1.0, 2.0, f32::NAN]).unwrap_err();
        assert_eq!(format!("{}", bad), "[1.0, 2.0, NaN] is not a Good Point.");
        bad = Point::try_from([1.0, 2.0, f32::INFINITY]).unwrap_err();
        assert_eq!(format!("{}", bad), "[1.0, 2.0, inf] is not a Good Point.");

        // The bad point can be converted back into an initial point. In the Bad
        // state, the point is immutable and cannot be read, (other than through
        // the Debug implementation). This way Inf and NaN cannot propagate
        // accidentally and must be handled explicitly.
        //
        // Warning: In this state, the NaN and Inf values are preserved for
        // debugging purposes and should probably be fixed before doing any
        // calculations with the point. This way NaN and Inf can be used to
        // descriminate between different kinds of errors. If it was set to
        // some constant value, it would be impossible to tell the difference
        // between NaN, Inf, and a valid constant value.
        initial = bad.try_into().unwrap();
        initial[2] = 3.0;

        good = initial.try_into().unwrap();
        assert_eq!(good[0], 1.0);
        assert_eq!(good[1], 2.0);
        assert_eq!(good[2], 3.0);
        assert_eq!(good.get(3), None);

        // And test that the error type, which wraps the argument, is correct.

        // In the initial state, the point is mutable.
        initial[2] = 3.0;
        assert_eq!(initial[2], 3.0);

        // We have fixed the point, so it can be converted to a Good point.
        good = initial.try_into().unwrap();
        assert_eq!(good[0], 1.0);
        assert_eq!(good[1], 2.0);
        assert_eq!(good[2], 3.0);

        // Test with an inGood point due to infinity.
        match Point::try_from([1.0, 2.0, f32::INFINITY]) {
            Ok(_) => panic!("Infinity should not be Good."),
            Err(_) => {}
        };
    }
}
