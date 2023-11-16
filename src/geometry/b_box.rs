use std::ops::Sub;

use bytemuck::{Pod, Zeroable};
use num::{Float, NumCast};

use crate::{
    geometry::point::Point,
    object::state::{self},
};

use super::point::vec2;

/// A [`BBox`] consists of a minimum and maximum [`Point`]. It is [`Pod`] and
/// [`Zeroable`] in the [`Good`] [`State`] only.
///
/// Class invariants in the [`Good`] [`State`]:
/// - `min < max` (zero-sized [`BBox`]es are not allowed)
/// - `min` and `max` are in a [`Good`] [`State`] (no NaNs or Infinities)
///
/// [`Good`]: crate::object::state::Good
/// [`State`]: crate::object::state::State
// FIXME(mdegans): A BBox is zeroable in the Good state, but a class invariant
// is that we can't have zero-sized BBoxes. Either we have to remove the
// invariant or rethink how we provide a slice of BBoxes to the GPU. Ideally
// we would want Zeroable for the initial state, but that's not possible.
#[derive(Clone, Copy, Debug, Hash, PartialEq, PartialOrd)]
#[repr(C)]
pub struct BBox<S, T, const ND: usize>
where
    S: state::State,
    T: Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    pub(crate) min: Point<S, T, ND>,
    pub(crate) max: Point<S, T, ND>,
}

impl<S, T, const ND: usize> state::HasState for BBox<S, T, ND>
where
    S: state::State,
    T: Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    type State = S;
}

type BBf32x2<S> = BBox<S, f32, 2>;
type BBf32x3<S> = BBox<S, f32, 3>;
type BBf32x4<S> = BBox<S, f32, 4>;

type BBu8x2<S> = BBox<S, u8, 2>;
// x3 does not exist for u8 in wgsl. it is unsupported.
type BBu8x4<S> = BBox<S, u8, 4>;

// Safety: this is actually safer than implementing it for the whole struct
// since we can constrain Pod and Zeroable to boxes in the Good state, making
// it impossible to copy inGood data to the GPU, for example.
unsafe impl Pod for BBf32x2<state::Good> {}
unsafe impl Zeroable for BBf32x2<state::Good> {}
unsafe impl Pod for BBf32x3<state::Good> {}
unsafe impl Zeroable for BBf32x3<state::Good> {}
unsafe impl Pod for BBf32x4<state::Good> {}
unsafe impl Zeroable for BBf32x4<state::Good> {}

unsafe impl Pod for BBu8x2<state::Good> {}
unsafe impl Zeroable for BBu8x2<state::Good> {}
unsafe impl Pod for BBu8x4<state::Good> {}
unsafe impl Zeroable for BBu8x4<state::Good> {}

impl<T, const ND: usize> BBox<state::Inexistent, T, ND>
where
    T: Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    /// Create a [`BBox`] from two [`Point`]s in the [`Good`] state.
    ///
    /// [`Good`]: crate::object::state::Good
    pub fn from_min_max(
        min: Point<state::Good, T, ND>,
        max: Point<state::Good, T, ND>,
    ) -> Result<BBox<state::Good, T, ND>, BBox<state::Bad, T, ND>>
    where
        T: std::cmp::PartialOrd,
    {
        // `<` because we do not want to allow zero-sized BBoxes.
        if min.iter().zip(max.iter()).all(|(min, max)| min < max) {
            // All elements of min are <= max and the points are in a `Good`
            // state, so we can move them into the BBox.
            Ok(BBox { min, max })
        } else {
            Err(BBox {
                min: min.into(),
                max: max.into(),
            })
        }
    }
}

impl<F> BBox<state::Inexistent, F, 2>
where
    F: Pod + Zeroable + Float + std::fmt::Debug,
    [F; 2]: Pod + Zeroable,
{
    /// Create a new square [`BBox`] from the length of a side.
    ///
    /// The min of the [`BBox`] is always `[0, 0]`. The max is always positive.
    pub fn square(
        length: F,
        inset: F,
    ) -> Result<BBox<state::Good, F, 2>, BBox<state::Bad, F, 2>>
    where
        vec2<F>: TryFrom<[F; 2], Error = Point<state::Bad, F, 2>>,
    {
        let min =
            vec2::try_from([F::zero() + inset, F::zero() + inset]).unwrap();
        let max = vec2::try_from([length - inset, length - inset]).map_err(
            |max| BBox {
                min: min.into(),
                max: max.into(),
            },
        )?;

        BBox::from_min_max(min, max)
    }
}

// Implementation for when the BBox is in a [`Read`]able state.
impl<S, T, const ND: usize> BBox<S, T, ND>
where
    S: state::Read,
    T: Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    /// A [`BBox`] contains a [`point`] if all of the point's coordinates are
    /// between the box's min and max coordinates.
    pub fn contains(&self, point: &Point<state::Good, T, ND>) -> bool
    where
        T: std::cmp::PartialOrd,
    {
        point
            .iter()
            .zip(self.min.iter().zip(self.max.iter()))
            .all(|(elem, (min, max))| elem >= min && elem <= max)
    }

    /// A [`BBox`] overlaps another [`BBox`] if any of the box's min and max
    /// coordinates overlap.
    pub fn overlaps(&self, other: &Self) -> bool
    where
        T: std::cmp::PartialOrd,
    {
        self.min
            .iter()
            .zip(self.max.iter().zip(other.min.iter().zip(other.max.iter())))
            .any(|(min, (max, (other_min, other_max)))| {
                (min <= other_max && max >= other_min)
                    || (other_min <= max && other_max >= min)
            })
    }

    /// The center [`Point`] of the [`BBox`].
    pub fn center(&self) -> Point<state::Good, T, ND>
    where
        Point<state::Good, T, ND>: TryFrom<Point<state::Initial, T, ND>>,
        T: std::ops::Div<Output = T>
            + std::ops::Add<Output = T>
            + Copy
            + Default
            + num::One,
    {
        match self
            .min
            .iter()
            .zip(self.max.iter())
            .map(|(min, max)| (*max + *min) / (T::one() + T::one()))
            .collect::<Point<state::Initial, T, ND>>()
            .try_into()
        {
            Ok(center) => center,
            Err(_) => {
                // It shouldn't be possible for a point in between two Good
                // points to be inGood, so this *should* never panic.
                panic!("Incorrect assumption about the center of a bbox.")
            }
        }
    }
}

impl<S, T> BBox<S, T, 2>
where
    S: state::Read,
    T: Pod + Zeroable,
    [T; 2]: Pod + Zeroable,
{
    /// The left-most coordinate of a [`BBox`].
    pub fn left(&self) -> T {
        self.min[0]
    }
    /// The right-most coordinate of a [`BBox`].
    pub fn right(&self) -> T {
        self.max[0]
    }
    /// The top-most coordinate of a [`BBox`].
    pub fn top(&self) -> T {
        self.min[1]
    }
    /// The bottom-most coordinate of a [`BBox`].
    pub fn bottom(&self) -> T {
        self.max[1]
    }

    /// The width of a two-dimensional [`BBox`].
    pub fn width(&self) -> T
    where
        T: Sub<Output = T>,
    {
        self.max[0] - self.min[0]
    }

    /// The height of a two-dimensional [`BBox`].
    pub fn height(&self) -> T
    where
        T: Sub<Output = T>,
    {
        self.max[1] - self.min[1]
    }
}

/// Iterate a grid of infinite [`BBox`]es. Zip this with something. Good 'til
/// 65k elements.
pub(crate) struct GridIter<S, F>
where
    S: state::Read,
    F: Pod + Zeroable + Float,
    [F; 2]: Pod + Zeroable,
{
    edge_length: F,
    border: F,
    n_cols: u8,
    bounds: BBox<state::Good, F, 2>,
    i: u16,
    state: std::marker::PhantomData<S>,
}

impl<S, F> GridIter<S, F>
where
    S: state::Read,
    F: Pod + Zeroable + Float,
    [F; 2]: Pod + Zeroable,
    BBox<state::Good, F, 2>: From<BBox<S, F, 2>>,
{
    fn new(
        bounds: BBox<state::Good, F, 2>,
        edge_length: F,
        start: u16,
    ) -> Option<GridIter<state::Good, F>>
    where
        F: Float,
    {
        // The edge_length of a square tile.
        let edge_length = edge_length.abs();
        if edge_length == F::zero()
            || edge_length > bounds.width()
            || edge_length.is_nan()
            || edge_length.is_infinite()
        {
            return None;
        }

        let n_cols: u32 = NumCast::from(bounds.width() / edge_length).unwrap();
        let n_cols: u8 = n_cols.try_into().unwrap();

        // The border in between each tile is the remainder of the division
        // divided by the number of borders, which is the number of columns + 1
        // (because there is an extra border on one side).
        //
        // This is used to center the grid within the bounds.
        let border = (bounds.width() % edge_length)
            / (NumCast::from(n_cols + 1).unwrap());

        Some(GridIter {
            edge_length,
            border,
            bounds,
            n_cols,
            i: start,
            state: std::marker::PhantomData,
        })
    }
}

impl Iterator for GridIter<state::Good, f32> {
    type Item = BBox<state::Good, f32, 2>;

    fn next(&mut self) -> Option<Self::Item> {
        let row = (self.i / self.n_cols as u16) as f32;
        let col = (self.i % self.n_cols as u16) as f32;

        let x = self.bounds.min[0]
            + (col * (self.edge_length + self.border) + self.border)
            + self.bounds.width() / 2.0;
        let y = self.bounds.min[1]
            - (row * (self.edge_length + self.border) + self.border)
            + self.bounds.height() / 2.0;

        self.i += 1;

        Some(
            // We want to panic if any of these conversions fail, since it
            // means we've made an incorrect assumption about the grid. If
            // somehow we reach infinity, this will panic.
            BBox::from_min_max(
                [x, y].try_into().unwrap(),
                [x + self.edge_length, y + self.edge_length]
                    .try_into()
                    .unwrap(),
            )
            .unwrap(),
        )
    }
}

impl BBox<state::Good, f32, 2> {
    pub(crate) fn grid(
        &self,
        edge_length: f32,
        start: u16,
    ) -> GridIter<state::Good, f32> {
        GridIter::new(*self, edge_length, start).unwrap()
    }
}

impl Default for BBox<state::Good, f32, 2> {
    fn default() -> Self {
        Self {
            min: Point::try_from([0.0, 0.0]).unwrap(),
            max: Point::try_from([1.0, 1.0]).unwrap(),
        }
    }
}

impl<T, const ND: usize> core::fmt::Display for BBox<state::Bad, T, ND>
where
    T: core::fmt::Debug + Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Invalid BBox: BBox<state::Bad, {}, 2>(min: {}, max: {})",
            std::any::type_name::<T>(),
            self.min,
            self.max
        )
    }
}

impl<T, const ND: usize> std::error::Error for BBox<state::Bad, T, ND>
where
    T: core::fmt::Debug + Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
}

#[cfg(feature = "serde")]
impl serde::Serialize for BBox<state::Good, u8, 2> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        (self.min, self.max).serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for BBox<state::Good, u8, 2> {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Self, D::Error> {
        let (min, max) = serde::Deserialize::deserialize(deserializer)?;
        Ok(BBox::from_min_max(min, max).map_err(serde::de::Error::custom)?)
    }
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;

    use super::*;

    #[test]
    fn test_bbox() {
        // A Good BBox can be created from a min and max Good Point. In
        // addition to the points themselves being Good, the class invariant
        // that min <= max is upheld for a BBox to be Good.
        let bbox = BBox::from_min_max(
            Point::try_from([0.0, 0.0, 0.0]).unwrap(),
            Point::try_from([1.0, 2.0, 3.0]).unwrap(),
        )
        .unwrap();

        // The center of the BBox is the average of the min and max, regardless
        // of the number of dimensions.
        let center = bbox.center();
        let expected_center = Point::try_from([0.5, 1.0, 1.5]).unwrap();
        assert_eq!(center, expected_center);

        // A BBox contains a point if all of the point's coordinates are between
        // the box's min and max coordinates.
        assert!(bbox.contains(&center));
        assert!(bbox.contains(&bbox.min));
        assert!(bbox.contains(&bbox.max));
        assert!(!bbox.contains(&Point::try_from([0.0, 1.0, 4.0]).unwrap()));

        // A BBox overlaps another BBox if any of the box's min and max
        // coordinates overlap.
        assert!(bbox.overlaps(&bbox));
        assert!(bbox.overlaps(
            &BBox::from_min_max(
                Point::try_from([-1.0, 1.0, 1.5]).unwrap(),
                Point::try_from([1.5, 2.0, 3.0]).unwrap(),
            )
            .unwrap()
        ));
    }

    #[test]
    fn test_grid() {
        const BOUNDS: BBf32x2<state::Good> = BBf32x2 {
            min: Point {
                data: [-1.0, -1.0],
                state: PhantomData,
            },
            max: Point {
                data: [1.0, 1.0],
                state: PhantomData,
            },
        };

        const EDGE_LEN: f32 = 0.5;

        let mut grid = BOUNDS.grid(EDGE_LEN, 0);

        assert_eq!(
            grid.next(),
            Some(
                BBox::from_min_max(
                    Point::try_from([-1.0, -1.0]).unwrap(),
                    Point::try_from([-0.5, -0.5]).unwrap(),
                )
                .unwrap()
            )
        );

        assert_eq!(
            grid.next(),
            Some(
                BBox::from_min_max(
                    Point::try_from([-0.5, -1.0]).unwrap(),
                    Point::try_from([0.0, -0.5]).unwrap(),
                )
                .unwrap()
            )
        );

        assert_eq!(
            grid.next(),
            Some(
                BBox::from_min_max(
                    Point::try_from([0.0, -1.0]).unwrap(),
                    Point::try_from([0.5, -0.5]).unwrap(),
                )
                .unwrap()
            )
        );

        assert_eq!(
            grid.next(),
            Some(
                BBox::from_min_max(
                    Point::try_from([0.5, -1.0]).unwrap(),
                    Point::try_from([1.0, -0.5]).unwrap(),
                )
                .unwrap()
            )
        );

        assert_eq!(
            grid.next(),
            Some(
                BBox::from_min_max(
                    Point::try_from([-1.0, -0.5]).unwrap(),
                    Point::try_from([-0.5, 0.0]).unwrap(),
                )
                .unwrap()
            )
        );

        assert_eq!(
            grid.next(),
            Some(
                BBox::from_min_max(
                    Point::try_from([-0.5, -0.5]).unwrap(),
                    Point::try_from([0.0, 0.0]).unwrap(),
                )
                .unwrap()
            )
        );

        assert_eq!(
            grid.next(),
            Some(
                BBox::from_min_max(
                    Point::try_from([0.0, -0.5]).unwrap(),
                    Point::try_from([0.5, 0.0]).unwrap(),
                )
                .unwrap()
            )
        );

        assert_eq!(
            grid.next(),
            Some(
                BBox::from_min_max(
                    Point::try_from([0.5, -0.5]).unwrap(),
                    Point::try_from([1.0, 0.0]).unwrap(),
                )
                .unwrap()
            )
        );

        assert_eq!(
            grid.next(),
            Some(
                BBox::from_min_max(
                    Point::try_from([-1.0, 0.0]).unwrap(),
                    Point::try_from([-0.5, 0.5]).unwrap(),
                )
                .unwrap()
            )
        );
    }
}
