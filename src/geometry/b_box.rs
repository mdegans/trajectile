use bytemuck::{Pod, Zeroable};
use num::Float;

use crate::{
    geometry::point::Point,
    object::state::{self},
};

/// A [`BBox`] consists of a minimum and maximum [`Point`]. It is [`Pod`] and
/// [`Zeroable`] in the [`Good`] [`State`] only.
///
/// [`Good`]: crate::object::state::Good
/// [`State`]: crate::object::state::State
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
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
        if min.iter().zip(max.iter()).all(|(min, max)| min <= max) {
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

impl<T, const ND: usize> BBox<state::Good, T, ND>
where
    T: Pod + Zeroable,
    [T; ND]: Pod + Zeroable,
{
    /// A [`BBox`] contains a point if all of the point's coordinates are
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

impl<F> BBox<state::Good, F, 2>
where
    F: Pod + Zeroable + Float,
    [F; 2]: Pod + Zeroable,
{
    /// The width of a two-dimensional [`BBox`].
    pub fn width(&self) -> F {
        self.max[0] - self.min[0]
    }

    /// The height of a two-dimensional [`BBox`].
    pub fn height(&self) -> F {
        self.max[1] - self.min[1]
    }

    /// Create a new square [`BBox`] from the length of a side.
    ///
    /// The min of the [`BBox`] is always `[0, 0]`. The max is always positive.
    pub fn square(
        length: F,
    ) -> Result<BBox<state::Good, F, 2>, BBox<state::Bad, F, 2>> {
        let length = length.abs();
        let min =
            Point::try_from([F::zero(), F::zero()]).map_err(|min| BBox {
                min,
                max: Point {
                    data: [length, length],
                    state: std::marker::PhantomData::<state::Bad>,
                },
            })?;
        let max = Point::try_from([length, length]).map_err(|max| BBox {
            min: min.into(),
            max,
        })?;

        BBox::from_min_max(min, max)
    }

    /// Create a grid of square [`BBox`]es from `N` number of [`BBox`]es and a
    /// `length` of a side. [`None`] is returned if the length is zero, NaN, or
    /// Inf.
    ///
    /// returns (n_cols, offsets)
    ///
    /// # Panics
    /// * If the row or column count is greater than `u16::MAX`.
    pub fn try_layout_grid_positions<const N: usize>(
        &self,
        length: F,
        scroll_offset: F,
        aspect_ratio: F,
    ) -> Option<[Point<state::Good, F, 2>; N]>
    where
        F: From<u16>,
        F: std::fmt::Debug,
        F: std::cmp::PartialOrd,
    {
        let length = length.abs();
        if length == F::zero() || length.is_nan() || length.is_infinite() {
            return None;
        }

        // Only Good Points can be assigned to this array.
        let mut points = [Point {
            data: [F::zero(), F::zero()],
            state: std::marker::PhantomData::<state::Good>,
        }; N];

        // Length is non-zero, so division by zero is impossible. It is also
        // always positive, so the cast to u16 can't fail.
        let cols: usize = num::NumCast::from(self.width() / length).unwrap();

        // The remainder of the division we'll chop up evenly between the rows.
        let border = (self.width() % length)
            / (<F as num::NumCast>::from(cols).unwrap() + F::one());

        for (i, col) in (0..N).zip((0..cols).cycle()) {
            let row = F::try_from(u16::try_from(i / cols).unwrap()).unwrap();
            let col = F::try_from(u16::try_from(col).unwrap()).unwrap();

            let x = col * (length + border) + border;
            let y = row * (length + border) + border;

            points[i] = [x, (-y + scroll_offset) * aspect_ratio]
                .try_into()
                .ok()
                .unwrap();
        }

        Some(points)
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

#[cfg(test)]
mod tests {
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
    fn test_layout_positions() {
        let layout_box = BBox::from_min_max(
            Point::try_from([0.0, 0.0]).unwrap(),
            Point::try_from([5.0, 5.0]).unwrap(),
        )
        .unwrap();

        let length = 1.0;

        let positions = layout_box
            .try_layout_grid_positions::<12>(length, 0.0, 1.0)
            .unwrap();

        assert_eq!(positions[0], Point::try_from([0.0, 0.0]).unwrap());
        assert_eq!(positions[1], Point::try_from([1.0, 0.0]).unwrap());
        assert_eq!(positions[2], Point::try_from([2.0, 0.0]).unwrap());
        assert_eq!(positions[3], Point::try_from([3.0, 0.0]).unwrap());
        assert_eq!(positions[4], Point::try_from([4.0, 0.0]).unwrap());
        assert_eq!(positions[5], Point::try_from([0.0, 1.0]).unwrap());
        assert_eq!(positions[6], Point::try_from([1.0, 1.0]).unwrap());
        assert_eq!(positions[7], Point::try_from([2.0, 1.0]).unwrap());
        assert_eq!(positions[8], Point::try_from([3.0, 1.0]).unwrap());
        assert_eq!(positions[9], Point::try_from([4.0, 1.0]).unwrap());
        assert_eq!(positions[10], Point::try_from([0.0, 2.0]).unwrap());
        assert_eq!(positions[11], Point::try_from([1.0, 2.0]).unwrap());

        let layout_box = BBox::from_min_max(
            Point::try_from([0.0, 0.0]).unwrap(),
            Point::try_from([1.0, 1.0]).unwrap(),
        )
        .unwrap();

        let length = 0.5;

        let positions = layout_box
            .try_layout_grid_positions::<5>(length, 0.0, 1.0)
            .unwrap();

        assert_eq!(positions[0], Point::try_from([0.0, 0.0]).unwrap());
        assert_eq!(positions[1], Point::try_from([0.5, 0.0]).unwrap());
        assert_eq!(positions[2], Point::try_from([0.0, 0.5]).unwrap());
        assert_eq!(positions[3], Point::try_from([0.5, 0.5]).unwrap());
        assert_eq!(positions[4], Point::try_from([0.0, 1.0]).unwrap());

        let positions = layout_box
            .try_layout_grid_positions::<6>(0.3, 0.0, 1.0)
            .unwrap();

        // FIXME: These tests may fail on some platforms due to floating point
        // precision issues. The positions are correct, but we need another
        // macro to compare floats with a tolerance.

        // Three tiles of 0.3 width each.
        // (0.3 * 3) = 0.9

        // The box is 1.0 wide leaving 0.1 of space.
        // 1.0 - 0.9 = 0.1

        // There are four spaces between the three tiles, so each space is 0.25.
        // 0.1 / 4 = 0.25
        assert_eq!(
            positions[0],
            Point::try_from([0.02500000000000001, 0.02500000000000001])
                .unwrap()
        );
        // 0.3 + 0.025 = 0.325
        assert_eq!(
            positions[1],
            Point::try_from([0.325, 0.02500000000000001]).unwrap()
        );
        // 0.3 + 0.025 + 0.3 = 0.625
        assert_eq!(
            positions[2],
            Point::try_from([0.625, 0.02500000000000001]).unwrap()
        );
    }
}
