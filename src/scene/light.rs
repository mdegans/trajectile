use crate::{
    geometry::point::Point,
    object::{state, Object},
};

pub type Position = Point<state::Good, f32, 3>;
pub type RGBA = Point<state::Good, u8, 4>;
pub type Light = Object<state::Good, f32, LightData>;

/// A [`Light`].
pub struct LightData {
    /// The position of the light.
    position: Position,
    /// The color of the light.
    color: RGBA,
}
