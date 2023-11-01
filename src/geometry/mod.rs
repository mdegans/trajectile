//! Simple geometry module (point, box, etc.)
//!
//! The abstractions are all Pod and Zeroable, so they can be used in shaders
//! directly. Having a single source of truth is the idea here.
//!
//! `cgmath` types are not Pod and Zeroable, so they can't be used in shaders
//! directly without either unsafe code or a copy. This module provides an
//! alternative representation that is Pod and Zeroable.
pub mod b_box;
pub mod point;

pub use b_box::BBox;
pub use point::Point;
