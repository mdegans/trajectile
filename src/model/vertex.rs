use std::vec;

use bytemuck::{Pod, Zeroable};
use wgpu::VertexFormat;

use crate::geometry::point::{vec2, vec3, vec4};

/// Type that has an available [`VertexFormat`].
pub trait HasVertexFormat {
    const VERTEX_FORMAT: VertexFormat;

    fn vertex_format() -> VertexFormat {
        Self::VERTEX_FORMAT
    }
}

pub trait HasVertexAttributes {
    const VERTEX_ATTRIBUTES: &'static [wgpu::VertexAttribute];

    fn attributes() -> &'static [wgpu::VertexAttribute] {
        Self::VERTEX_ATTRIBUTES
    }
}

pub trait HasVertexStepMode {
    const VERTEX_STEP_MODE: wgpu::VertexStepMode;

    fn step_mode() -> wgpu::VertexStepMode {
        Self::VERTEX_STEP_MODE
    }
}

pub trait HasArrayStride {
    const ARRAY_STRIDE: wgpu::BufferAddress;

    fn array_stride() -> wgpu::BufferAddress {
        Self::ARRAY_STRIDE
    }
}

impl<T> HasArrayStride for T
where
    T: Sized + Pod + Zeroable,
{
    const ARRAY_STRIDE: wgpu::BufferAddress =
        std::mem::size_of::<T>() as wgpu::BufferAddress;
}

pub trait HasVertexBufferLayout:
    HasVertexAttributes + HasVertexStepMode + HasArrayStride
{
    const VERTEX_BUFFER_LAYOUT: wgpu::VertexBufferLayout<'static> =
        wgpu::VertexBufferLayout {
            array_stride: Self::ARRAY_STRIDE,
            step_mode: Self::VERTEX_STEP_MODE,
            attributes: Self::VERTEX_ATTRIBUTES,
        };

    fn vertex_buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        Self::VERTEX_BUFFER_LAYOUT
    }
}

impl<T> HasVertexBufferLayout for T where
    T: HasVertexAttributes
        + HasVertexStepMode
        + HasArrayStride
        + Pod
        + Zeroable
{
}

impl HasVertexFormat for vec4<f32> {
    const VERTEX_FORMAT: VertexFormat = VertexFormat::Float32x4;
}

impl HasVertexFormat for vec3<f32> {
    const VERTEX_FORMAT: VertexFormat = VertexFormat::Float32x3;
}

impl HasVertexFormat for vec2<f32> {
    const VERTEX_FORMAT: VertexFormat = VertexFormat::Float32x2;
}

/// A vertex with position, vertex color, and texture coordinates.
///
/// # Safety
///
/// This struct is marked as `Pod` and `Zeroable` because `Vector3` and
/// `Vector2` are `Pod` and `Zeroable` and `repr(C)`, and that's in the docs and
/// the version is pinned. If that ever changes, and some weird changes are made
/// to these types, then this will need to be updated.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct DefaultVertex {
    // If this layout changes, you need to update the vertex buffer layout
    // below as well. Yes this code needs refactoring.
    pub position: vec2<f32>,
    pub uv_coords: vec2<f32>,
}

static_assertions::const_assert_eq!(std::mem::size_of::<DefaultVertex>(), 16);
static_assertions::const_assert_eq!(std::mem::align_of::<DefaultVertex>(), 4);

impl HasVertexAttributes for DefaultVertex {
    const VERTEX_ATTRIBUTES: &'static [wgpu::VertexAttribute] = &[
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: vec2::<f32>::VERTEX_FORMAT,
        },
        wgpu::VertexAttribute {
            offset: std::mem::size_of::<vec2<f32>>() as wgpu::BufferAddress,
            shader_location: 2,
            format: vec2::<f32>::VERTEX_FORMAT,
        },
    ];
}

static_assertions::const_assert_eq!(DefaultVertex::VERTEX_ATTRIBUTES.len(), 2);

impl HasVertexStepMode for DefaultVertex {
    const VERTEX_STEP_MODE: wgpu::VertexStepMode = wgpu::VertexStepMode::Vertex;
}

/// Per-instance data for a tile.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct DefaultInstance {
    /// RGBA Color of the tile.
    pub color: vec4<f32>,
    /// Offset from the center of the tile.
    pub offset_x_y: vec2<f32>,
    /// UV offset for the tile.
    pub offset_u_v: vec2<f32>,
}

static_assertions::const_assert_eq!(std::mem::size_of::<DefaultInstance>(), 32);
static_assertions::const_assert_eq!(std::mem::align_of::<DefaultInstance>(), 4);

impl HasVertexAttributes for DefaultInstance {
    const VERTEX_ATTRIBUTES: &'static [wgpu::VertexAttribute] = &[
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 5,
            format: vec4::<f32>::VERTEX_FORMAT,
        },
        wgpu::VertexAttribute {
            offset: std::mem::size_of::<vec4<f32>>() as wgpu::BufferAddress,
            shader_location: 6,
            format: vec2::<f32>::VERTEX_FORMAT,
        },
        wgpu::VertexAttribute {
            offset: std::mem::size_of::<vec4<f32>>() as wgpu::BufferAddress
                + std::mem::size_of::<vec2<f32>>() as wgpu::BufferAddress,
            shader_location: 7,
            format: vec2::<f32>::VERTEX_FORMAT,
        },
    ];
}

impl HasVertexStepMode for DefaultInstance {
    const VERTEX_STEP_MODE: wgpu::VertexStepMode =
        wgpu::VertexStepMode::Instance;
}

#[cfg(test)]
mod tests {
    use wgpu::{
        VertexAttribute, VertexBufferLayout, VertexFormat::*, VertexStepMode,
    };

    use super::*;

    #[test]
    fn test_colored_vertex() {
        use super::*;
        assert_eq!(
            DefaultVertex::vertex_buffer_layout(),
            VertexBufferLayout {
                array_stride: 32,
                step_mode: VertexStepMode::Vertex,
                attributes: &[
                    VertexAttribute {
                        format: Float32x3,
                        offset: 0,
                        shader_location: 0
                    },
                    VertexAttribute {
                        format: Float32x3,
                        offset: std::mem::size_of::<vec3<f32>>()
                            as wgpu::BufferAddress,
                        shader_location: 1
                    },
                    VertexAttribute {
                        format: Float32x2,
                        offset: std::mem::size_of::<vec3<f32>>()
                            as wgpu::BufferAddress
                            + std::mem::size_of::<vec3<f32>>()
                                as wgpu::BufferAddress,
                        shader_location: 2
                    }
                ]
            }
        );
    }
}
