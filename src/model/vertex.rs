use bytemuck::{Pod, Zeroable};
use static_assertions::const_assert_eq;
use wgpu::VertexFormat;

use crate::geometry::point::{vec2, vec3, vec4};

/// Type that has a [`Vertex`] type associated with it (this might be a mesh or
/// something else).
///
/// [`Vertex`]: HasVertex::Vertex
pub trait HasVertex {
    type Vertex: HasVertexBufferLayout;
}

/// Type that has an available [`wgpu::VertexFormat`].
pub trait HasVertexFormat {
    const FORMAT: VertexFormat;

    fn format() -> VertexFormat {
        Self::FORMAT
    }
}

/// Type that has a 'static slice of [`wgpu::VertexAttribute`]s (describing the
/// layout of an vertex or instance).
pub trait HasVertexAttributes {
    const VERTEX_ATTRIBUTES: &'static [wgpu::VertexAttribute];

    fn attributes() -> &'static [wgpu::VertexAttribute] {
        Self::VERTEX_ATTRIBUTES
    }
}

/// Type that has a [`wgpu::VertexStepMode`] (vertex or instance).
pub trait HasVertexStepMode {
    const VERTEX_STEP_MODE: wgpu::VertexStepMode;

    fn step_mode() -> wgpu::VertexStepMode {
        Self::VERTEX_STEP_MODE
    }
}

/// Type that has a [`wgpu::BufferAddress`] (representing size of the type).
/// This is available for any type that implements [`Sized`], [`Pod`], and
/// [`Zeroable`].
pub trait HasArrayStride {
    const ARRAY_STRIDE: wgpu::BufferAddress;

    fn array_stride() -> wgpu::BufferAddress {
        Self::ARRAY_STRIDE
    }
}

/// Implement [`HasArrayStride`] for any type that implements [`Sized`],
/// [`Pod`], and [`Zeroable`].
impl<T> HasArrayStride for T
where
    T: Sized + Pod + Zeroable,
{
    const ARRAY_STRIDE: wgpu::BufferAddress =
        std::mem::size_of::<T>() as wgpu::BufferAddress;
}

/// Type that has a [`wgpu::VertexBufferLayout`]. It is available for any type
/// that implements [`HasVertexAttributes`], [`HasVertexStepMode`], and
/// [`HasArrayStride`].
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

/// Implement [`HasVertexBufferLayout`] for any type that implements
/// [`HasVertexAttributes`], [`HasVertexStepMode`], [`HasArrayStride`], [`Pod`],
/// and [`Zeroable`].
impl<T> HasVertexBufferLayout for T where
    T: HasVertexAttributes
        + HasVertexStepMode
        + HasArrayStride
        + Pod
        + Zeroable
{
}

impl HasVertexFormat for vec4<f32> {
    const FORMAT: VertexFormat = VertexFormat::Float32x4;
}

impl HasVertexFormat for vec3<f32> {
    const FORMAT: VertexFormat = VertexFormat::Float32x3;
}

impl HasVertexFormat for vec2<f32> {
    const FORMAT: VertexFormat = VertexFormat::Float32x2;
}

/// A 2d vertex with position, and uv coordinates.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct DefaultVertex {
    pub position: vec2<f32>,
    pub uv_coords: vec2<f32>,
}

const_assert_eq!(std::mem::size_of::<DefaultVertex>(), 16);
const_assert_eq!(std::mem::align_of::<DefaultVertex>(), 4);
const_assert_eq!(DefaultVertex::VERTEX_ATTRIBUTES.len(), 2);

impl HasVertexAttributes for DefaultVertex {
    const VERTEX_ATTRIBUTES: &'static [wgpu::VertexAttribute] = &[
        // Position
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: vec2::<f32>::FORMAT,
        },
        // UV Coords
        wgpu::VertexAttribute {
            offset: std::mem::size_of::<vec2<f32>>() as wgpu::BufferAddress,
            shader_location: 2,
            format: vec2::<f32>::FORMAT,
        },
    ];
}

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

const_assert_eq!(std::mem::size_of::<DefaultInstance>(), 32);
const_assert_eq!(std::mem::align_of::<DefaultInstance>(), 4);
const_assert_eq!(DefaultInstance::VERTEX_ATTRIBUTES.len(), 3);

impl HasVertexAttributes for DefaultInstance {
    // TODO: Derive macro for this. This can be derived from the struct
    // members and a parameter for the starting shader location. The offset of
    // each member is the sum of the size of the previous members.
    const VERTEX_ATTRIBUTES: &'static [wgpu::VertexAttribute] = &[
        // Color
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 5,
            format: vec4::<f32>::FORMAT,
        },
        // Offset X/Y
        wgpu::VertexAttribute {
            offset: std::mem::size_of::<vec4<f32>>() as wgpu::BufferAddress,
            shader_location: 6,
            format: vec2::<f32>::FORMAT,
        },
        // Offset U/V
        wgpu::VertexAttribute {
            offset: std::mem::size_of::<vec4<f32>>() as wgpu::BufferAddress
                + std::mem::size_of::<vec2<f32>>() as wgpu::BufferAddress,
            shader_location: 7,
            format: vec2::<f32>::FORMAT,
        },
    ];
}

impl HasVertexStepMode for DefaultInstance {
    const VERTEX_STEP_MODE: wgpu::VertexStepMode =
        wgpu::VertexStepMode::Instance;
}

#[cfg(test)]
mod tests {
    use wgpu::{VertexAttribute, VertexBufferLayout, VertexStepMode};

    #[test]
    fn test_colored_vertex() {
        use super::*;
        assert_eq!(
            DefaultVertex::vertex_buffer_layout(),
            VertexBufferLayout {
                array_stride: 16,
                step_mode: VertexStepMode::Vertex,
                attributes: &[
                    VertexAttribute {
                        format: vec2::<f32>::FORMAT,
                        offset: 0,
                        shader_location: 0
                    },
                    VertexAttribute {
                        format: vec2::<f32>::FORMAT,
                        offset: std::mem::size_of::<vec2<f32>>()
                            as wgpu::BufferAddress,
                        shader_location: 2
                    },
                ]
            }
        );
    }
}
