use wgpu::{util::DeviceExt, Device, IndexFormat};

use crate::{
    model::vertex::{DefaultVertex, HasVertexBufferLayout},
    object::state,
};

use super::{material::Material, Model, ModelData};

pub type IndexU16 = u16;

/// A type that has an available [`IndexFormat`]. Other types just aren't
/// implemented intentionally to constrain the types that can be used as
/// indices to the set of those that are supported by wgpu.
pub trait HasIndexFormat {
    const INDEX_FORMAT: IndexFormat;

    /// Get the index format.
    // &self is for readability, so we can do `self.plane.index_format()`
    // and not `Mesh::<'static, 'static, ColoredVertex, u16>::INDEX_FORMAT`.
    fn index_format(&self) -> IndexFormat {
        Self::INDEX_FORMAT
    }
}

/// A [`MeshStruct`] is a collection of vertices and indices.
// I think it might be just as good to take ownership of these, and the lifetime
// could still be 'static. I'm not sure if it's worth it to have `'v, 'i` all
// over the place when <V, I> is just as good. Also references to unowned data
// makes it harder to reason about the lifetime of the data. There has to be a
// Vec or something that owns the data somewher else and then needs to outlive
// what should just be two vectors. Having some data as static is nice for a
// few reasons, but I don't think it's worth it here. - mdegans
// TODO(mdegans): rework ownership of mesh data. It belongs together. To have it
// separate is just a pain. In fact it's become critical.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct Mesh<'v, 'i, V, I> {
    pub label: Option<&'static str>,
    pub vertices: &'v [V],
    pub indices: &'i [I],
}

impl<'v, 'i, V, I> Mesh<'v, 'i, V, I> {
    pub const fn new(
        label: Option<&'static str>,
        vertices: &'v [V],
        indices: &'i [I],
    ) -> Self {
        Self {
            label,
            vertices,
            indices,
        }
    }

    /// Convert a [`Mesh`] into a [`Model`] in the [`Good`] state. The
    /// [`DefaultMaterial`] will be used.
    ///
    /// [`DefaultMaterial`]: crate::model::material::DefaultMaterial
    /// [`Good`]: crate::object::state::Initial
    pub fn to_model(self) -> Model<'v, 'i, state::Good, V, I> {
        let data: ModelData<'v, 'i, V, I> = self.into();
        data.into()
    }

    /// Convert a [`Mesh`] and [`Material`] into a [`Model`] in the [`Good`]
    /// state.
    ///
    /// [`Good`]: crate::object::state::Initial
    pub fn to_model_with_material(
        self,
        material: Box<dyn Material>,
    ) -> Model<'v, 'i, state::Good, V, I> {
        let data: ModelData<'v, 'i, V, I> = (self, material).into();
        data.into()
    }
}

impl<'v, 'i, V> Mesh<'v, 'i, V, IndexU16>
where
    V: HasVertexBufferLayout,
{
    /// Upload the vertex buffer to [`Device`].
    fn init_vertex_buffer(&self, device: &Device) -> wgpu::Buffer
    where
        V: bytemuck::Pod,
    {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: match self.label {
                Some(label) => Some(label),
                None => Some(concat!(stringify!(Mesh), " vertices.")),
            },
            contents: bytemuck::cast_slice(&self.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        })
    }

    /// Upload the index buffer to [`Device`].
    fn init_index_buffer(&self, device: &Device) -> wgpu::Buffer {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: match self.label {
                Some(label) => Some(label),
                None => Some(concat!(stringify!(Mesh), " indices.")),
            },
            contents: bytemuck::cast_slice(&self.indices),
            usage: wgpu::BufferUsages::INDEX,
        })
    }

    /// Upload to a [`Device`] and return a [`GpuMesh`] handle.
    pub fn to_gpu(&self, device: &Device) -> GpuMesh<IndexU16>
    where
        V: bytemuck::Pod,
    {
        GpuMesh {
            vertex_buffer: self.init_vertex_buffer(device),
            index_buffer: self.init_index_buffer(device),
            n_indices: self.indices.len().try_into().unwrap(),
            n_vertices: self.vertices.len().try_into().unwrap(),
        }
    }
}

impl HasIndexFormat for u16 {
    const INDEX_FORMAT: IndexFormat = IndexFormat::Uint16;
}

impl HasIndexFormat for u32 {
    const INDEX_FORMAT: IndexFormat = IndexFormat::Uint32;
}

impl<T, I> HasIndexFormat for Mesh<'_, '_, T, I>
where
    I: HasIndexFormat,
{
    const INDEX_FORMAT: IndexFormat = I::INDEX_FORMAT;
}

/// A [`GpuMesh`] is handle to a [`Mesh`] that has been uploaded to the GPU.
pub struct GpuMesh<I> {
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub n_indices: I,
    pub n_vertices: I,
}

impl<I> HasIndexFormat for GpuMesh<I>
where
    I: HasIndexFormat,
{
    const INDEX_FORMAT: IndexFormat = I::INDEX_FORMAT;
}

pub mod primitives {
    use crate::{
        geometry::point::{vec2, vec3},
        object::state,
    };

    use super::{DefaultVertex, IndexU16, Mesh};

    /// A 1x1 plane with a white color. It's top-left corner is at (0.0, 0.0).
    pub const TILE_1X1_BLACK: &Mesh<'static, 'static, DefaultVertex, IndexU16> =
        &Mesh::new(
            Some("Plane"),
            &[
                // The first vertex should start at the top left at 0.0.
                // We'll scale around that so the top left corner can be aligned
                // with the top left corner of the tile.
                DefaultVertex {
                    position: vec3 {
                        data: [0.05, -0.05, 0.0],
                        // TODO: fallible(?) const constructor.
                        state: std::marker::PhantomData::<state::Good>,
                    },
                    color: vec3 {
                        data: [0.0, 0.0, 0.0],
                        state: std::marker::PhantomData::<state::Good>,
                    },
                    uv_coords: vec2 {
                        data: [0.0, 0.0],
                        state: std::marker::PhantomData::<state::Good>,
                    },
                },
                // Second, counter clockwise. Is the bottom left corner. It
                // should be -1.0 on the y from the first vertex.
                DefaultVertex {
                    position: vec3 {
                        data: [0.05, -0.95, 0.0],
                        state: std::marker::PhantomData::<state::Good>,
                    },
                    color: vec3 {
                        data: [0.0, 0.0, 0.0],
                        state: std::marker::PhantomData::<state::Good>,
                    },
                    uv_coords: vec2 {
                        data: [1.0 / 16.0, 0.0],
                        state: std::marker::PhantomData::<state::Good>,
                    },
                },
                // Third is the bottom right corner. It should be all the way
                // to the right (1.0) and all the way down (-1.0).
                DefaultVertex {
                    position: vec3 {
                        data: [0.95, -0.95, 0.0],
                        state: std::marker::PhantomData::<state::Good>,
                    },
                    color: vec3 {
                        data: [0.0, 0.0, 0.0],
                        state: std::marker::PhantomData::<state::Good>,
                    },
                    uv_coords: vec2 {
                        data: [1.0 / 16.0, 1.0 / 16.0],
                        state: std::marker::PhantomData::<state::Good>,
                    },
                },
                // Fourth is the top right corner. It should be all the way to
                // the right (1.0) and all the back to the first's x (0.0).
                DefaultVertex {
                    position: vec3 {
                        data: [0.95, -0.05, 0.0],
                        state: std::marker::PhantomData::<state::Good>,
                    },
                    color: vec3 {
                        data: [0.0, 0.0, 0.0],
                        state: std::marker::PhantomData::<state::Good>,
                    },
                    uv_coords: vec2 {
                        data: [1.0 / 16.0, 0.0],
                        state: std::marker::PhantomData::<state::Good>,
                    },
                },
            ],
            &[0, 1, 2, 2, 3, 0],
        );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mesh() {
        // there isn't a lot that can go wrong with mesh. It's so generic.
    }
}
