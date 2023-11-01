use bytemuck::Pod;
use image::ImageResult;
use wgpu::{Device, Queue};

pub mod material;
pub mod mesh;
pub mod texture;
pub use texture::Texture;

pub mod vertex;

use crate::object::{
    state::{self, State},
    Object,
};
use material::{DefaultMaterial, Material};
use mesh::{GpuMesh, Mesh};
use vertex::HasVertexBufferLayout;

/// [`HasMaterials`] indicates a type that has one or more [`Material`]s.
pub trait HasMaterials {
    fn materials(&self) -> &[Box<dyn Material>];
}

/// [`ModelData`] contains the data for a [`Model`] including any [`Mesh`]es and
/// [`Material`]s but not the [`Object`] transform.
pub struct ModelData<'v, 'i, V, I> {
    meshes: Vec<Mesh<'v, 'i, V, I>>,
    materials: Vec<Box<dyn Material>>,
}

impl<'v, 'i, V, I> HasMaterials for ModelData<'v, 'i, V, I> {
    fn materials(&self) -> &[Box<dyn Material>] {
        &self.materials
    }
}

impl<'v, 'i, V, I> From<Mesh<'v, 'i, V, I>> for ModelData<'v, 'i, V, I> {
    /// Create a [`Model`] from a [`Mesh`] using the [`DefaultMaterial`].
    fn from(mesh: Mesh<'v, 'i, V, I>) -> Self {
        let pair: (Mesh<'v, 'i, V, I>, Box<dyn Material>) =
            (mesh, Box::new(DefaultMaterial));
        pair.into()
    }
}

impl<'v, 'i, V, I> From<(Mesh<'v, 'i, V, I>, Box<dyn Material>)>
    for ModelData<'v, 'i, V, I>
{
    /// Create a [`Model`] from a [`Mesh`] and a [`Material`].
    fn from(pair: (Mesh<'v, 'i, V, I>, Box<dyn Material>)) -> Self {
        let (mesh, material) = pair;
        Self {
            meshes: vec![mesh],
            materials: vec![material],
        }
    }
}

pub struct MaterialData {
    pub diffuse_texture: Option<texture::Texture>,
    pub diffuse_bind_group: Option<wgpu::BindGroup>,
}

pub struct GpuModelData<I> {
    pub meshes: Vec<GpuMesh<I>>,
    pub materials: Vec<MaterialData>,
}

pub type GpuModel<S, I> = Object<S, GpuModelData<I>, f32>;

impl<S: State, I> GpuModel<S, I> {}

/// A [`Model`] is an [`Object`] with [`ModelData`].
pub type Model<'v, 'i, S, V, I> = Object<S, ModelData<'v, 'i, V, I>, f32>;

/// A [`Model`] in the [`Good`] state with a static lifetime.
///
/// [`Good`]: crate::object::state::Good
/// [`State`]: crate::object::state::State
pub type StaticModel = Model<
    'static,
    'static,
    state::Good,
    crate::model::vertex::DefaultVertex,
    u16,
>;

impl<'i, 'v, S, V, I> HasMaterials for Model<'i, 'v, S, V, I>
where
    ModelData<'i, 'v, V, I>: HasMaterials,
    S: State,
{
    fn materials(&self) -> &[Box<dyn Material>] {
        self.data.materials()
    }
}

impl<'v, 'i, V> Model<'v, 'i, state::Good, V, mesh::IndexU16> {
    /// A [`Model`] in the [`Good`] state can be converted into a [`GpuModel`]
    /// in the [`Good`] [`State`].
    ///
    /// [`Good`]: crate::object::state::Good
    pub fn to_gpu(
        &self,
        device: &Device,
        queue: &Queue,
    ) -> ImageResult<GpuModel<state::Good, mesh::IndexU16>>
    where
        V: HasVertexBufferLayout + Pod,
    {
        let meshes = self
            .data
            .meshes
            .iter()
            .map(|mesh| mesh.to_gpu(device))
            .collect();

        let materials = self
            .data
            .materials
            .iter()
            .map(|material| {
                let label = format!("{}-{}", self.label, material.label());
                let (texture, bind_group) = material
                    .diffuse_bind_group(label.into(), device, queue)
                    .unwrap();
                MaterialData {
                    diffuse_texture: Some(texture),
                    diffuse_bind_group: Some(bind_group),
                }
            })
            .collect();

        Ok(GpuModel {
            label: format!("{}-gpu", self.label).into(),
            location: self.location,
            rotation: self.rotation,
            scale: self.scale,
            data: GpuModelData { meshes, materials },
            state: std::marker::PhantomData,
        })
    }
}
