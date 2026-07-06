use std::vec;

use bytemuck::Pod;
use image::ImageResult;
use wgpu::Device;

pub mod material;
pub mod mesh;
pub mod texture;
pub use texture::Texture;

pub mod vertex;

use crate::{
    geometry::point::vec1,
    object::{
        state::{self, HasState},
        Object,
    },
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
pub(crate) struct ModelData<'v, 'i, V, I> {
    pub meshes: Vec<Mesh<'v, 'i, V, I>>,
    pub materials: Vec<Box<dyn Material>>,
}

impl<'v, 'i, V, I> HasState for ModelData<'v, 'i, V, I> {
    /// ModelData is always in the [`Good`] state.
    type State = state::Good;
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
    pub diffuse_bind_group: Option<wgpu::BindGroup>,
}

pub struct GpuModelData<I> {
    pub meshes: Vec<GpuMesh<I>>,
    pub materials: Vec<MaterialData>,
}

impl<I> HasState for GpuModelData<I> {
    type State = state::Render;
}

pub type GpuModel<S, I> = Object<S, GpuModelData<I>>;

/// A [`Model`] is an [`Object`] with [`ModelData`].
pub(crate) type Model<'v, 'i, S, V, I> = Object<S, ModelData<'v, 'i, V, I>>;

impl<'i, 'v, V, I> HasMaterials for Model<'i, 'v, state::Good, V, I>
where
    ModelData<'i, 'v, V, I>: HasMaterials,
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
    pub(crate) fn to_gpu(
        &self,
        device: &Device,
        texture: &texture::Texture,
    ) -> ImageResult<GpuModel<state::Render, mesh::IndexU16>>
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
                let bind_group = material.diffuse_bind_group(device, texture);
                MaterialData {
                    diffuse_bind_group: Some(bind_group),
                }
            })
            .collect();

        Ok(GpuModel {
            label: format!("{}-gpu", self.label).into(),
            meta: crate::object::Metadata {
                location: self.meta.location,
                rotation: self.meta.rotation,
                scale: self.meta.scale,
                pad: vec1 {
                    data: [0.0],
                    state: std::marker::PhantomData::<state::Good>,
                },
                pad2: self.meta.pad2,
            },
            data: GpuModelData { meshes, materials },
            state: std::marker::PhantomData,
        })
    }
}
