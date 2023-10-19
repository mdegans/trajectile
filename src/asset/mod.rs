use crate::{
    model::{
        mesh::IndexU16, vertex::DefaultVertex, GpuModel, Model, StaticModel,
    },
    object::state,
    scene::light::Light,
};

/// An [`Asset`] represents a resource that is being loaded. A [`GpuAsset`] is
/// an [`Asset`] that has been uploaded to the GPU.
///
/// 'v refers to the vertex buffer lifetime.
/// 'i refers to the index buffer lifetime.
pub enum CpuAsset<'i, 'v> {
    /// A [`Model`] containing a [`Mesh`] and [`Material`]s. We only support
    /// u16 indexing. Only [`IndexU16`] is supported.
    ///
    /// [`Material`]: crate::model::material::Material
    /// [`Mesh`]: crate::model::mesh::Mesh
    // Shaders should do the subdivision and displacement along a perturbed
    // normal.
    //
    // TODO: (mdegans): add a shader that does this. There are already packages
    // that can generate the input data for it. This is out of scope, but if
    // this code was reused for a game engine, it would be a good idea to have,
    // since we can make very pretty cobblestones this way.
    Model {
        model: Model<'i, 'v, state::Good, DefaultVertex, IndexU16>,
    },

    /// A [`Model`] in a [`Good`] [`State`] with a static lifetime.
    ///
    /// [`Good`]: crate::object::state::Good
    /// [`State`]: crate::object::state::State
    StaticModel { model: StaticModel },

    /// A [`Light`].
    Light { light: Light },
}

/// A [`GpuAsset`] is an [`Asset`] that has been uploaded to the GPU.
/// It owns all the GPU resources.
///
/// TODO(mdegans): Allocator.
pub enum GpuAsset {
    /// A model's data that has been uploaded to the GPU.
    ///
    /// [`Material`]: crate::model::material::Material
    /// [`Mesh`]: crate::model::mesh::Mesh
    Model {
        model: GpuModel<state::Good, IndexU16>,
    },
}
