use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::Device;

use crate::geometry::point::vec3;

pub mod state;

trait Renderable {
    // todo
    fn render(&self, device: &Device);
}

/// An object in the scene.
///
/// This is a wrapper around some data (a [`ModelData`], a [`LightData`], etc)
/// and puts the transform as the first field.
// Copilot me suggested: This is so that we can use the same [`wgpu::Buffer`]
// for all objects in the scene. which isn't a terrible idea at all and we can
// make it happen together.
//
// TODO: Implement `HasVertexBufferLayout` for `Object` so that we can use the
// same buffer for all objects in the scene.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct Object<S, T, F>
where
    S: state::State,
{
    /// Object label. This is used for debugging.
    pub label: std::borrow::Cow<'static, str>,
    /// Location of the object in the [`Scene`].
    ///
    /// [`Scene`]: crate::scene::Scene
    pub location: vec3<F>,
    /// Euler rotation of the object in the [`Scene`].
    pub rotation: vec3<F>,
    /// Scale of the object in the [`Scene`].
    pub scale: vec3<F>,
    /// The object that should have a transform. Object transforms are stored in
    /// the [`Scene`] and used to render [`Renderable`] [`Object`]s.
    pub data: T,
    /// The [`State`]` of the object.
    ///
    /// [`State`]: crate::object::state::State
    pub state: std::marker::PhantomData<S>,
}

/// [`Object`] with [`f32`] transform.
pub type ObjectF32<S, T> = Object<S, T, f32>;

impl<S, T> From<T> for ObjectF32<S, T>
where
    S: state::State,
{
    /// A [`Object`] with a [`f32`] transform can be converted [`From`] any `T`.
    fn from(data: T) -> Self {
        Self {
            label: std::borrow::Cow::Borrowed(std::any::type_name::<T>()),
            location: [0.0, 0.0, 0.0].try_into().unwrap(),
            rotation: [0.0, 0.0, 0.0].try_into().unwrap(),
            scale: [1.0, 1.0, 1.0].try_into().unwrap(),
            data,
            state: std::marker::PhantomData,
        }
    }
}

impl<S, T, F> Serialize for Object<S, T, F>
where
    S: state::State,
    T: Serialize,
    F: Serialize + Pod,
{
    fn serialize<Ser>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error>
    where
        Ser: serde::Serializer,
    {
        use serde::ser::SerializeStruct;

        let mut state = serializer.serialize_struct("Object", 5)?;
        state.serialize_field("location", &self.location)?;
        state.serialize_field("rotation", &self.rotation)?;
        state.serialize_field("scale", &self.scale)?;
        state.serialize_field("data", &self.data)?;
        state.serialize_field("state", &self.state)?;
        state.end()
    }
}

impl<S, T, F> Object<S, T, F>
where
    S: state::State,
{
    pub fn new(
        location: vec3<F>,
        rotation: vec3<F>,
        scale: vec3<F>,
        data: T,
    ) -> Self {
        Self {
            label: std::borrow::Cow::Borrowed(std::any::type_name::<T>()),
            location,
            rotation,
            scale,
            data,
            state: std::marker::PhantomData,
        }
    }
}

/// Provides the [`visible`] and [`hidden`] methods to check object visibility.
/// Objects that aren't visible are not rendered.
///
/// [`visible`]: Visible::visible
/// [`hidden`]: Visible::hidden
pub trait Visible {
    /// Returns `true` if the object is visible. The default implementation
    /// returns `false`.
    fn visible(&self) -> bool {
        false
    }
    /// Returns the opposite of [`visible`].
    fn hidden(&self) -> bool {
        !self.visible()
    }
}

/// [`Renderable`] is implemented for [`Object`]s that have [`Renderable`]
/// `data` and are [`Visible`].
impl<T, F> Renderable for Object<state::Render, T, F>
where
    Self: Visible,
    T: Renderable,
{
    fn render(&self, device: &Device) {
        // FIXME: The transform needs to be applied here. This is a placeholder
        // for now. The Renderable trait is in it's infancy.
        if self.visible() {
            self.data.render(device);
        }
    }
}

pub trait ToGpu {
    fn to_gpu(&self, device: &Device) -> wgpu::Buffer;
}
