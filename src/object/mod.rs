use wgpu::Device;

use crate::geometry::point::{vec1, vec2};

use self::state::HasState;

pub mod state;

/// [`Renderable`] is implemented for [`Object`]s that can be rendered.
trait Renderable {
    // todo
    fn render(&self, device: &Device);
}

/// Transform data for an [`Object`].
#[derive(Clone, Debug)]
#[repr(C)]
pub struct Metadata {
    pub location: vec2<f32>,
    pub scale: vec2<f32>,
    pub rotation: vec1<f32>,
    pub pad: vec1<f32>,
    pub pad2: vec2<f32>,
}

/// An `Object` wraps a `T` with transform data and a [`State`]. State will
/// always match the state of underlying data.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct Object<S, T>
where
    S: state::State,
    Self: HasState<State = S>,
{
    /// Object label. This is used for debugging.
    pub label: std::borrow::Cow<'static, str>,
    /// Metadata for the object. This can offset the vertices of a [`Mesh`] or
    /// otherwise transform the object on an object level. This probably belongs
    /// in a uniform buffer indexed by the object index.
    pub meta: Metadata,
    /// The object that should have a transform. Object transforms are stored in
    /// the [`Scene`] and used to render [`Renderable`] [`Object`]s.
    pub data: T,
    /// The [`State`]` of the object.
    ///
    /// [`State`]: crate::object::state::State
    pub state: std::marker::PhantomData<S>,
}

impl<S, T> From<T> for Object<S, T>
where
    S: state::State,
    T: HasState<State = S>,
{
    /// A [`Object`] with a [`f32`] transform can be converted [`From`] any `T`.
    fn from(data: T) -> Self {
        Self {
            label: std::borrow::Cow::Borrowed(std::any::type_name::<T>()),
            meta: Metadata {
                location: vec2 {
                    data: [0.0, 0.0],
                    state: std::marker::PhantomData::<state::Good>,
                },
                rotation: vec1 {
                    data: [0.0],
                    state: std::marker::PhantomData::<state::Good>,
                },
                scale: vec2 {
                    data: [1.0, 1.0],
                    state: std::marker::PhantomData::<state::Good>,
                },
                pad: vec1 {
                    data: [0.0],
                    state: std::marker::PhantomData::<state::Good>,
                },
                pad2: vec2 {
                    data: [0.0, 0.0],
                    state: std::marker::PhantomData::<state::Good>,
                },
            },
            data,
            state: std::marker::PhantomData,
        }
    }
}

impl<S, T> HasState for Object<S, T>
where
    S: state::State,
    T: HasState<State = S>,
{
    type State = T::State;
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
impl<T> Renderable for Object<state::Render, T>
where
    Self: Visible,
    T: HasState<State = state::Render> + Renderable,
{
    fn render(&self, device: &Device) {
        // FIXME: The transform needs to be applied here. This is a placeholder
        // for now. The Renderable trait is in it's infancy.
        if self.visible() {
            self.data.render(device);
        }
    }
}
