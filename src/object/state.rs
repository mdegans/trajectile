use bytemuck::{Pod, Zeroable};

/// [`State`] marks a type as representing a state. This is used to create a
/// state machine with the [`TryInto`] trait.
pub trait State {}
/// [`HasState`] is implemented for types that have a [`State`].
pub trait HasState {
    type State: State;
}

/// Marker trait for [`State`]s that can be [`Read`] from.
///
/// This is every state except [`Inexistent`].
pub trait Read: State {}

/// Marker trait indicating the [`State`] is [`Write`]able.
pub trait Write: State {}

/// An object in the [`Inexistent`] state does not yet exis and should provide
/// creation methods like `new(...)` or `from_foo(foo)`.
#[derive(Debug, PartialEq)]
pub struct Inexistent;
impl State for Inexistent {}

// TODO, implement TryFrom chain for Inexistent -> ... -> Good -> ... -> Stopped
// for all states thesmelves, and for all edges between states. Then later on we
// can add bounds to HasState where S: TryInto<Next> where Next is the next
// state in the chain. This will allow us to use the TryInto trait to transition
// between states and enforce class invariants on classes that implement
// HasState. ... But that's for later. For now we don't do dumb stuff and later
// we can make it so we can't do dumb stuff. It's already pretty safe.
// Safeguards on safeguards can come later. It's a menu UI not a vehicle control
// system.

/// In the [`Initial`] state an object is [`Read`] and [`Write`]able. It must
/// undergo some validation before it can transition to the [`Good`] state.
/// Objects that do not require validation can transition directly to the
/// [`Good`] state.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Initial;
impl State for Initial {}
impl Read for Initial {}
impl Write for Initial {}

/// An object in the [`Good`] state is [`Read`] only. It may or may not
/// transition back to the [`Initial`], mutable, state.
#[derive(
    Debug, Pod, Zeroable, Copy, Clone, PartialEq, PartialOrd, Hash, Eq,
)]
#[repr(C)]
pub struct Good;
impl State for Good {}
impl Read for Good {}

/// An object in the [`Bad`] state implements [`Error`]. It may or may not have
/// methods to transition back to some other state for reuse or recovery.
///
/// This should not be used to mark uninitialized objects, since that is what
/// the [`Inexistent`] state is for. This should mark that a class invariant has
/// been violated, or that the object is in an otherwise unusable state.
///
/// [`Error`]: std::error::Error
#[derive(Debug, derive_more::Display, PartialEq)]
pub struct Bad;
impl std::error::Error for Bad {}
impl State for Bad {}

/// The object is ready to be rendered. From here it can transition to the
/// [`Cleanup`] state, or back to one of the previous states.
///
/// object: crate::object::Object
#[derive(Debug)]
pub struct Render;
impl State for Render {}
impl Read for Render {}

/// The object is in the process of stopping.
///
/// object: crate::object::Object
#[derive(Debug)]
pub struct Cleanup;
impl State for Cleanup {}

/// The object is stopped. It may or may not implement a transition back
/// to the [`Init`] state (or any other state).
///
/// object: crate::object::Object
pub struct Stopped;
impl State for Stopped {}
