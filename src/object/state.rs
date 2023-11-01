use bytemuck::{Pod, Zeroable};

/// [`State`] marks a type as representing a state. This is used to create a state
/// machine along with the [`TryInto`] trait.
pub trait State {}

/// Marker trait for [`State`]s that can be read from.
///
/// This is every state except [`Inexistent`].
pub trait Read: State {}
/// Marker trait indicating the state is writable. This is used to put bounds
/// on certain methods and traits. This is used to enforce class invariants
/// such as "a [`BBox`] is [`Good`] if all of it's [`Point`]s are [`Good`]".
///
/// If a Good state was mutable, it would be possible to create an invalid
/// [`Good`] state, and that would be bad, since we rely on the class
/// invariants to be upheld to avoid crashes and undefined behavior.
pub trait Write: State {}

/// The [`Object`] does not actually exist. This is here so creation methods
/// are only available in the [`Inexistent`] state. An object in this state
/// should have methods like `new` and `from_*` available to transition into
/// the next best possible state.
///
/// # Examples
/// - NaN and Infinity states made impossible with [`Point`] in a [`Good`]
///  state.
/// -
///
/// [`Point`]: crate::geometry::point::Point
/// [`Object`]: crate::object::Object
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

/// This is the only [`State`] in which the object is [`Writable`], although an
/// implementation of Foo<[`Inexistent`]> for `S` might write during
/// initialization.
///
/// [`Object`]: crate::object::Object
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Initial;
impl State for Initial {}
impl Read for Initial {}
impl Write for Initial {}

/// The [`Object`] is ready to handle events, but not necessarily ready to be
/// rendered.
///
/// [`Object`]: crate::object::Object
#[derive(Debug, Pod, Zeroable, Copy, Clone, PartialEq, PartialOrd, Hash)]
#[repr(C)]
pub struct Good;
impl State for Good {}
impl Read for Good {}

/// The [`Object`] is in a [`Bad`] state. An object in this state should
/// implement `std::error::Error` and provide a way to recover from the error
/// (if possible, such as by transitioning to some [`Initial`] state).
///
/// This should not be used to mark uninitialized objects, since that is what
/// the [`Inexistent`] state is for. This should mark that a class invariant
/// has been violated, or that the object is in an otherwise unusable state.
#[derive(Debug, derive_more::Display, PartialEq)]
pub struct Bad;
impl std::error::Error for Bad {}
impl State for Bad {}
impl Read for Bad {}

/// The [`Object`] is ready to be rendered. From here it can transition to
/// the [`Cleanup`] state. From here it can transition to the [`Cleanup`]
/// state, or back to one of the previous states (to reuse the [`Object`]
/// underlying resources for something else).
///
/// [`Object`]: crate::object::Object
#[derive(Debug)]
pub struct Render;
impl State for Render {}
impl Read for Render {}

/// The [`Object`] is in the process of stopping.
///
/// [`Object`]: crate::object::Object
#[derive(Debug)]
pub struct Cleanup;
impl State for Cleanup {}

/// The [`Object`] is stopped. It may or may not implement a transition back
/// to the [`Init`] state (or any other state).
///
/// [`Object`]: crate::object::Object
pub struct Stopped;
impl State for Stopped {}
