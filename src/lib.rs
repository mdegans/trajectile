pub mod app;
pub mod asset;
pub mod geometry;
pub mod menu;
pub mod object;

pub mod cursor;
pub mod model;
pub mod scene;

// this is a test
#[repr(transparent)]
struct Foo<T> {
    data: u32,
    bar: std::marker::PhantomData<T>,
}

struct Bar;

type FooBar = Foo<Bar>;
