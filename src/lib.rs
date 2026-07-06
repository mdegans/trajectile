pub(crate) mod geometry;
pub(crate) mod input;
pub(crate) mod menu;
pub(crate) mod model;
pub(crate) mod object;
pub(crate) mod time;
pub(crate) mod window;

pub mod app;

pub use menu::Menu;

/// Wasm demo entrypoint, called from `index.html` after `init()`. Runs the
/// same demo as `examples/menu.rs`.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub async fn run() {
    // Install these before App creation so panics during setup are readable
    // in the console. `App::run` would otherwise install them too late.
    console_error_panic_hook::set_once();
    console_log::init_with_level(log::Level::Info).ok();

    let menu = Menu::new_main().add_exit();
    let app = app::App::<()>::from_menu(menu)
        .await
        .expect("failed to create App");
    app.run(|_event, _channel, _menu_screen, _background| {})
        .await
}
