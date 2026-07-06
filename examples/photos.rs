//! Photo grid: builds a menu of image tiles from every image in
//! `assets/examples/photos`, exercising the loader thread and the atlas
//! image path. Run from the repo root so the relative `file://` URIs
//! resolve.

use trajectile::app::{App, Event, InputEvent};

const PHOTO_DIR: &str = "assets/examples/photos";

pub async fn run() {
    let mut paths: Vec<_> = std::fs::read_dir(PHOTO_DIR)
        .expect("run from the repo root: assets/examples/photos not found")
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            matches!(
                path.extension()?.to_str()?.to_lowercase().as_str(),
                "jpg" | "jpeg" | "png"
            )
            .then_some(path)
        })
        .collect();
    paths.sort();

    let mut menu = trajectile::Menu::new("Photos").add_exit();
    for path in paths {
        menu = menu.add_image(format!("file://{}", path.display()));
    }

    let app = App::<()>::from_menu(menu).await.unwrap();

    app.run(|event, _channel, menu_screen, _background| match event {
        Event::Input {
            input: InputEvent::KeyboardInput { event, .. },
        } => {
            if let (
                winit::keyboard::PhysicalKey::Code(
                    winit::keyboard::KeyCode::Escape,
                ),
                winit::event::ElementState::Pressed,
            ) = (event.physical_key, event.state)
            {
                menu_screen.toggle();
            }
        }
        _ => {}
    })
    .await
}

fn main() {
    futures::executor::block_on(run());
}
