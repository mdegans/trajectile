#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use trajectile::app::{App, Event, InputEvent};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen(start))]
pub async fn run() -> ! {
    // Create the Menu with an exit tile.
    let menu = trajectile::Menu::new_main().add_exit();

    // Create the app.
    let app = App::<()>::from_menu(menu).await.unwrap();

    // Declare any variables that will be used in the event loop.
    let mut background_color = 0u8;

    // Run the app.
    app.run(
        move |event, _channel, menu_screen, background| match event {
            // On redraw, any drawing should be performed. This is emitted at
            // most once per frame after all other events have been handled.
            // When VSync is enabled, the rate is limited to the refresh rate of
            // the display.
            Event::Redraw => background.write_to(|image| {
                if let image::DynamicImage::ImageRgba8(image) = image {
                    for (x, y, pixel) in image.enumerate_pixels_mut() {
                        pixel.0[0] = x as u8; // b
                        pixel.0[1] = y as u8; // g
                        pixel.0[2] = 255 - background_color; // r
                        pixel.0[3] = background_color; // a
                    }

                    background_color = background_color.wrapping_add(1);
                }
            }),
            // Input events are sent when the user interacts with the app. Keyboard,
            // mouse, touch, and gamepad events should be handled here.
            Event::Input { input } => match input {
                InputEvent::KeyboardInput { event, .. } => {
                    match (event.physical_key, event.state) {
                        (
                            winit::keyboard::PhysicalKey::Code(
                                winit::keyboard::KeyCode::Escape,
                            ),
                            winit::event::ElementState::Pressed,
                        ) => {
                            // The menu can be manipulated through the `menu`
                            // variable.
                            println!("Opening menu...");
                            menu_screen.toggle();
                        }
                        _ => {
                            dbg!(event);
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        },
    )
    .await
}

fn main() -> ! {
    // run the app in this thread
    futures::executor::block_on(run());
}
