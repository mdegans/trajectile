#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use trajectile::app::App;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen(start))]
pub async fn run() -> ! {
    // create the app
    let app = App::<()>::new().await.unwrap();

    // run the app
    app.run().await
}

fn main() -> ! {
    // run the app in this thread
    futures::executor::block_on(run());
}
