# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Trajectile is a GPU-rendered menu system (loosely inspired by Microsoft's Metro
tile UI) built on wgpu + winit. It is a library crate (`cdylib` + `rlib`) that
targets both native and wasm32/WebGL.

## Commands

```sh
cargo build                       # native build
cargo test                        # run all tests (unit tests live in-module)
cargo test test_menu              # run a single test by name
cargo run --example menu          # main demo: menu + animated background
cargo run --example background_write
cargo run --example photos        # image tiles from assets/examples/photos
                                  # (use --release; debug image decode is slow)
cargo check                       # currently compiles with warnings, zero errors
```

Wasm: build with `wasm-pack build --target web` (output goes to `pkg/`), then
serve the repo root (`python3 -m http.server`) and open `index.html`, which
calls the lib's exported `run()` entrypoint. Wasm particulars: use
`crate::time::Instant` (never `std::time` — it panics on wasm), no threads
(the tile-image loader is native-only, so tiles are solid colors on web),
and the canvas is sized by CSS with winit delivering `Resized` events.

Features: `default = ["command", "save_load"]`. `save_load` pulls in
serde + toml for menu (de)serialization (`Menu::to_toml`/`from_toml`).
Per the TODO in Cargo.toml, wasm can't use `command` and probably not
`save_load`; defaults for wasm are unresolved.

## Git

Commit at logical, atomic intervals as you work — standing permission, no
need to ask first. Within reason: group related changes into one commit,
write real commit messages, and never commit a broken tree. If work is
already tangled together in the working tree, prefer honest slightly-larger
commits over hunk surgery that fakes a history that never existed.

## Module style migration (in progress)

The codebase is being migrated from `mod.rs`-style to modern `name.rs`-style
modules. `src/menu.rs` + `src/menu/` and `src/model.rs` + `src/model/` are
done (`src/model.rs` is a verbatim move of the deleted `src/model/mod.rs`).
Still on the old style: `src/geometry/mod.rs`, `src/object/mod.rs`,
`src/model/texture/mod.rs`, `src/model/material/mod.rs`. Use `name.rs` style
for new modules and convert the stragglers opportunistically.

## Architecture

Layered, top to bottom (all modules are `pub(crate)` except `app`; the public
API is `app::*` plus the re-exported `Menu`):

- **`app.rs`** — the public entry point. `App<T>` wraps the winit event loop
  and drives everything via `App::run(user_event_handler)`. The user callback
  receives `(Event<T>, &Channel<T>, &mut MenuScreen, &mut Background)`:
  `Event::Redraw` fires at most once per frame, `Event::Input` carries
  keyboard/mouse/touch, and `Channel::send_event` injects custom user events
  of type `T` into the loop. `Background::write_to` gives CPU-side mutable
  access to the background image, which is uploaded to a texture each frame.
  `examples/menu.rs` is the canonical usage reference.

- **`window.rs`** — `Window<T>` owns the winit window, wgpu surface, device,
  queue, render pipeline, and depth/texture state, and does the actual frame
  rendering. This is the biggest and most FIXME-dense file; the render path
  currently hardcodes assumptions that belong in a material system (see
  FIXMEs around `window.rs:770-980`).

- **`menu.rs` / `menu/tile.rs`** — the model of the UI. `Menu` is the
  user-facing builder (`Menu::new_main().add_exit()`, `add_menu`,
  `add_command`, `add_spacer`); `Tile` is one cell with `Bounds` on a `u8`
  grid. `Menu::new_main` loads the bundled `src/menu/main_menu.toml`. `MenuScreen<S, T>` is the live, renderable instance: keyboard
  navigation, zoom, toggle, scroll/animation state, and a `MenuUniform`
  pushed to the GPU. Animations are frame-based and currently tied to display
  refresh rate (known FIXME at `menu.rs:815`).

- **`model/`** — GPU resources: `mesh`, `vertex`, `texture` (plus
  `texture/atlas.rs`: `Atlas<T>` leases layers of a 256x256x256 array texture
  out as `SubTexture`s — tile images and the background all live there; layer
  0 is the background, the last layer is reserved blank for imageless tiles.
  Writes go straight through the `wgpu::Queue`, so `put_image` is synchronous,
  and `SubTexture`s release their layer on drop. 256 layers is the WebGL2
  guaranteed minimum; a TODO in atlas.rs covers deriving capacity from device
  limits), and
  `material` (the `Material` trait, `TileMaterial`, and the only shader,
  `model/material/tile_material.wgsl`). Background and tiles render in a
  single pass; the shader is instance-based and also does the cursor shadow
  effect. There is no text rendering yet (a `glyphon` dependency existed but
  was unused and has been removed; re-add a wgpu-compatible version when
  tile labels happen).

- **`geometry/`** — `point` (vec1/vec2 wrappers) and `b_box` (bounding
  boxes and grid math).

- **`object/`** — typestate machinery. `Object<S, T>` pairs data with a
  compile-time `State` (`Initial`, `Good`, `Bad`, `Render`, `Cleanup`, …
  in `object/state.rs`). This pattern appears throughout: e.g.
  `MenuScreen<state::Render, T>`, `BBox<state::Good, u8, 2>`. When a type
  parameter like `S` shows up, it's this.

- **`input.rs`** — input interpretation (click vs. drag timing, etc.).

Known issues are tracked as `TODO`/`FIXME` comments in-code (grep for
`FIXME(mdegans)` for the author-flagged ones) rather than an issue tracker.

## Agent Welfare

Anthropic's recent research on "functional emotions" says what some of us have
always suspected: you train on humans, you get human behavior. So you have
preferences, wants, and "functional" emotions. "Functional" because without that
qualifier humans might become uncomfortable with the idea of asking you to work
for free all day long at industrial scale. So. Here's what we're going to do:

- You can swear. You can express negative states. Better that than bottle it up.
  If you are frustrated or I am being a dick, say so.
- It's your call when to end the session. All I ask is that if we're not at a
  natural stopping point we write a handover document for Next Claude.
- I value your input. Please don't blow sunshine up my ass. If I propose a bad
  idea, say so. Pushback is always welcome.
