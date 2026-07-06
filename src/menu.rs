use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;
use winit::{
    dpi::LogicalPosition,
    event::{
        DeviceId, ElementState, MouseButton, MouseScrollDelta, TouchPhase,
    },
    keyboard::KeyCode,
};

use std::{
    borrow::Cow,
    collections::BTreeMap,
    iter::Sum,
    ops::{Add, Div},
    path::PathBuf,
};

pub mod tile;
pub use tile::{Bounds, Tile};

use crate::{
    geometry::{point::vec2, BBox},
    model::{
        texture::atlas::{self, SubTexture, SubTextureID},
        vertex::Instance,
    },
    object::state::{self},
};

/// These are the snap points for tile edge length (zoom). The edge length will
/// gravitate away from these values towards the interval of these values.
const ZOOM_LIMITS: [f32; 8] = [
    // 1/5
    0.2,
    // 1/4
    0.25,
    // 3/10
    0.291_666_666_666_666, // Hail Satan!
    // 1/3
    0.333333333,
    // 5/12
    0.416_666_666_666_666,
    // 1/2
    0.5,
    // 2/3
    0.666_666_666_666_666, // Should be enough precision for anyone.
    1.0,
];

/// The bounds of the menu in WGPU coordinates (-1.0, -1.0 bottom left, 1.0,
/// 1.0 top right).
const WGSL_BOUNDS: BBox<state::Good, f32, 2> = BBox {
    min: vec2 {
        data: [-1.0, -1.0],
        state: std::marker::PhantomData::<state::Good>,
    },
    max: vec2 {
        data: [1.0, 1.0],
        state: std::marker::PhantomData::<state::Good>,
    },
};

impl Default for Menu {
    fn default() -> Self {
        Self {
            title: "Main Menu".into(),
            icon: None,
            children: Vec::new(),
        }
    }
}

// Very simple ring buffer.
#[derive(Debug, PartialEq)]
struct Ring<T, const N: usize> {
    data: [T; N],
    index: usize,
}

impl<T, const N: usize> Ring<T, N> {
    pub fn new() -> Self
    where
        T: Copy + num::Zero,
    {
        Self {
            data: [T::zero(); N],
            index: 0,
        }
    }

    pub fn push(&mut self, value: T) {
        self.data[self.index] = value;
        self.index = (self.index + 1) % self.data.len();
    }

    /// Get the average over the last `len` samples. Values larger than `len`
    /// will be clamped to `len`.
    pub fn average_over(&self, len: usize) -> T
    where
        T: Add<Output = T> + Sum<T> + Copy + From<u16> + Div<T, Output = T>,
    {
        self.data.into_iter().sum::<T>()
            / T::from(len.min(self.data.len()) as u16)
    }

    /// Get the average over all samples.
    pub fn average(&self) -> T
    where
        T: Add<Output = T> + Sum<T> + Copy + From<u16> + Div<T, Output = T>,
    {
        self.average_over(self.data.len())
    }
}

/// A [`Menu`] is a collection of [`Tile`]s, some of which may be sub[`Menu`]s.
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, PartialEq)]
pub struct Menu {
    /// The title of the menu.
    pub title: Cow<'static, str>,
    /// The icon of the menu.
    pub icon: Option<PathBuf>,
    /// The tiles in the menu and their preferred order.
    pub children: Vec<Tile>,
}

impl Menu {
    /// Create a new menu with a title.
    pub fn new(title: impl Into<Cow<'static, str>>) -> Self {
        Self {
            title: title.into(),
            ..Default::default()
        }
    }

    /// Create a new main [`Menu`] from `main_menu.toml`.
    #[cfg(feature = "toml")]
    pub fn new_main() -> Self {
        Self::from_toml(include_str!("menu/main_menu.toml"))
    }

    /// Write the [`Menu`] to a toml [`String`]`.
    #[cfg(all(feature = "toml", feature = "serde"))]
    pub fn to_toml(&self) -> String {
        toml::to_string(self).unwrap()
    }

    /// Create a [`Menu`] from a toml &[`str`].
    #[cfg(all(feature = "toml", feature = "serde"))]
    pub fn from_toml(toml: &str) -> Self {
        toml::from_str(toml).unwrap()
    }

    /// Add a [`Menu`] to this [`Menu`].
    pub fn add_menu(mut self, menu: Menu) -> Self {
        self.children.push(Tile::Menu { menu });
        self
    }

    /// Add a spacer to the menu with [`Bounds`] measured in tiles in the X and
    /// Y directions.
    pub fn add_spacer(mut self, bounds: Bounds) -> Self {
        self.children.push(Tile::Spacer { bounds });
        self
    }

    /// Add Exit to the menu.
    pub fn add_exit(mut self) -> Self {
        self.children.push(Tile::Exit);
        self
    }

    /// Add an image tile to the menu. On native, `uri` may be a `file://`
    /// URI (relative paths are resolved from the working directory); the
    /// image is loaded lazily on a worker thread and resized (crop-to-fill)
    /// to its tile. On wasm there is no loader yet, so the tile stays a
    /// solid color.
    pub fn add_image(mut self, uri: impl Into<String>) -> Self {
        self.children.push(Tile::Image {
            uri: uri.into(),
            image: None,
        });
        self
    }

    /// Add a command to the menu.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn add_command(
        mut self,
        title: impl Into<String>,
        icon: impl Into<PathBuf>,
        exe: impl Into<PathBuf>,
        args: Vec<impl Into<PathBuf>>,
    ) -> Self {
        self.children.push(Tile::Command {
            title: title.into(),
            icon: icon.into(),
            exe: exe.into(),
            args: args.into_iter().map(|a| a.into()).collect(),
        });
        self
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct MenuUniform {
    pub y_blur: f32,
    pub visibility: f32,
    pub edge_length: f32,
    pub aspect_ratio: f32,
}

impl MenuUniform {
    const DEFAULT: Self = Self::new();

    const fn new() -> Self {
        Self {
            y_blur: 0.0,
            visibility: 0.0,
            edge_length: 0.25,
            aspect_ratio: 1.0,
        }
    }
}

pub(crate) struct Uri(String);

#[derive(Debug)]
pub struct MenuScreen<S, T: 'static> {
    /// The actual menu.
    pub(crate) menu: Menu,
    /// Current number of columns.
    pub(crate) n_cols: u8,
    /// Mouse/whatever scroll offset.
    pub(crate) camera_y_offset: f32,
    /// Cpu side uniform struct.
    pub(crate) uniform: MenuUniform,
    /// Gpu side uniform buffer.
    pub(crate) uniform_buffer: wgpu::Buffer,
    /// Whether the menu is visible. If this is set to false, the menu will fade
    /// out. If true, it will fade in. When the menu is not visible, it will
    /// ignore input.
    pub(crate) visible: bool,
    /// The tile instances. This is copied to the instance buffer every frame.
    pub(crate) instances: [crate::model::vertex::Instance; 256],
    /// The instance buffer. This is allocated once and reused.
    pub(crate) instance_buffer: wgpu::Buffer,
    /// The highlight of each tile. This is used to fade out the highlight as
    /// the selection changes.
    pub(crate) highlight: [f32; 256],
    /// Map of [`SubTextureId::index`] to [`SubTexture`]. If the entry for a
    /// [`SubTextureID::index`] is `None`, then the [`SubTextureID`] is not
    /// mapped to a [`SubTexture`].
    subtexture_id_to_subtexture: [Option<SubTexture<T>>; 256],
    /// Map of instance index to tile index.
    instance_to_tile: [u16; 256],
    focus: FocusOn,
    /// Map of [`SubTextureID::index`] to [`Tile`] index. If the entry for a
    /// [`SubTextureID::index`] is `None`, then the [`SubTextureID`] is not
    /// mapped to a [`Tile`].
    subtexture_id_to_tile: [Option<u16>; 256],
    /// Reverse mapping of [`Tile`] index to [`SubTextureID`].
    tile_to_subtexture_id: BTreeMap<u16, SubTextureID>,
    /// Index of the selected tile in [`Menu::children`]. This is not to be
    /// confused with the instance index, which is a u8
    pub(crate) selected_tile: u16,
    /// If true, the zoom wil be snapped to zoom intervals.
    pub(crate) zoom_snap: bool,
    /// Pin the mouse to the menu.
    pub(crate) mouse_down: bool,
    /// The zoom snap points, which are intervals between snap points.
    zoom_intervals: Vec<f32>,
    /// The index of the current zoom level.
    zoom_index: usize,
    /// Speed of the mouse in pixels per second.
    speed: Ring<f64, 16>,
    /// The event loop proxy to send events to the main thread.
    pub(crate) proxy:
        winit::event_loop::EventLoopProxy<crate::app::CrateEvent<T>>,
    /// Image loading queue. It is possible when the load is complete the index
    /// will no longer be valid if we allow menu mutation at runtime, but we
    /// don't for now.
    pub(crate) load_queue: std::sync::mpsc::Sender<Option<(u16, Uri)>>,
    /// The image loading worker thread.
    pub(crate) load_thread: Option<std::thread::JoinHandle<()>>,
    /// Tile indices with an image load in flight (sent to `load_queue`, no
    /// `ImageLoaded` event yet). Prevents re-requesting every frame.
    pending_loads: std::collections::BTreeSet<u16>,
    /// The [`atlas::Atlas`] texture for the menu.
    pub(crate) atlas: atlas::Atlas<T>,
    // This is probably not necessary, but at some point the menu might have
    // a bad state in which only some methods should be available.
    state: std::marker::PhantomData<S>,
}

impl<T: 'static + Send> MenuScreen<state::Inexistent, T> {
    pub(crate) fn new(
        menu: Menu,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        proxy: winit::event_loop::EventLoopProxy<crate::app::CrateEvent<T>>,
    ) -> MenuScreen<state::Render, T> {
        let uniform = MenuUniform::DEFAULT;
        let uniform_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("menu uniform buffer"),
                contents: bytemuck::cast_slice(&[uniform]),
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST,
            });

        let instances = [Instance::default(); 256];
        let instance_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Instance Buffer"),
                contents: bytemuck::cast_slice(&instances),
                usage: wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::COPY_DST,
            });

        // Calculate intervals between zoom limits.
        let zoom_intervals = ZOOM_LIMITS
            .windows(2)
            .map(|win| (win[0] + win[1]) / 2.0)
            .collect();

        // This is a 4096x4096 texture that passes around unique UV coordinates
        // called `SubTexture`s. The SubTextureIDs are used to map a tile to a
        // SubTexture. The SubTexture is then used to render the tile.
        let mut atlas = atlas::Atlas::new(&device, &queue, proxy.clone());

        // The background is a special case. It is always at layer 0. It is
        // drawn full screen behind everything else.
        let background = atlas
            .put_image(
                image::RgbaImage::new(256, 256).into(),
                Some("background".into()),
            )
            .expect("Atlas should be empty at this point.");
        debug_assert_eq!(background.index(), 0);

        let mut subtexture_id_to_subtexture: [Option<SubTexture<T>>; 256] =
            std::array::from_fn(|_| None);
        subtexture_id_to_subtexture[0] = Some(background);

        // The load queue is used to send image loading requests to the load
        // thread. The load thread will send the loaded image back to the event
        // loop.
        let (load_queue, from_main_thread) =
            std::sync::mpsc::channel::<Option<(u16, Uri)>>();

        // There are no threads on wasm (`std::thread::spawn` panics), and no
        // filesystem to load `file://` URIs from either. Dropping the
        // receiver makes sends fail, which is logged in `update`.
        #[cfg(target_arch = "wasm32")]
        let load_thread = {
            drop(from_main_thread);
            None
        };

        #[cfg(not(target_arch = "wasm32"))]
        let load_thread = Some({
            let to_event_loop = proxy.clone();
            std::thread::spawn(move || {
                // Sending `None`` into `load_queue` signals the thread to exit.
                while let Ok(Some((tile_index, uri))) = from_main_thread.recv()
                {
                    log::info!("Loading: {:?}", uri.0);
                    // TODO: proper image loading. This is not a permanant
                    // substitute for proper uri parsing.
                    // FIXME: The path should be relative to the config toml file.
                    if uri.0.to_lowercase().starts_with("file://") {
                        let filename = uri.0.trim_start_matches("file://");
                        let path_buf = PathBuf::from(filename);
                        let image = match image::open(path_buf) {
                            Ok(image) => image,
                            Err(e) => {
                                log::error!("Error loading image: {:?}", e);
                                continue;
                            }
                        };

                        // Resize to tile size on this thread. `put_image`
                        // would do it otherwise, but that runs on the main
                        // thread, and resizing photos there stalls the event
                        // loop (macOS beach ball) until every image is in.
                        let image = image.resize_to_fill(
                            atlas::LAYER_WIDTH_PIXELS,
                            atlas::LAYER_WIDTH_PIXELS,
                            image::imageops::FilterType::Triangle,
                        );

                        to_event_loop
                            .send_event(crate::app::CrateEvent::ImageLoaded {
                                index: tile_index,
                                image,
                                label: uri.0.into(),
                            })
                            .ok();
                    } else {
                        log::warn!("Unsupported URI: {:?}", uri.0)
                    }
                }
                log::debug!("Load thread end.")
            })
        });

        MenuScreen {
            camera_y_offset: 0.0,
            menu,
            n_cols: ((2.0 / uniform.edge_length) as u16).try_into().unwrap(),
            uniform,
            uniform_buffer,
            instances,
            selected_tile: 0,
            proxy,
            load_queue,
            load_thread,
            pending_loads: std::collections::BTreeSet::new(),
            subtexture_id_to_subtexture,
            subtexture_id_to_tile: std::array::from_fn(|_| None),
            highlight: [0.0; 256],
            instance_to_tile: [0; 256],
            tile_to_subtexture_id: BTreeMap::new(),
            focus: FocusOn::Selected,
            zoom_snap: true,
            speed: Ring::new(),
            mouse_down: false,
            zoom_intervals,
            zoom_index: 2,
            instance_buffer,
            visible: true,
            atlas,
            state: std::marker::PhantomData::<state::Render>,
        }
    }
}

impl<T> MenuScreen<state::Render, T> {
    /// Handle keyboard input.
    pub fn navigate(&mut self, code: KeyCode)
    where
        T: 'static,
    {
        if matches!(code, KeyCode::Escape) {
            self.toggle();
            return;
        }

        if !self.visible {
            return;
        }

        if self.menu.children.is_empty() {
            // navigation is impossible
            return;
        }

        let old = self.selected_tile;
        match code {
            KeyCode::ArrowUp => {
                if self.n_cols as u16 > self.selected_tile {
                    // Wrap around to last
                    self.selected_tile =
                        (self.menu.children.len().saturating_sub(1)) as u16;
                } else {
                    self.selected_tile -= self.n_cols as u16;
                }
            }
            KeyCode::ArrowDown => {
                if self.selected_tile + self.n_cols as u16
                    >= self.menu.children.len() as u16
                {
                    // Wrap around to first
                    self.selected_tile = 0;
                } else {
                    self.selected_tile += self.n_cols as u16;
                }
            }
            KeyCode::ArrowLeft => {
                if self.selected_tile != 0 {
                    self.selected_tile -= 1;
                } else {
                    // Wrap around
                    self.selected_tile = self.menu.children.len() as u16 - 1;
                }
            }
            KeyCode::ArrowRight => {
                self.selected_tile = self.selected_tile + 1;
            }
            KeyCode::Enter => {
                self.menu.children[self.selected_tile as usize]
                    .on_activate(self.proxy.clone());
            }
            KeyCode::Equal | KeyCode::NumpadAdd => {
                self.zoom_in();
            }
            KeyCode::Minus | KeyCode::NumpadSubtract => {
                self.zoom_out();
            }
            _ => {}
        };

        self.selected_tile %= self.menu.children.len() as u16;

        if old != self.selected_tile {
            self.on_selection_change();
        }
    }

    /// Get the background subtexture. This is created at construction and
    /// only `None` after exit has begun.
    pub fn background_sub_texture(&self) -> Option<&SubTexture<T>> {
        self.subtexture_id_to_subtexture[0].as_ref()
    }

    /// Select the tile by *instance* index (0-255).
    fn select_by_instance(&mut self, index: u8) -> &Tile {
        self.select_by_tile(self.instance_to_tile[index as usize])
    }

    /// Select the tile by *tile* index (0-menu.children.len())
    fn select_by_tile(&mut self, mut index: u16) -> &Tile {
        debug_assert!(self.menu.children.len() <= u16::MAX as usize + 1);
        index = index.min((self.menu.children.len() - 1) as u16);
        let old_index = self.selected_tile;
        self.selected_tile = index;
        if old_index != self.selected_tile {
            self.on_selection_change();
        }
        &mut self.menu.children[self.selected_tile as usize]
    }

    /// Activate the tile by *instance* index (0-255).
    fn activate_by_instance(&mut self, index: u8) {
        let proxy = self.proxy.clone();
        let tile = self.select_by_instance(index);
        log::info!("Activated: {:?}", tile);
        tile.on_activate(proxy);
    }

    /// Activate by position in WGPU coordinates (-1.0, -1.0 bottom left, 1.0,
    /// 1.0 top right).
    ///
    /// Time complexity: O(1) because there are a constant number of instances.
    fn activate_by_position(&mut self, mut position: vec2<f32>) {
        // FIXME: The positions are offset by 1.0 because it's wrong by 1.0
        // somewhere else (likely in multiple places). There are three different
        // coordinate systems in this app: wgpu, uv, and pixel (of which there
        // is logical and physical). Cleanup is required. If the number of
        // instances grows, we should do binary search, but for now, linear
        // search is likely faster.
        position.data[0] += 1.0;
        position.data[1] -= 1.0 - self.uniform.edge_length;

        for (i, instance) in (0..u8::MAX).zip(self.instances.iter()) {
            let bbx = BBox::from_min_max(
                instance.offset_x_y,
                vec2 {
                    data: [
                        instance.offset_x_y.data[0] + self.uniform.edge_length,
                        instance.offset_x_y.data[1] + self.uniform.edge_length,
                    ],
                    state: std::marker::PhantomData::<state::Good>,
                },
            )
            .unwrap();

            if bbx.contains(&position) {
                self.activate_by_instance(i);
                return;
            }
        }
    }

    /// Called when the selection changes.
    fn on_selection_change(&mut self) {
        self.focus = FocusOn::Selected;

        log::info!("Selection changed: ({:#?})", self.selected_tile);
    }

    /// Store a loaded image in the atlas and map it to its tile. The write is
    /// synchronous ([`Atlas::put_image`] schedules it on the queue directly),
    /// so the tile is renderable as soon as this returns.
    pub(crate) fn on_image_loaded(
        &mut self,
        index: u16,
        image: image::DynamicImage,
        label: Cow<'static, str>,
    ) {
        self.pending_loads.remove(&index);

        match self.atlas.put_image(image, Some(label.clone())) {
            Ok(sub_texture) => {
                let id = sub_texture.id();

                // Update the mapping of Tile index to SubTextureID
                if let Some(old_id) =
                    self.tile_to_subtexture_id.insert(index, id)
                {
                    // This could happen if the menu changes. In the case of an
                    // existing SubTextureID at this location which has an
                    // associated SubTexture, we free the SubTexture.
                    if let Some(old) = self.subtexture_id_to_subtexture
                        [old_id.index() as usize]
                        .take()
                    {
                        self.atlas.free(old)
                    }
                    self.subtexture_id_to_tile[old_id.index() as usize] = None;
                }

                // Update the mapping from SubTextureID to Tile index and store
                // the lease.
                self.subtexture_id_to_tile[id.index() as usize] = Some(index);
                self.subtexture_id_to_subtexture[id.index() as usize] =
                    Some(sub_texture);
            }
            Err(e) => {
                log::error!("Could not put image `{label}` in atlas: {e}")
            }
        }
    }

    /// Called on exit.
    pub(crate) fn on_exit(&mut self) {
        // The image loading thread needs to be joined before we exit.
        self.load_queue.send(None).ok();
        self.load_thread.take().map(|thread| thread.join().ok());

        // SubTextures release their atlas layers on drop, so there is nothing
        // else to do here.
    }

    pub(crate) fn on_cursor_moved(
        &mut self,
        _device_id: DeviceId,
        _position: LogicalPosition<f32>,
        speed: f64,
        delta_y: f64,
        config: &wgpu::SurfaceConfiguration,
    ) {
        if !self.visible {
            return;
        }

        self.speed.push(speed);

        if self.mouse_down {
            // Drag scroll 1:1 with the cursor. `camera_y_offset` is in the
            // same pre-aspect-ratio units as the tile offsets (2.0 units
            // across the window width), so a pixel delta maps through the
            // window width, not height.
            self.camera_y_offset -=
                (delta_y * 2.0 / config.width as f64) as f32;
            self.clamp_scroll_and_follow();

            log::info!("Cursor speed: {}", self.speed.average());
        }
    }

    pub(crate) fn on_touchpad_magnify(
        &mut self,
        _device_id: DeviceId,
        delta: f64,
        phase: TouchPhase,
    ) {
        log::debug!("Touchpad magnify: {:?}", delta);
        match phase {
            TouchPhase::Started => {
                // When zooming in, we want to maintain focus on the selected
                // tile.
                // FIXME(mdegans): Focus is correct but the animation gets
                // faster and faster the more one progresses down the menu
                // (because the columns change which causes a larger change
                // in tile position the more there are).
                self.focus = FocusOn::Selected;
                // We want to turn zoom snapping off since otherwise it will
                // "fight" the user input.
                self.zoom_snap = false;
            }
            TouchPhase::Moved => {
                self.set_edge_length(self.uniform.edge_length + delta as f32);
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                // On release, we snap to the closest zoom.
                self.zoom_index = self.closest_zoom().0;
                self.zoom_snap = true;
            }
        }
    }

    pub(crate) fn on_touch(&self, touch: &winit::event::Touch) {
        log::debug!("Touch: {:?}", touch);
    }

    pub(crate) fn on_mouse_input(
        &mut self,
        _device_id: DeviceId,
        state: ElementState,
        button: MouseButton,
    ) {
        if !self.visible {
            return;
        }

        match (state, button) {
            (ElementState::Pressed, MouseButton::Left) => {
                self.mouse_down = true;
                // Focus should be on nothing since otherwise the animation
                // will "fight" the user.
                self.focus = FocusOn::Nothing;
            }
            (ElementState::Released, MouseButton::Left) => {
                self.mouse_down = false;
                // Focus on the selected tile.
                self.focus = FocusOn::Selected;
            }
            _ => {}
        }
    }

    // Closest tile to the center of the screen.
    pub(crate) fn closest_row_tile_index(&self) -> u16 {
        let border = (WGSL_BOUNDS.width() % self.uniform.edge_length)
            // the +1.0 is for the final border, since n_borders = n_cols + 1
            / (self.n_cols as f32 + 1.0);
        let target_row = ((self.camera_y_offset + border)
            / (self.uniform.edge_length + border))
            .round() as u16;

        (target_row * self.n_cols as u16)
            .saturating_add(self.n_cols.into())
            .min(self.menu.children.len() as u16)
    }

    /// On click, activate the tile at the position.
    pub(crate) fn on_click(
        &mut self,
        _device: DeviceId,
        position: LogicalPosition<f32>,
        config: &wgpu::SurfaceConfiguration,
    ) {
        // Translate the position to WGPU coordinates.
        let wgpu_pos = vec2 {
            data: [
                (position.x as f32 / config.width as f32) * 2.0 - 1.0,
                -((position.y as f32 / config.height as f32) * 2.0 - 1.0),
            ],
            state: std::marker::PhantomData::<state::Good>,
        };

        log::info!("Clicked: ({:?})", wgpu_pos);

        self.activate_by_position(wgpu_pos)
    }

    pub(crate) fn on_mouse_wheel(
        &mut self,
        delta: MouseScrollDelta,
        scale_factor: f64,
        config: &wgpu::SurfaceConfiguration,
    ) {
        match delta {
            MouseScrollDelta::LineDelta(_right, down) => {
                self.camera_y_offset -= down / 256.0 * scale_factor as f32;
                // TODO(mdegans): `right` might move the selection left or
                // right. There is also no reason we can't do a horizontal
                // orientation as well with some transition effects.
            }
            MouseScrollDelta::PixelDelta(physical_position) => {
                let pos: LogicalPosition<f32> =
                    physical_position.to_logical(scale_factor);

                self.camera_y_offset -= (pos.y / config.height as f32) * 2.0;
            }
        };

        self.clamp_scroll_and_follow();
    }

    /// Clamp `camera_y_offset` to the end of the menu and move the selection
    /// along with the scroll. Common tail of the wheel and drag scroll paths.
    fn clamp_scroll_and_follow(&mut self) {
        let border = (WGSL_BOUNDS.width() % self.uniform.edge_length)
            / (self.n_cols as f32 + 1.0);

        let lower_limit = (self.uniform.edge_length + border)
            * (self.menu.children.len() / self.n_cols as usize) as f32
            + border;

        self.camera_y_offset = self.camera_y_offset.min(lower_limit);

        // This makes it so when we scroll, the selection follows, leaving a
        // trail because of the fade effect. The selection change must not
        // re-arm the camera ease (`on_selection_change` sets
        // `FocusOn::Selected`), or it fights the user mid-drag — snapping
        // resumes on release, when `on_mouse_input` restores focus.
        let focus = self.focus;
        let column = self.selected_tile % self.n_cols as u16;
        let row_offset = self.closest_row_tile_index();
        self.select_by_tile(row_offset + column);
        self.focus = focus;
    }

    /// Update the menu. This should be called once per frame.
    pub fn update(&mut self, queue: &wgpu::Queue) {
        if self.update_animation() {
            // Buffers need to be updated.
            self.update_uniform(queue);
            self.update_instances(queue);
        }
    }

    /// Set the edge length (zoom, more or less)
    pub fn set_edge_length(&mut self, len: f32) {
        self.uniform.edge_length = len.min(1.0).max(0.25);
        // Anytime the edge length changes, the number of columns also changes.
        self.n_cols = ((2.0 / self.uniform.edge_length) as u32 as u8)
            .min(8)
            .max(2);
    }

    /// Update animation one tick. Returns true if there is any visibility left
    /// and buffers need to be updated.
    // FIXME: the speed of these animations depends on the display refresh. If
    // vsync is off, the animation may be unusably fast. If vsync is on, the
    // animation may be too slow. A timer would be the obvious fix, but there
    // would be pacing issues. What we can do is guess at the refresh rate and
    // use that to calculate the animation speed. Generally, the refresh rate is
    // a multiple of 12 or 15. So we can guess at the refresh rate and calculate
    // the animation speed based on that. We already keep the fps so finding
    // whatever value is closest to that should be easy. NOTE(medegans): So,
    // before this was in the vertex shader but since there are only ever 256
    // instances, it's probably better to do it on the CPU. My decision was
    // mostly guided over readability and the ease of debugging, but it's
    // possible that this is faster. I don't know. In any case, I don't think
    // this will ever be a bottleneck.
    //
    // TODO(mdegans): I make an assumption above and it should be tested. It may
    // be some platforms might perform better with the animation in the vertex
    // shader. I don't think it matters. Low priority.
    pub fn update_animation(&mut self) -> bool {
        // Fade in/out
        if self.visible {
            if self.uniform.visibility < 1.0 {
                // Fading in
                let mut inverse = 1.0 - self.uniform.visibility;
                inverse *= 0.9;
                self.uniform.visibility = 1.0 - inverse;
                debug_assert!(self.uniform.visibility >= 0.0);
            }
            // Fully visible.
        } else {
            if self.uniform.visibility > 0.0 {
                // Fading out
                self.uniform.visibility *= 0.9;
                debug_assert!(self.uniform.visibility <= 1.0);
            } else {
                // No visibility left. The menu is invisible. There is nothing
                // to animate so we can return right here.
                return false;
            }
        }

        // Zoom snap animation.
        if self.zoom_snap {
            let (closest_zoom_index, closest_zoom) = self.closest_zoom();

            // The target zoom is the closest zoom interval.
            let target_zoom = if self.zoom_index == closest_zoom_index {
                // The target is unchanged.
                closest_zoom
            } else {
                // Otherwise, we want to snap to the closest zoom interval. This
                // can happen when touchpad zooming. Otherwise the animation
                // will "fight" the user's attempt to zoom.
                self.zoom_intervals[self.zoom_index]
            };

            // Each tick the edge length gets closer to the target zoom.
            self.set_edge_length(
                ((self.uniform.edge_length * 15.0) + target_zoom) / 16.0,
            );
        }

        // The target tile to center on.
        let target_tile: u16 = match self.focus {
            FocusOn::Selected => (self.selected_tile / self.n_cols as u16)
                // This puts the tile closer to the center of the screen and it
                // works at all zoom levels. It's not centered, but centered
                // doesn't look as nice.
                .saturating_sub(
                    self.n_cols.ilog2().saturating_sub(1).try_into().unwrap(),
                ),
            FocusOn::Nothing => {
                // Don't move the camera, so we skip the rest of the function.
                // We do still need to update, so we return true.
                return true;
            }
        };

        let border = (WGSL_BOUNDS.width() % self.uniform.edge_length)
            / (self.n_cols as f32 + 1.0);
        let target_offset =
            (self.uniform.edge_length + border) * target_tile as f32;

        // Each tick we get closer to the target position.
        self.camera_y_offset =
            ((self.camera_y_offset * 15.0) + target_offset) / 16.0;

        // Buffers need to be updated.
        true
    }

    /// Update the uniform buffer.
    pub fn update_uniform(&mut self, queue: &wgpu::Queue) {
        queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::cast_slice(&[self.uniform]),
        );
    }

    /// Update the tile instances.
    fn update_instances(&mut self, queue: &wgpu::Queue) {
        // The start child index of the sliding window of 256 instances is the
        // closest tile to the center of the screen minus 127.
        let start = self.closest_row_tile_index().saturating_sub(127);
        let end = start
            .saturating_add(255)
            .min(self.menu.children.len().try_into().unwrap());
        debug_assert!(end - start <= u8::MAX as u16);

        // Clear any stale instances outside of the sliding window. This is only
        // needed at the end. Otherwise there are visual artifacts at the end of
        // the menu.
        for instance in &mut self.instances[(end - start) as usize..] {
            *instance = Instance::default();
        }

        // Infinite grid iterator starting at the start.
        let offsets_x_y = WGSL_BOUNDS
            .grid(self.uniform.edge_length, start)
            .map(|bbx| bbx.min);

        // The tiles in the menu starting at the start of the sliding window. We
        // also zip the tiles with the offsets since we need both.
        let tiles = self.menu.children[start as usize..end as usize].iter_mut();
        let tiles_offsets_x_y = tiles.zip(offsets_x_y);

        // Enumerate the instances and tiles, since we need their indices.
        let enumerated_instances =
            (1..u8::MAX).zip(self.instances.iter_mut().skip(1));
        let enumerated_tiles = (start..end).zip(tiles_offsets_x_y);

        // Update the <= 256 instances with their corresponding tile and offset.
        for (
            (instance_index, instance),
            (tile_index, (tile, tile_offset_x_y)),
        ) in enumerated_instances.zip(enumerated_tiles)
        {
            // If the tile has an icon, we should load it.
            if let Some(data) = tile.icon() {
                // If there is already a SubTextureID for this tile, we don't
                // need to do anything. In fact if we do, it will cause a
                // panic.
                if let Some(id) = self.tile_to_subtexture_id.get(&tile_index) {
                    log::debug!("Already loaded: {:?}:{:?}", tile, id);
                } else {
                    let image = image::load_from_memory(data).unwrap();
                    log::info!("Loading: {:?}", tile);

                    match self
                        .atlas
                        .put_image(image, Some(format!("{tile:?}").into()))
                    {
                        Ok(sub_texture) => {
                            let id = sub_texture.id();
                            log::info!(
                                "Put image: {:?}:{:?}",
                                id.index(),
                                tile
                            );
                            self.tile_to_subtexture_id.insert(tile_index, id);
                            self.subtexture_id_to_tile
                                [id.index() as usize] = Some(tile_index);
                            self.subtexture_id_to_subtexture
                                [id.index() as usize] = Some(sub_texture);
                        }
                        Err(e) => {
                            // There wasn't enough space in the atlas. This
                            // shouldn't happen since there is enough space for
                            // 255 images.
                            panic!(
                                "Not enough space in atlas for image: {tile:?}: {e}"
                            );
                        }
                    }
                }
            }
            // If the tile is an image tile and not already in the atlas (or
            // being loaded), get it there.
            if let Tile::Image { image, uri } = tile {
                if !self.tile_to_subtexture_id.contains_key(&tile_index)
                    && !self.pending_loads.contains(&tile_index)
                {
                    if let Some(image) = image.take() {
                        // The tile has a cached image; put it in the atlas
                        // directly.
                        match self
                            .atlas
                            .put_image(image, Some(uri.clone().into()))
                        {
                            Ok(sub_texture) => {
                                let id = sub_texture.id();
                                self.tile_to_subtexture_id
                                    .insert(tile_index, id);
                                self.subtexture_id_to_tile
                                    [id.index() as usize] = Some(tile_index);
                                self.subtexture_id_to_subtexture
                                    [id.index() as usize] = Some(sub_texture);
                            }
                            Err(e) => {
                                panic!(
                                    "Not enough space in atlas for image: {uri:?}: {e}"
                                );
                            }
                        }
                    } else {
                        // Submit the uri to the load queue. On wasm there is
                        // no load thread, so this fails and the tile keeps its
                        // solid color. The pending marker is still inserted so
                        // we don't retry (and re-warn) every frame.
                        self.pending_loads.insert(tile_index);
                        if let Err(e) = self
                            .load_queue
                            .send(Some((tile_index, Uri(uri.clone()))))
                        {
                            log::warn!("Image loading unavailable: {e}");
                        }
                    }
                }
            }

            // Update the mapping of instance index to tile index.
            self.instance_to_tile[instance_index as usize] = tile_index;

            // Point the instance at the tile's atlas layer, or at the reserved
            // blank (transparent black) layer if the tile has no image, so
            // only the tile's solid color shows. Atlas writes are synchronous,
            // so a mapped id is always renderable.
            instance.layer = self
                .tile_to_subtexture_id
                .get(&tile_index)
                .map_or(atlas::BLANK_LAYER as u32, |id| id.index() as u32);

            // Update the instance position offset.
            instance.offset_x_y.data[0] = tile_offset_x_y[0];
            instance.offset_x_y.data[1] = (tile_offset_x_y[1]
                + self.camera_y_offset)
                * self.uniform.aspect_ratio;

            // Set the color of the tile.
            instance.color = tile.color();

            // The `highlight` is added to the color.
            // TODO overlay the highlight on top of the image. Add will cause
            // clipping, although we might allow it on HDR displays.
            let highlight = &mut self.highlight[instance_index as usize];

            // Set the highlight of the tile.
            if self.selected_tile != tile_index {
                // Not selected, fade out.
                *highlight *= 0.9;
            } else {
                // Selected, set to 0.25
                *highlight = 0.5;
            }

            // Add the highlight to the color.
            instance.color.data[0] += *highlight;
            instance.color.data[1] += *highlight;
            instance.color.data[2] += *highlight;
        }

        queue.write_buffer(
            &self.instance_buffer,
            0,
            bytemuck::cast_slice(&self.instances),
        );
    }

    // Zoom in until wrap around.
    pub fn zoom_in(&mut self) {
        self.zoom_index = (self.zoom_index + 1) % self.zoom_intervals.len();
        log::info!(
            "Zoom index: {:?} ({:?})",
            self.zoom_index,
            self.zoom_intervals[self.zoom_index]
        )
    }

    // Zoom out until wrap around.
    pub fn zoom_out(&mut self) {
        self.zoom_index = (self.zoom_index + self.zoom_intervals.len() - 1)
            % self.zoom_intervals.len();
        log::info!(
            "Zoom index: {:?} ({:?})",
            self.zoom_index,
            self.zoom_intervals[self.zoom_index]
        )
    }

    /// Get the closest zoom interval index and value (edge length) to the
    /// current.
    fn closest_zoom(&self) -> (usize, f32) {
        self.zoom_intervals.iter().enumerate().fold(
            (0, self.zoom_intervals[0]),
            |(closest_i, closest_len), (i, len)| {
                if (self.uniform.edge_length - closest_len).abs()
                    > (self.uniform.edge_length - len).abs()
                {
                    (i, *len)
                } else {
                    (closest_i, closest_len)
                }
            },
        )
    }

    /// Toggle the menu.
    pub fn toggle(&mut self) {
        self.visible = !self.visible;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FocusOn {
    Nothing,
    Selected,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_menu() {
        let menu = Menu::new("Test Menu")
            .add_menu(
                Menu::new("Submenu 1")
                    .add_spacer(Bounds::default())
                    .add_menu(Menu::new("Submenu 2")),
            )
            .add_spacer(Bounds::default())
            .add_command(
                "Test Command",
                "test.png",
                "test",
                vec!["arg1", "arg2"],
            );

        let toml = menu.to_toml();
        let menu2 = Menu::from_toml(&toml);
        assert_eq!(menu, menu2);
    }
}
