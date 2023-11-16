use bytemuck::{Pod, Zeroable};
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;
use winit::{
    dpi::LogicalPosition,
    event::{DeviceId, MouseScrollDelta, TouchPhase, VirtualKeyCode},
};

use std::{borrow::Cow, collections::BTreeMap, num::NonZeroU16, path::PathBuf};

pub mod tile;
pub use tile::Tile;

use crate::{
    geometry::{point::vec2, BBox},
    model::{
        texture::atlas::{self, SubTexture, SubTextureID},
        vertex::Instance,
    },
    object::state::{self},
};

use self::tile::Bounds;

/// These are the snap points for tile edge length. The edge length will
/// gravitate away from these values towards the interval of these values.
/// This affects zooming and an animation.
const SCALE_SNAP_POINTS: [f32; 6] = [
    0.125,
    0.333333333,
    0.41666666666666663,
    0.5,
    // Hail Satan!
    0.666_666_666, // Should be enough precision for anyone.
    1.0,
];

const WINDOW_BOUNDS: BBox<state::Good, f32, 2> = BBox {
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
    /// Create a new menu.
    pub fn new(title: impl Into<Cow<'static, str>>) -> Self {
        Self {
            title: title.into(),
            ..Default::default()
        }
    }

    /// Create a new main menu from `main_menu.toml`.
    #[cfg(feature = "toml")]
    pub fn new_main() -> Self {
        Self::from_toml(include_str!("main_menu.toml"))
    }

    #[cfg(all(feature = "toml", feature = "serde"))]
    pub fn to_toml(&self) -> String {
        toml::to_string(self).unwrap()
    }

    #[cfg(all(feature = "toml", feature = "serde"))]
    pub fn from_toml(toml: &str) -> Self {
        toml::from_str(toml).unwrap()
    }

    /// Add a submenu to the menu.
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
    /// Current number of columns.
    pub(crate) n_cols: u8,
    pub(crate) scroll_offset: f32,
    pub(crate) menu: Menu,
    pub(crate) uniform: MenuUniform,
    pub(crate) uniform_buffer: wgpu::Buffer,
    pub(crate) visible: bool,
    pub(crate) instances: [crate::model::vertex::Instance; 256],
    pub(crate) highlight: [f32; 256],
    /// Map of [`SubTextureID::index`] to [`SubTexture`]. If the entry for a
    /// [`SubTextureID::index`] is `None`, then the [`SubTextureID`] is not
    /// mapped to a [`SubTexture`].
    id_to_subtexture: [Option<SubTexture<T>>; 256],
    /// Map of [`SubTextureID::index`] to [`Tile`] index. If the entry for a
    /// [`SubTextureID::index`] is `None`, then the [`SubTextureID`] is not
    /// mapped to a [`Tile`].
    // None should never happen in most codepaths except when the app is
    // initializing. It should be impossible to get a None in the middle of
    // running the app. 0 is reserved for the background tile so setting it here
    // would be a logic error anyway.
    id_to_tile: [Option<core::num::NonZeroU16>; 256],
    pub(crate) tile_to_subtexture_id: BTreeMap<u16, SubTextureID>,
    pub(crate) instance_buffer: wgpu::Buffer,
    pub(crate) selected_tile: u16,
    pub(crate) center_on_selected: bool,
    /// The snap points for the current edge length (tile size). This is used to
    /// snap the edge length to the closest snap point. They are the intervals
    /// between [`SCALE_SNAP_POINTS`].
    snap_point_intervals: Vec<f32>,
    pub(crate) proxy: winit::event_loop::EventLoopProxy<crate::app::Event<T>>,
    pub(crate) load_queue: std::sync::mpsc::Sender<Option<(u16, Uri)>>,
    pub(crate) load_thread: Option<std::thread::JoinHandle<()>>,
    pub(crate) atlas: atlas::Atlas<T>,
    state: std::marker::PhantomData<S>,
}

impl<T: 'static + Send> MenuScreen<state::Inexistent, T> {
    pub fn new(
        menu: Menu,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        proxy: winit::event_loop::EventLoopProxy<crate::app::Event<T>>,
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

        // Calculate intervals between snap points.
        let snap_point_intervals = SCALE_SNAP_POINTS
            .windows(2)
            .map(|win| (win[0] + win[1]) / 2.0)
            .collect();

        let (load_queue, from_main_thread) =
            std::sync::mpsc::channel::<Option<(u16, Uri)>>();
        let to_event_loop = proxy.clone();

        let atlas = atlas::Atlas::new(&device, &queue, proxy.clone());

        let load_thread = std::thread::spawn(move || {
            // Sending `None`` into `load_queue` signals the thread to exit.
            while let Ok(Some((tile_index, uri))) = from_main_thread.recv() {
                log::info!("Loading: {:?}", uri.0);
                // TODO: proper image loading. This is not a permanant
                // substitute for proper uri parsing.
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
                    to_event_loop
                        .send_event(crate::app::Event::ImageLoaded {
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
        });

        MenuScreen {
            scroll_offset: 0.0,
            menu,
            n_cols: ((2.0 / uniform.edge_length) as u16).try_into().unwrap(),
            uniform,
            uniform_buffer,
            instances,
            selected_tile: 0,
            proxy,
            load_queue,
            load_thread: Some(load_thread),
            id_to_subtexture: std::array::from_fn(|_| None),
            id_to_tile: std::array::from_fn(|_| None),
            highlight: [0.0; 256],
            tile_to_subtexture_id: BTreeMap::new(),
            center_on_selected: true,
            snap_point_intervals,
            instance_buffer,
            visible: true,
            atlas,
            state: std::marker::PhantomData::<state::Render>,
        }
    }
}

impl<T> MenuScreen<state::Render, T> {
    /// Handle keyboard input.
    pub fn navigate(&mut self, code: VirtualKeyCode)
    where
        T: 'static,
    {
        if matches!(code, VirtualKeyCode::Escape) {
            self.toggle();
            return;
        }

        if !self.visible {
            return;
        }

        let old = self.selected_tile;
        match code {
            VirtualKeyCode::Up => {
                if self.n_cols as u16 > self.selected_tile {
                    // Wrap around to last
                    self.selected_tile =
                        (self.menu.children.len().saturating_sub(1)) as u16;
                } else {
                    self.selected_tile -= self.n_cols as u16;
                }
            }
            VirtualKeyCode::Down => {
                if self.selected_tile + self.n_cols as u16
                    >= self.menu.children.len() as u16
                {
                    // Wrap around to first
                    self.selected_tile = 0;
                } else {
                    self.selected_tile += self.n_cols as u16;
                }
            }
            VirtualKeyCode::Left => {
                if self.selected_tile != 0 {
                    self.selected_tile -= 1;
                } else {
                    // Wrap around
                    self.selected_tile = self.menu.children.len() as u16 - 1;
                }
            }
            VirtualKeyCode::Right => {
                self.selected_tile = self.selected_tile + 1;
            }
            VirtualKeyCode::Return => {
                self.menu.children[self.selected_tile as usize]
                    .on_activate(self.proxy.clone());
            }
            _ => {}
        };

        self.selected_tile %= self.menu.children.len() as u16;

        if old != self.selected_tile {
            self.on_selection_change();
        }
    }

    /// Called when the selection changes.
    fn on_selection_change(&mut self) {
        self.center_on_selected = true;

        log::info!("Selection changed: ({:#?})", self.selected_tile);
    }

    pub(crate) fn on_image_loaded(
        &mut self,
        index: u16,
        image: image::DynamicImage,
        label: Cow<'static, str>,
    ) {
        let err_label = label.clone();
        if let Ok(subtexture_id) = self.atlas.put_image(image, Some(label)) {
            if let Some(old_id) =
                self.tile_to_subtexture_id.insert(index, subtexture_id)
            {
                // This should not be possible because we remove the old id
                // before adding the new one.
                panic!(
                    "Tile {} is already assigned a subtexture: {:?}",
                    &err_label, old_id
                );
            }

            // Update the mapping from SubTextureID to Tile index.
            self.id_to_tile[subtexture_id.index() as usize] =
                NonZeroU16::new(index);
        } else {
            log::error!("Not enough space in atlas for image: {err_label}");
        }
    }

    pub(crate) fn on_sub_texture_ready(
        &mut self,
        subtexture: SubTexture<T>,
        image: DynamicImage,
    ) {
        // Index of the subtexture from 0 to 255.
        let i = subtexture.id.index() as usize;
        if let Some(old) = self.id_to_subtexture[i].replace(subtexture) {
            // This should not be possible because the atlas ensure that the
            // subtexture's ids are unique (although the id itself is copy).
            panic!("subtexture already mapped: {:?}", old.id)
        }
        // Index of the associated tile from 1 to 65535.
        let i = self.id_to_tile[i].unwrap().get() as usize;
        // TODO: This might be better off in the menu code, like much of
        // the events here. The menu also might be better off living in
        // the app state.
        self.menu
            .children
            .get_mut(i)
            .map(|tile| tile.set_image(image));
    }

    pub(crate) fn on_exit(&mut self) {
        // The image loading thread needs to be joined before we exit and
        // before the atlas is dropped.

        self.load_queue.send(None).ok();
        self.load_thread.take().map(|thread| thread.join().ok());

        // All Subtextures must return to the Atlas before we exit
        // (or else we'll panic). We need to call this directly because
        // we will not get another iteration of the event loop.
        for entry in &mut self.id_to_subtexture {
            if let Some(sub_texture) = entry.take() {
                self.atlas.free(sub_texture)
            }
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
                // we want to turn snapping on, since for the moment, we're
                // scaling around origin and the number of columns changes
                // and the y jumps and as a result the "camera" can end up in
                // the blackness of the void.
                self.center_on_selected = true;
            }
            TouchPhase::Moved => {
                let old = self.uniform.edge_length;
                self.uniform.edge_length += delta as f32;
                self.uniform.edge_length =
                    self.uniform.edge_length.min(1.0).max(0.25);
                if old != self.uniform.edge_length {
                    // This changes the number of columns. It only needs to
                    // change when the edge length changes (so far) and the edge
                    // length only changes here (so far). And in render.
                    self.n_cols =
                        // 2.0 because it's the width of the window in
                        // normalized device coordinates.
                        ((2.0 / self.uniform.edge_length) as u32).try_into().unwrap();
                    log::info!(
                        "Touchpad magnify change: Columns: {:?} Edge length; {:?}",
                        self.n_cols,
                        self.uniform.edge_length
                    );
                }
            }
            TouchPhase::Ended => {}
            TouchPhase::Cancelled => {}
        }
    }

    pub(crate) fn on_mouse_wheel(
        &mut self,
        delta: MouseScrollDelta,
        scale_factor: f64,
        config: &wgpu::SurfaceConfiguration,
    ) {
        // We should turn snapping off if the user scrolls.
        self.center_on_selected = false;

        match delta {
            MouseScrollDelta::LineDelta(_, down) => {
                self.scroll_offset -= down / 256.0 * scale_factor as f32;
            }
            MouseScrollDelta::PixelDelta(physical_position) => {
                let pos: LogicalPosition<f32> =
                    physical_position.to_logical(scale_factor);
                self.scroll_offset -= (pos.y / config.height as f32) * 2.0;
            }
        };
        self.scroll_offset = self.scroll_offset.max(0.0);
    }

    /// Update the menu. This should be called once per frame.
    pub fn update(&mut self, queue: &wgpu::Queue) {
        if self.visible {
            if self.uniform.visibility < 1.0 {
                // Fading in
                let mut inverse = 1.0 - self.uniform.visibility;
                inverse *= 0.9;
                self.uniform.visibility = 1.0 - inverse;
                debug_assert!(self.uniform.visibility > 0.0);
            }
            self.update_animation();
            self.update_uniform(queue);
            self.update_instances(queue);
        } else {
            if self.uniform.visibility > 0.0 {
                // Fading out
                self.uniform.visibility *= 0.9;
                debug_assert!(self.uniform.visibility < 1.0);
                queue.write_buffer(
                    &self.uniform_buffer,
                    0,
                    bytemuck::cast_slice(&[self.uniform]),
                );
                self.update_animation();
                self.update_uniform(queue);
                self.update_instances(queue);
            }
        }

        self.uniform.visibility = self.uniform.visibility.clamp(0.0, 1.0);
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
        // The start of the visible grid is the current tile minus 127 tiles.
        let start = self.selected_tile.saturating_sub(127);
        let mut end = start;

        // Infinite grid iterator starting at the start.
        let offsets = WINDOW_BOUNDS
            .grid(self.uniform.edge_length, start.try_into().unwrap())
            .map(|bbx| bbx.min);

        // Tiles, starting at start.
        let tiles = self.menu.children[start as usize..].iter();

        // We slide a window of 256 tiles over the grid layout by ofsetting the

        for (i, ((offset_x_y, tile), instance)) in
            (0..u8::MAX).zip(offsets.zip(tiles).zip(self.instances.iter_mut()))
        {
            end = (i as u16).wrapping_add(start);

            instance.offset_x_y.data[0] = offset_x_y[0];
            instance.offset_x_y.data[1] = (offset_x_y[1] + self.scroll_offset)
                * self.uniform.aspect_ratio;

            if let Some(id) =
                self.tile_to_subtexture_id.get(&(i as u16 + start))
            {
                // Tile has associated texture. Set the UV offset.
                instance.offset_u_v = id.uv().min;
            } else {
                // Tile has no associated texture. Set the UV offset to zero.
                instance.offset_u_v = vec2::zeroed();
            }

            // Set the color of the tile.
            instance.color = tile.color();

            let highlight = &mut self.highlight[i as usize];

            // Set the highlight of the tile.
            if self.selected_tile != (i as u16 + start) {
                // Not selected, fade out.
                *highlight *= 0.9;
            } else {
                // Selected, set to 0.25
                *highlight = 0.25;
            }

            // Add the highlight to the color.
            instance.color.data[0] += *highlight;
            instance.color.data[1] += *highlight;
            instance.color.data[2] += *highlight;
        }

        debug_assert!(end >= start);
        debug_assert!(end - start <= 255);

        queue.write_buffer(
            &self.instance_buffer,
            0,
            bytemuck::cast_slice(&self.instances),
        );
    }

    /// Update animation one tick.
    pub fn update_animation(&mut self) {
        // Cheapo animation. This snaps the edge length to the closest interval.
        let closest_edge_length =
            self.snap_point_intervals.iter().fold(0.0, |closest, len| {
                if (self.uniform.edge_length - len).abs()
                    < (self.uniform.edge_length - closest).abs()
                {
                    *len
                } else {
                    closest
                }
            });
        self.uniform.edge_length =
            ((self.uniform.edge_length * 15.0) + closest_edge_length) / 16.0;

        // columns must be updated after edge length, but before scroll offset.
        self.n_cols = ((WINDOW_BOUNDS.width() / self.uniform.edge_length)
            as u16)
            .try_into()
            .unwrap();

        // This snaps the "camera" to the target tile. This works at all zoom
        // levels.
        if self.center_on_selected {
            // Ok, so the target position for the "camera" is the edge length
            // * row of the selected tile.
            let row = (self.selected_tile / self.n_cols as u16)
                // This puts the tile closer to the center of the screen and it
                // works at all zoom levels.
                .saturating_sub(
                    self.n_cols.ilog2().saturating_sub(1).try_into().unwrap(),
                );
            // So this is the same formula used in bbox::try_layout... It might
            // be better for that function to return the border.
            let border = (WINDOW_BOUNDS.width() % self.uniform.edge_length)
                / (self.n_cols as f32 + 1.0);
            let target_offset =
                (self.uniform.edge_length + border) * row as f32;

            // This is a hacky way of doing animation that will depend on the
            // display refresh. Each iteration we get closer by a quarter of the
            // distance. It also sets the y blur to the scroll delta over the
            // previous frame.
            let mut distance = self.scroll_offset;
            self.scroll_offset =
                ((self.scroll_offset * 3.0) + target_offset) / 4.0;
            distance -= self.scroll_offset;
            self.uniform.y_blur = (distance / 2.0).abs();
        }
    }

    /// Toggle the menu.
    pub fn toggle(&mut self) {
        self.visible = !self.visible;
    }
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
