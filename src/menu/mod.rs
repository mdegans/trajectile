use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;
use winit::event::VirtualKeyCode;

use std::{borrow::Cow, path::PathBuf};

pub mod tile;
pub use tile::Tile;

use crate::{
    geometry::{point::vec2, BBox},
    model::vertex::Instance,
    object::state::{self},
};

/// These are the snap points for tile edge length. The edge length will
/// gravitate away from these values towards the interval of these values.
/// This affects zooming and an animation.
const SCALE_SNAP_POINTS: [f32; 6] = [
    0.125,
    0.333333333,
    0.41666666666666663,
    0.5,
    // Hail Satan!
    0.666666666, // Should be enough precision for anyone.
    1.0,
];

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
#[derive(Debug, PartialEq, PartialOrd)]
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

    /// Add a spacer to the menu.
    pub fn add_spacer(mut self) -> Self {
        self.children.push(Tile::Spacer);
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

pub struct MenuScreen<S> {
    /// Current number of columns.
    pub(crate) n_cols: u32,
    pub(crate) scroll_offset: f32,
    pub(crate) menu: Menu,
    pub(crate) uniform: MenuUniform,
    pub(crate) uniform_buffer: wgpu::Buffer,
    pub(crate) visible: bool,
    pub(crate) instances: [crate::model::vertex::Instance; 256],
    pub(crate) instance_buffer: wgpu::Buffer,
    pub(crate) selected: u32,
    pub(crate) snap_to_selected: bool,
    /// The snap points for the current edge length (tile size). This is used to
    /// snap the edge length to the closest snap point. They are the intervals
    /// between [`SCALE_SNAP_POINTS`].
    snap_point_intervals: Vec<f32>,
    state: std::marker::PhantomData<S>,
}

impl MenuScreen<state::Inexistent> {
    pub fn new(menu: Menu, device: &wgpu::Device) -> MenuScreen<state::Render> {
        let uniform = MenuUniform::DEFAULT;
        let uniform_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("menu uniform buffer"),
                contents: bytemuck::cast_slice(&[uniform]),
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST,
            });

        let instances = [Instance::zeroed(); 256];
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

        MenuScreen {
            scroll_offset: 0.0,
            menu,
            n_cols: (2.0 / uniform.edge_length) as u32,
            uniform,
            uniform_buffer,
            instances,
            selected: 0,
            snap_to_selected: true,
            snap_point_intervals,
            instance_buffer,
            visible: true,
            state: std::marker::PhantomData::<state::Render>,
        }
    }
}

impl MenuScreen<state::Render> {
    /// Navigate the menu. Returns true if a selection has changed.
    pub fn navigate(&mut self, code: VirtualKeyCode) {
        if matches!(code, VirtualKeyCode::Escape) {
            self.toggle();
            return;
        }

        if !self.visible {
            return;
        }

        let old = self.selected;
        match code {
            VirtualKeyCode::Up => {
                self.selected = self.selected.wrapping_sub(self.n_cols);
            }
            VirtualKeyCode::Down => {
                self.selected = self.selected + self.n_cols;
            }
            VirtualKeyCode::Left => {
                self.selected = self.selected.wrapping_sub(1);
            }
            VirtualKeyCode::Right => {
                self.selected = self.selected + 1;
            }
            _ => {}
        };

        self.selected %= 256;

        if old != self.selected {
            self.on_selection_change();
        }
    }

    /// Called when the selection changes.
    fn on_selection_change(&mut self) {
        // This is the previous frame's offset, which is actually what we want
        // since the mouse position is off by a frame as well. They are both
        // N-1, so it works out.
        let bbox = self.selected_plane_bbox();

        // Turn snapping on.
        self.snap_to_selected = true;

        log::info!(
                "Selection changed: (selectio, bbox, y_offset) ({:#?}, {:#?}, {:#?})",
                self.selected,
                bbox,
                self.scroll_offset,
            );
    }

    /// Update the uniform buffer if self.visible is true and the menu is
    /// not entirely transparent.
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

    /// Updates the [`Self::uniform`] of the grid.
    pub fn update_uniform(&mut self, queue: &wgpu::Queue) {
        queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::cast_slice(&[self.uniform]),
        );
    }

    /// Updates the [`Self::plane_offsets`] of the grid.
    ///
    /// This is called once and only once per-frame in render. It updates the
    /// plane offsets, which is the only part of the window state that isn't
    /// always up-to-date.
    ///
    /// # Panics
    /// if any of the panic conditions for [`BBox::try_layout_grid_positions`]
    /// are met or the input would result in an invalid [`BBox`] (e.g. min >
    /// max, NaN, Infinity, zero area, etc).
    fn update_instances(&mut self, queue: &wgpu::Queue) {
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

        let offset_x_y: [vec2<f32>; 256] = WINDOW_BOUNDS
            .try_layout_grid_positions(
                self.uniform.edge_length,
                self.scroll_offset,
                self.uniform.aspect_ratio,
            )
            // We want to panic if the failure conditions for
            // try_layout_grid_positions are met.
            .unwrap();

        for (i, (instance, offset_x_y)) in (0..=u8::MAX)
            .zip(self.instances.iter_mut().zip(offset_x_y.into_iter()))
        {
            instance.offset_x_y = offset_x_y;
            instance.offset_u_v.data[0] = 1.0 / 16.0 * f32::from(i % 16u8);
            instance.offset_u_v.data[1] = 1.0 / 16.0 * f32::from(i / 16u8);

            if i != self.selected as u8 {
                instance.color.data[0] *= 0.95;
                instance.color.data[1] *= 0.95;
                instance.color.data[2] *= 0.95;
            } else {
                // Selected instance. Highlight it and set alpha to 1.0.
                instance.color.data[0] = 0.25;
                instance.color.data[1] = 0.25;
                instance.color.data[2] = 0.25;
                instance.color.data[3] = 1.0;
            }
        }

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
        self.n_cols =
                // 2.0 because it's the width of the window in
                // normalized device coordinates.
                (2.0 / self.uniform.edge_length) as u32;

        // This snaps the "camera" to the target tile. This works at all zoom
        // levels.
        if self.snap_to_selected {
            // Ok, so the target position for the "camera" is the edge length
            // * row of the selected tile.
            let row = (self.selected / self.n_cols)
                // This puts the tile closer to the center of the screen and it
                // works at all zoom levels.
                .saturating_sub(self.n_cols.ilog2().saturating_sub(1));
            // So this is the same formula used in bbox::try_layout... It might
            // be better for that function to return the border.
            let border =
                (2.0 % self.uniform.edge_length) / (self.n_cols as f32 + 1.0);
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

    /// Get the positional offset of the selected plane. This may be off by a
    /// frame if [`update_plane_offsets`] has not yet been called.
    // TODO(mdegans): Make y center of the screen gravitate towards this plane
    // when scrolling. Otherwise the selected plane can be off screen.
    pub fn selected_plane_offset(&self) -> vec2<f32> {
        self.instances[self.selected as usize].offset_x_y
    }

    /// Get the bounds of the selected plane. A [`BBox`] has a handy `contains`n
    /// method that can be used to query whether, say, a cursor position is
    /// within the bounds of the selected plane.
    ///
    /// # Panics
    /// If the selected plane is out of bounds.
    pub fn selected_plane_bbox(&self) -> BBox<state::Good, f32, 2> {
        let min = self.selected_plane_offset();
        let max = [
            min[0] + self.uniform.edge_length,
            min[1] + self.uniform.edge_length,
        ]
        .try_into()
        .unwrap();

        BBox::from_min_max(min, max).unwrap()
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
                    .add_spacer()
                    .add_menu(Menu::new("Submenu 2")),
            )
            .add_spacer()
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
