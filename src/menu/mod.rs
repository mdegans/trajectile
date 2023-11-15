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
    pub selected: u32,
    pub visibility: f32,
    pub edge_length: f32,
    pub aspect_ratio: f32,
}

impl MenuUniform {
    const DEFAULT: Self = Self::new();

    const fn new() -> Self {
        Self {
            selected: 0,
            visibility: 0.0,
            edge_length: 0.25,
            aspect_ratio: 1.0,
        }
    }
}

pub struct MenuScreen<S> {
    pub(crate) scroll_offset: f32,
    pub(crate) menu: Menu,
    pub(crate) uniform: MenuUniform,
    pub(crate) uniform_buffer: wgpu::Buffer,
    pub(crate) visible: bool,
    pub(crate) instances: [crate::model::vertex::Instance; 256],
    pub(crate) instance_buffer: wgpu::Buffer,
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

        MenuScreen {
            scroll_offset: 0.0,
            menu,
            uniform,
            uniform_buffer,
            instances,
            instance_buffer,
            visible: true,
            state: std::marker::PhantomData::<state::Render>,
        }
    }
}

impl MenuScreen<state::Render> {
    pub fn navigate(&mut self, code: VirtualKeyCode, n_cols: u32) {
        match code {
            VirtualKeyCode::Up => {
                self.uniform.selected =
                    self.uniform.selected.wrapping_sub(n_cols);
            }
            // TODO: ring buffer of buffers
            //
            // So, we're limiting to 256 now, but we'll add multiple buffers
            // of 4096 and then always be loading the adjacent buffer later
            // on. This will allow us to have a theoretically infinite
            // number of tiles. We will have a ring buffer of buffers.
            VirtualKeyCode::Down => {
                self.uniform.selected = (self.uniform.selected + n_cols) % 256;
            }
            VirtualKeyCode::Left => {
                self.uniform.selected =
                    self.uniform.selected.wrapping_sub(1) % 256;
            }
            VirtualKeyCode::Right => {
                self.uniform.selected = (self.uniform.selected + 1) % 256;
            }
            VirtualKeyCode::Escape => {
                self.toggle();
                return;
            }
            _ => {}
        }

        self.uniform.selected %= 256;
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

            if i != self.uniform.selected as u8 {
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

    /// Toggle the menu.
    pub fn toggle(&mut self) {
        self.visible = !self.visible;
    }

    /// Get the positional offset of the selected plane. This may be off by a
    /// frame if [`update_plane_offsets`] has not yet been called.
    // TODO(mdegans): Make y center of the screen gravitate towards this plane
    // when scrolling. Otherwise the selected plane can be off screen.
    pub fn selected_plane_offset(&self) -> vec2<f32> {
        self.instances[self.uniform.selected as usize].offset_x_y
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
