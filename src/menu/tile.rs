use crate::model::texture::atlas;

use super::{Deserialize, Menu, PathBuf, Serialize};

pub const WGPU_FORMAT: wgpu::TextureFormat =
    wgpu::TextureFormat::Rgba8UnormSrgb;
pub const HEIGHT: u32 = 256;
pub const WIDTH: u32 = 256;

pub const MAX_TILES: usize = 64;

#[derive(Default, Debug, Serialize, Deserialize, PartialEq, PartialOrd)]
pub enum Tile {
    /// Empty menu item. Takes up one tile.
    #[default]
    Spacer,
    /// Menu tile.
    Menu {
        /// The menu to open.
        menu: Menu,
    },
    /// Rom tile.
    Rom {
        /// The title of the menu item.
        title: String,
        /// The path to the rom.
        rom: PathBuf,
    },
    /// Launch an executable. Not available on web.
    #[cfg(not(target_arch = "wasm32"))]
    #[cfg(feature = "command")]
    Command {
        /// The title of the menu item.
        title: String,
        /// Optional icon.
        icon: PathBuf,
        /// The command to execute.
        exe: PathBuf,
        /// The arguments to pass to the command.
        args: Vec<PathBuf>,
    },
}

pub(crate) enum TileState<T: 'static> {
    Unloaded,
    Loading,
    Cpu {
        image: crate::model::texture::Texture,
    },
    Gpu {
        image: Option<crate::model::texture::Texture>,
        texture: atlas::SubTexture<T>,
    },
}
