use std::marker::PhantomData;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::geometry::point::vec4;

use super::{Menu, PathBuf};

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[derive(Default, Debug, PartialEq, PartialOrd)]
pub enum Tile {
    /// Empty menu item. Takes up one tile.
    #[default]
    Spacer,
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
    /// Color tile. Takes up one tile.
    #[cfg_attr(feature = "serde", serde(untagged))]
    Color {
        /// The color of the spacer.
        color: vec4<f32>,
    },
    #[cfg_attr(feature = "serde", serde(untagged))]
    /// Menu tile.
    Menu {
        /// The menu to open.
        menu: Menu,
    },
}

impl Tile {
    pub fn color(&self) -> vec4<f32> {
        match self {
            Tile::Color { color } => *color,
            _ => vec4 {
                data: [0.0, 0.0, 0.0, 1.0],
                state: PhantomData,
            },
        }
    }
}
