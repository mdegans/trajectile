#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use super::{Menu, PathBuf};

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Default, Debug, PartialEq, PartialOrd)]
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
