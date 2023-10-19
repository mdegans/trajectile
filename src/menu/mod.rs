use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use std::path::PathBuf;

pub mod tile;
pub use tile::{TextSubsystem, TextSubsystemOptions, Tile};

use crate::object::state;

/// A [`Menu`] is a collection of [`Tile`]s, some of which may be sub[`Menu`]s.
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Default, Debug, PartialEq, PartialOrd)]
pub struct Menu {
    /// The title of the menu.
    pub title: String,
    /// The tiles in the menu and their preferred order.
    pub children: Vec<Tile>,
}

impl Menu {
    /// Create a new menu.
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            ..Default::default()
        }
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

struct MenuScreen<S: state::State> {
    root: Option<Menu>,
    state: std::marker::PhantomData<S>,
}

impl<S: state::State> MenuScreen<S> {}

impl MenuScreen<state::Inexistent> {
    pub fn new() -> MenuScreen<state::Initial> {
        MenuScreen {
            root: None,
            state: std::marker::PhantomData,
        }
    }

    pub fn load(&mut self, menu: Menu) -> MenuScreen<state::Initial> {
        todo!()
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
        println!("{}", toml);
        let menu2 = Menu::from_toml(&toml);
        assert_eq!(menu, menu2);
    }
}
