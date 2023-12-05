use std::marker::PhantomData;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use winit::event_loop::EventLoopProxy;

use crate::{
    geometry::{
        point::{vec2, vec4},
        BBox,
    },
    object::state,
};

use super::{Menu, PathBuf};

const EXIT_256_PNG: &[u8] = include_bytes!("../../assets/exit_256.png");

/// `Bounds` in [`Tile`]s in the X and Y directions.
#[derive(Debug, PartialEq, PartialOrd)]
#[cfg_attr(feature = "serde", derive(Serialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub struct Bounds(BBox<state::Good, u8, 2>);
impl Default for Bounds {
    fn default() -> Self {
        Self(BBox {
            min: vec2 {
                data: [0, 0],
                state: PhantomData,
            },
            max: vec2 {
                data: [1, 1],
                state: PhantomData,
            },
        })
    }
}

#[derive(Debug, thiserror::Error)]
#[error("maximum `bounds` of a `spacer` is 8x8")]
struct OutOfBounds;

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for Bounds {
    fn deserialize<D>(deserializer: D) -> Result<Bounds, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let (min, max) = <(vec2<u8>, vec2<u8>)>::deserialize(deserializer)?;
        for (_, max) in min.iter().zip(max.iter()) {
            if max > &8 {
                return Err(serde::de::Error::custom(OutOfBounds));
            }
        }
        Ok(Self(
            BBox::from_min_max(min, max).map_err(serde::de::Error::custom)?,
        ))
    }
}

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[derive(Default, Debug, PartialEq, derive_more::IsVariant)]
pub enum Tile {
    /// Exit the [`App`].
    ///
    /// [`App`]: crate::app::App
    #[default]
    Exit,
    /// A [`Spacer`] is empty space.
    Spacer { bounds: Bounds },
    /// Image tile. Takes up one tile.
    Image {
        /// URI to the image. On native, this may be a `file://` URI.
        uri: String,
        /// Loaded image on CPU.
        #[cfg_attr(feature = "serde", serde(skip))]
        image: Option<image::DynamicImage>,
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
    pub const fn color(&self) -> vec4<f32> {
        match self {
            Tile::Color { color } => *color,
            Tile::Exit => vec4 {
                data: [0.0, 0.0, 0.0, 1.0],
                state: PhantomData,
            },
            _ => vec4 {
                data: [0.0, 0.0, 0.0, 1.0],
                state: PhantomData,
            },
        }
    }

    /// Fires an event when the tile is activated (by clicking or tapping or
    /// whatever)
    pub(crate) fn on_activate<T>(
        &self,
        proxy: EventLoopProxy<crate::app::CrateEvent<T>>,
    ) where
        T: 'static,
    {
        match self {
            Tile::Exit => {
                proxy.send_event(crate::app::CrateEvent::Exit).ok();
            }
            #[cfg(all(not(target_arch = "wasm32"), feature = "command"))]
            Tile::Command { exe, args, .. } => {
                proxy
                    .send_event(crate::app::CrateEvent::LaunchCommand {
                        exe: exe.clone(),
                        args: args.clone(),
                    })
                    .ok();
            }
            Tile::Menu { menu: _ } => todo!("submenu support"),
            Tile::Color { .. } | Tile::Image { .. } | Tile::Spacer { .. } => {}
        }
    }

    /// Set the [`image::DynamicImage`] on the [`Tile::Image`]. If the tile is
    /// not an [`Tile::Image`], this does nothing and the image is dropped.
    pub fn set_image(&mut self, img: image::DynamicImage) {
        match self {
            Tile::Image { image, .. } => {
                *image = Some(img);
            }
            _ => {}
        }
    }

    /// Image data for the tile. If the tile is not an [`Tile::Image`], this
    /// returns `None` since image data is loaded lazily. Size of the image is
    /// 256x256. Returned data is compressed.
    pub fn icon(&self) -> Option<&[u8]> {
        match self {
            Tile::Exit => Some(EXIT_256_PNG),
            _ => None,
        }
    }
}
