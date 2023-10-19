use std::char::MAX;
use std::mem::MaybeUninit;

use bytemuck::{Pod, Zeroable};

use glyphon::{
    Attrs, Buffer, Color, Family, FontSystem, Metrics, RenderError, Resolution,
    Shaping, SwashCache, TextArea, TextAtlas, TextBounds, TextRenderer,
};

use image::{ImageBuffer, ImageError, ImageResult, Rgba};
use wgpu::{Device, MultisampleState, Queue, TextureFormat};

use super::{Deserialize, Menu, PathBuf, Serialize};

pub const CASCADIA_CODE: &[u8] = include_bytes!("../asset/CascadiaMono.ttf");
pub const WGPU_FORMAT: wgpu::TextureFormat =
    wgpu::TextureFormat::Rgba8UnormSrgb;
pub const HEIGHT: u32 = 256;
pub const WIDTH: u32 = 256;
pub const DEFAULT_FONT: &'static [u8] = CASCADIA_CODE;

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

use super::state;

pub struct TextSubsystemOptions {
    pub width: f32,
    pub height: f32,
    pub metrics: Metrics,
}

impl TextSubsystemOptions {
    pub fn build(
        self,
        device: &Device,
        queue: &Queue,
        format: TextureFormat,
    ) -> TextSubsystem<state::Initial> {
        TextSubsystem::new(device, queue, format, self)
    }
}

/// A [`TextSubsystem`] encapsulates the state of the text rendering system.
///
/// The following class invariants are maintained:
/// * The dimensions of each buffer in the [`Good`] state may never be 0.0 in
///  either dimension.
///
/// [`Good`]: state::Ready
pub struct TextSubsystem<S: state::State> {
    font_system: FontSystem,
    /// Cache for rasterizing with a "Swash Scaler".
    cache: SwashCache,
    /// A cache of rasterized glyphs.
    atlas: TextAtlas,
    /// Uses cached glyphs to render text into a render pass.
    text_renderer: TextRenderer,
    /// Ring buffer of text buffers. The index of the tile is the index of the
    /// buffer.
    buffers: [Buffer; MAX_TILES],
    /// The position of each tile.
    position: [(f32, f32); MAX_TILES],
    /// The scale of each tile.
    scale: [f32; MAX_TILES],
    /// The bounds of each tile.
    bounds: [TextBounds; MAX_TILES],
    /// The text color of each tile.
    color: [Color; MAX_TILES],
    /// The current state of the subsystem. This is used to maintain class
    /// invariants so the struct can never be in an invalid state.
    state: std::marker::PhantomData<S>,
}

/// A TextSubsystem before it has been initialized.
///
/// This code is adapted from the glyphon example.
impl TextSubsystem<state::Inexistent> {
    pub fn new(
        device: &Device,
        queue: &Queue,
        format: TextureFormat,
        options: TextSubsystemOptions,
    ) -> TextSubsystem<state::Initial> {
        // Set up text renderer
        let mut atlas = TextAtlas::new(device, queue, format);
        let mut font_system = FontSystem::new();

        let cache = SwashCache::new();
        let text_renderer = TextRenderer::new(
            &mut atlas,
            device,
            MultisampleState::default(),
            None,
        );

        // Safety: There isn't a safe way to do this, but Buffer doesn't
        // implement Copy so it can't initialize the array. This is safe
        // because the array is initialized completely before it's used.
        // It's also not possible for the initialization to fail unless
        // the system is out of memory, in which case the program will
        // crash anyway.
        let mut buffers: [MaybeUninit<Buffer>; MAX_TILES] =
            unsafe { MaybeUninit::uninit().assume_init() };

        for buffer in &mut buffers {
            buffer.write(Buffer::new(&mut font_system, options.metrics));
        }

        // by this point buffers is initialized, so it's safe to transmute it.
        let buffers: [Buffer; MAX_TILES] =
            unsafe { std::mem::transmute::<_, [Buffer; MAX_TILES]>(buffers) };
        // now buffers is initialized, so it's safe to use and drop.

        // These are all copy, so initialization is safe and easy.
        let position = [(0.0, 0.0); MAX_TILES];
        let scale = [1.0; MAX_TILES];
        let bounds = [TextBounds::default(); MAX_TILES];
        let color = [Color::rgba(0, 0, 0, 0); MAX_TILES];

        TextSubsystem {
            cache,
            atlas,
            text_renderer,
            position,
            scale,
            bounds,
            color,
            buffers,
            font_system,
            state: std::marker::PhantomData::<state::Initial>,
        }
    }
}

impl TextSubsystem<state::Initial> {
    fn get_ready(self) -> Result<TextSubsystem<state::Good>, Self> {
        // check the size of the buffers and ensure none are 0, since this
        // causes a panic in the text renderer.
        if self
            .buffers
            .iter()
            .any(|b| b.size().0 == 0.0 || b.size().1 == 0.0)
        {
            return Err(self);
        } else {
            return Ok(TextSubsystem {
                cache: self.cache,
                atlas: self.atlas,
                text_renderer: self.text_renderer,
                position: self.position,
                scale: self.scale,
                bounds: self.bounds,
                color: self.color,
                buffers: self.buffers,
                font_system: self.font_system,
                state: std::marker::PhantomData::<state::Good>,
            });
        }
    }
}

/// Marks an object as resizable.
pub trait Resizable {}
impl Resizable for TextSubsystem<state::Initial> {}
impl Resizable for TextSubsystem<state::Good> {}

impl<S> TextSubsystem<S>
where
    Self: Resizable,
    S: state::State,
{
    /// Set the text of the buffer at the given index.
    pub fn set_text(
        &mut self,
        index: usize,
        text: &str,
        attrs: Attrs,
        shaping: Shaping,
    ) {
        self.buffers[index].set_text(
            &mut self.font_system,
            text,
            attrs,
            shaping,
        );
    }

    /// Set the dimensions of the text buffer and rewrap the text until it
    /// would scroll.
    pub fn set_size_one(&mut self, index: usize, width: f32, height: f32) {
        debug_assert!(width != 0.0 && height != 0.0);
        self.buffers[index].set_size(&mut self.font_system, width, height);
        self.buffers[index].shape_until_scroll(&mut self.font_system);
    }

    /// Set the dimensions of all the text buffers and rewrap the text until it
    /// would scroll.
    pub fn set_size_all(&mut self, width: f32, height: f32) {
        for i in 0..MAX_TILES {
            self.set_size_one(i, width, height);
        }
    }
}

impl TextSubsystem<state::Good> {
    /// Prepares the text areas for rendering.
    pub fn prepare(
        &mut self,
        device: &Device,
        queue: &Queue,
    ) -> Result<(), glyphon::PrepareError> {
        self.text_renderer.prepare(
            device,
            queue,
            &mut self.font_system,
            &mut self.atlas,
            glyphon::Resolution {
                width: WIDTH,
                height: HEIGHT,
            },
            self.buffers.iter().enumerate().filter_map(|(i, b)| {
                if b.redraw() {
                    let (left, top) = self.position[i];
                    Some(TextArea {
                        buffer: b,
                        left: left,
                        top: top,
                        scale: self.scale[i],
                        bounds: self.bounds[i],
                        default_color: self.color[i],
                    })
                } else {
                    None
                }
            }),
            &mut self.cache,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_text_subsystem() {
        use super::*;

        let options = TextSubsystemOptions {
            width: 256.0,
            height: 256.0,
            metrics: Metrics {
                font_size: 16.0,
                line_height: 1.0,
            },
        };

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            dx12_shader_compiler: Default::default(),
        });

        let adapter = futures::executor::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                compatible_surface: None,
                force_fallback_adapter: false,
            },
        ))
        .unwrap();

        let (device, queue) =
            futures::executor::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    features: wgpu::Features::empty(),
                    limits: if cfg!(target_arch = "wasm32") {
                        wgpu::Limits::downlevel_webgl2_defaults()
                    } else {
                        wgpu::Limits::default()
                    },
                    label: None,
                },
                None,
            ))
            .unwrap();

        let format = TextureFormat::Rgba8UnormSrgb;

        let attrs = Attrs::new();
        let shaping = Shaping::Basic;

        let subsystem = TextSubsystem::new(&device, &queue, format, options);

        let mut subsystem = match subsystem.get_ready() {
            Ok(_) => {
                panic!("expected subsystem to be in an invalid state.")
            }
            Err(mut subsystem) => {
                // this is expected since some of the buffers are zero-sized
                // and the text renderer panics if it's given a zero-sized
                // float value.
                subsystem.set_size_all(256.0, 256.0);
                match subsystem.get_ready() {
                    Ok(subsystem) => subsystem,
                    Err(_) => {
                        panic!("failed to initialize text subsystem.");
                    }
                }
            }
        };

        // We only ever get to this point if we're in a good state and that's
        // ensured at compile time. It isn't possible to call `prepare` if
        // the subsystem is not `Ready`.
        subsystem.prepare(&device, &queue).unwrap();
    }
}
