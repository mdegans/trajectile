use std::{
    collections::{hash_map, HashMap},
    time::{Duration, Instant},
};

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::{util::DeviceExt, Queue};
use winit::{
    dpi::{LogicalPosition, PhysicalPosition},
    event::{
        DeviceId, ElementState, Ime, KeyboardInput, ModifiersState,
        MouseButton, MouseScrollDelta, Touch, TouchPhase, VirtualKeyCode,
        WindowEvent,
    },
    event_loop::{ControlFlow, EventLoop, EventLoopBuilder, EventLoopProxy},
    window::{Theme, Window, WindowBuilder, WindowId},
};

use crate::{
    cursor::Cursor,
    geometry::{b_box::BBox, point::Point},
    menu::Menu,
    model::{
        material::{Material, TileMaterial},
        mesh::{self, primitives::TILE_1X1_BLACK, HasIndexFormat},
        texture::atlas::{self},
        vertex::{DefaultVertex, HasVertexBufferLayout, HasVertexFormat},
        GpuModel, HasMaterials,
    },
    object::state,
};

/// The maximum length of a click in number of points. If the mouse is not moved
/// more than this number of events in between press and release, it's
/// considered a click.
const CLICK_MAX_LEN: usize = 20;

/// The minimum velocity in pixels per second to be considered a flick. A flick
/// is more than `CLICK_MAX_LEN` points with a velocity greater than this.
const FLICK_MIN_VELOCITY: f64 = 100000.0;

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

/// The [`App`] event type where T is the user event type when
/// [`App::with_user_event`] is used.
#[derive(Debug)]
pub enum Event<T: 'static> {
    /// A request to exit the app.
    Exit,
    /// A `stroke` has been detected from [`DeviceId`].
    ///
    /// A `stroke` is just a sequence of touch events sorted by time. Mouse
    /// events are converted to touch events, so handling touch events is
    /// sufficient. Touchpad gestures are not translated to strokes.
    Stroke {
        device_id: winit::event::DeviceId,
        stroke: Vec<(Instant, Touch)>,
    },
    /// Click or tap from [`DeviceId`] at a [`PhysicalPosition`]. Any
    /// [`Clickable`] object at this position should handle the click.
    Click {
        device_id: winit::event::DeviceId,
        position: PhysicalPosition<f64>,
    },
    /// Flick from `device_id` at physical `position`. The velocity is in pixels
    /// per second. It is provided per axis for convenience.
    Flick {
        /// The device that the strike was detected on.
        device_id: winit::event::DeviceId,
        /// The PhysicalPosition of the flick. An object at this position
        /// should be flicked.
        position: PhysicalPosition<f64>,
        /// Pixels per second in the x direction.
        x_pps: f64,
        /// Pixels per second in the y direction.
        y_pps: f64,
    },
    /// Drag and drop from `device_id` from `from` to `to`.
    /// Any [`Draggable`] object at `from` should handle the drag.
    DragDrop {
        /// The device that the strike was detected on.
        device_id: winit::event::DeviceId,
        /// The PhysicalPosition of the drag start. An object at this position
        /// should be dragged.
        from: PhysicalPosition<f64>,
        /// The PhysicalPosition of the drag end. An object at this position
        /// should be dropped.
        to: PhysicalPosition<f64>,
    },
    /// An [`atlas::SubTexture`] has been freed. It may be reused or sent to the
    /// [`atlas::Atlas`] for reuse. A SubTexture may not be dropped or it will
    /// cause a panic, so you must call [`atlas::SubTexture::release`] when you
    /// are done with it. It is easiest to just store these in a [`Vec`].
    SubTextureFreed { sub_texture: atlas::SubTexture<T> },
    /// [`App`] handles this by routing it to the [`atlas::Atlas`].
    SubTextureWrite {
        sub_texture: atlas::SubTexture<T>,
        image: image::DynamicImage,
    },
    /// [`SubTexture`] has been loaded. This is sent from the [`atlas::Atlas`]
    /// when a [`SubTexture`] has sucessfully written to.
    SubTextureReady { sub_texture: atlas::SubTexture<T> },
    /// An [`Asset`] has been loaded
    // TODO:
    // AssetLoaded {
    //     /// The [`Asset`] that was loaded.
    //     Model: crate::asset::Asset,
    // },
    /// User Event.
    UserEvent {
        /// The user event.
        event: T,
    },
}

/// Main entrypoint for the app.
// TODO: add a `run_with` method that takes a user callback to handle AppEvents.
pub struct App<T>
where
    T: 'static,
{
    state: AppState<T>,
    window_state: WindowState<T>,
    event_loop: EventLoop<Event<T>>,
}

/// Persistent state of the app. We want to load and save config, menu, etc.
#[derive(Debug, Default, Serialize, Deserialize)]
struct PersistentAppState {
    /// The Menu state.
    menu: Option<Menu>,
}

/// Ephermal state of the app.
struct EphemeralAppState<T: 'static> {
    /// The event loop proxy.
    proxy: EventLoopProxy<Event<T>>,
    /// User event handlers.
    user_event_handlers: Vec<
        Box<
            dyn FnMut(
                &mut WindowState<T>,
                &mut PersistentAppState,
                Instant,
                &T,
            ) -> Option<Event<T>>,
        >,
    >,
    /// Texture [`Atlas`].
    ///
    /// [`Atlas`]: crate::model::texture::atlas::Atlas
    atlas: Option<atlas::Atlas<T>>,
}

/// Window uniforms to pass to the shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct WindowUniform {
    /// Cursor logical position.
    cursor_position: [f32; 2],
    /// This u8x4 contains the
    /// x: index of the selected tile. This should show some highlight effect.
    /// y-z: unused
    selection: u32,
    /// Blur in the y direction. This is used for motion blur.
    y_blur: f32,
    /// The touchpad pressure.
    touchpad_pressure: f32,
    /// The tile magnification scale. This is always between 0.25 and 1.0.
    /// It is also the length an edge should be in normalized coordinates.
    edge_length: f32,
    /// The aspect ratio of the window. This is x / y. The vertex shader should
    /// scale the vertex positions by this amount accordingly.
    aspect_ratio: f32,
    /// Scroll offset in pixels.
    scroll_offset: f32,
}

impl Default for WindowUniform {
    fn default() -> Self {
        Self {
            cursor_position: [0.0, 0.0],
            selection: 0,
            y_blur: 0.0,
            touchpad_pressure: 0.0,
            edge_length: 0.25,
            aspect_ratio: 1.0,
            scroll_offset: 0.0,
        }
    }
}

/// Detect a click, flick, or drag and drop from a stroke. This always returns
/// an [`AppEvent`].
fn detect_click_flick_drag_drop<T>(
    device_id: &DeviceId,
    stroke: &Vec<(Instant, Touch)>,
) -> Event<T> {
    log::info!("Stroke with {} elements detected.", stroke.len());

    let is_click = stroke.len() < CLICK_MAX_LEN;

    if is_click {
        return Event::Click {
            device_id: device_id.clone(),
            // The initial position of the stroke
            // is the position of the click.
            position: stroke[0].1.location,
        };
    } else {
        // Stroke has length. Does it have velocity at the end?
        // We only consider the last 5 points of the stroke, since
        // if it's not a click, we have at least 5 points.
        let last = stroke.last().unwrap();
        let fifth_to_last = stroke.get(stroke.len() - CLICK_MAX_LEN).unwrap();
        let duration = last.0.duration_since(fifth_to_last.0);

        let pps_x = (last.1.location.x - fifth_to_last.1.location.x)
            / duration.as_secs_f64();
        let pps_y = (last.1.location.y - fifth_to_last.1.location.y)
            / duration.as_secs_f64();

        let d = (pps_x * pps_x + pps_y * pps_y).sqrt();
        let v = d / duration.as_secs_f64();
        log::info!("Stroke velocity: {:?}", v);
        if v > FLICK_MIN_VELOCITY {
            return Event::Flick {
                device_id: device_id.clone(),
                // So, in the event of a flick of high velocity, the last
                // location isn't accurate, so we use the second to last if it
                // exists, and it must because if we're here, we have at least 5
                // points.
                //
                // This is a cheap heuristic and probably won't work as well on
                // all devices since the lag won't be the same anywhere.
                position: stroke[stroke.len() - 2].1.location,
                x_pps: pps_x,
                y_pps: pps_y,
            };
        } else {
            return Event::DragDrop {
                device_id: device_id.clone(),
                from: stroke[0].1.location,
                // unwrap can never panic here because if we have reached this
                // point we have at least CLICK_MAX_LEN points which is more
                // than 1. TODO: static assert that CLICK_MAX_LEN is more than
                // 1.
                to: stroke.last().unwrap().1.location,
            };
        }
    }
}

/// The state of the app, both [`persistent`]` and [`ephemeral`]`.
///
/// [`persistent`]: PersistentAppState
/// [`ephemeral`]: EphemeralAppState
struct AppState<T: 'static> {
    persistent: PersistentAppState,
    ephemeral: EphemeralAppState<T>,
}

impl<T> AppState<T> {
    /// Handle an [`AppEvent`]. Window events are forwarded to
    /// [`WindowState::on_window_event`]. This is the core main loop.
    ///
    /// If there be blocking, start looking here. It's one of these fuckers
    /// below.
    pub fn on_app_event(
        &mut self,
        window: &mut WindowState<T>,
        instant: Instant,
        app_event: Event<T>,
    ) -> ControlFlow {
        match app_event {
            Event::UserEvent { event } => {
                // Handle all user supplied callbacks.
                for cb in &mut self.ephemeral.user_event_handlers.iter_mut() {
                    // If the callback returns some AppEvent, we need to send
                    // it back into the main loop. This might be an
                    // AppEvent::Exit.
                    if let Some(app_event) =
                        cb(window, &mut self.persistent, instant, &event)
                    {
                        self.ephemeral.proxy.send_event(app_event).ok();
                    }
                }
            }
            Event::SubTextureFreed { .. } | Event::SubTextureWrite { .. } => {
                self.ephemeral
                    .atlas
                    .as_mut()
                    .map(|atlas| atlas.handle_event(&window.queue, app_event));
            }
            Event::SubTextureReady { sub_texture } => {
                todo!("Handle SubTextureReady");
            }
            Event::Stroke {
                ref device_id,
                ref stroke,
            } => {
                // This can never infinite loop because this function call can
                // never ever return a Stroke event variant. It saves a trip
                // through the event loop, which could introduce latency to our
                // input.
                return self.on_app_event(
                    window,
                    instant,
                    detect_click_flick_drag_drop(device_id, stroke),
                );
            }
            Event::Click {
                device_id,
                position,
            } => {
                log::info!(
                    "Click event at position (physical, logical): ({:?}, {:?})",
                    position,
                    position.to_logical::<f32>(window.scale_factor)
                );
            }
            Event::Flick {
                device_id,
                position,
                x_pps: pps_x,
                y_pps: pps_y,
            } => {
                log::info!(
                    "Flick event at position: {:?} with velocity (in pixels per second): {:?}",
                    position,
                    (pps_x, pps_y,),
                );
            }
            Event::DragDrop {
                device_id,
                from,
                to,
            } => {
                log::info!("DragDrop event from {from:?} to {to:?}.");
            }
            Event::Exit => {
                log::debug!("Exit event");

                // TODO: The user should handle this event. User wants to exit.
                // Save the app state.

                return ControlFlow::Exit;
            }
        };

        ControlFlow::Poll
    }
}

impl<T> App<T> {
    /// Create a new [`App`] with no user data and a default event type.
    pub async fn new() -> Result<App<()>, Box<dyn std::error::Error>> {
        let event_loop =
            EventLoopBuilder::<Event<()>>::with_user_event().build();
        let window = WindowBuilder::new()
            .with_title("Trajectile")
            .build(&event_loop)?;
        let window_state =
            WindowState::new(window, event_loop.create_proxy()).await?;

        App::from_loop_and_window_state(event_loop, window_state)
    }

    /// Create a new [`App`] from a [`WindowState`].
    pub fn from_window_state(
        window_state: WindowState<T>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let event_loop =
            EventLoopBuilder::<Event<T>>::with_user_event().build();
        Self::from_loop_and_window_state(event_loop, window_state)
    }

    /// Create a new [`App`] from a [`Window`]. This is the only entrypoint
    /// that works on web.
    ///
    /// This is the choice if you want to change the window title or whatever.
    ///
    /// This also works on desktop if you want to pointlessly run an async
    /// runtime on top of the existing event loop. Do start threads and use
    /// channels. Yes cleanup is a nightmare, but constant context switching is
    /// worse. Async is nice for a web server, but not for a desktop app or a
    /// game. Managing state is easier if the app is hierarchical and
    /// synchronous, using worker threads for parallelism.
    pub async fn from_window(
        window: Window,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let event_loop =
            EventLoopBuilder::<Event<T>>::with_user_event().build();

        #[cfg(target_arch = "wasm32")]
        {
            // Winit prevents sizing with CSS, so we have to set
            // the size manually when on web.
            use winit::dpi::PhysicalSize;
            window.set_inner_size(PhysicalSize::new(450, 400));

            use winit::platform::web::WindowExtWebSys;
            web_sys::window()
                .and_then(|win| win.document())
                .and_then(|doc| {
                    let dst = doc.get_element_by_id("wasm-example")?;
                    let canvas = web_sys::Element::from(window.canvas());
                    dst.append_child(&canvas).ok()?;
                    Some(())
                })
                .expect("Couldn't append canvas to document body.");
        }

        let window_state =
            WindowState::new(window, event_loop.create_proxy()).await?;

        Self::from_loop_and_window_state(event_loop, window_state)
    }

    /// Create a new [`App`] from an [`EventLoop`] and a [`WindowState`].
    pub fn from_loop_and_window_state(
        event_loop: EventLoop<Event<T>>,
        window_state: WindowState<T>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self {
            state: AppState {
                persistent: PersistentAppState::default(),
                ephemeral: EphemeralAppState {
                    proxy: event_loop.create_proxy(),
                    user_event_handlers: Vec::new(),
                    atlas: None,
                },
            },
            event_loop,
            window_state,
        })
    }

    /// `run` the event loop in the current thread. This hijacks the thread.
    ///
    ///
    ///
    /// [`Proxy`]: https://docs.rs/winit/0.22.2/winit/event_loop/struct.EventLoopProxy.html
    pub async fn run(mut self) -> ! {
        cfg_if::cfg_if! {
            if #[cfg(target_arch = "wasm32")] {
                std::panic::set_hook(Box::new(console_error_panic_hook::hook));
                console_log::init_with_level(log::Level::Warn).expect("Couldn't initialize logger");
            } else {
                env_logger::init();
            }
        }

        // Run the event loop
        self.event_loop.run(move |event, _, control_flow| {
            let event_instant = Instant::now();

            // handle and dispatch events
            *control_flow = match event {
                winit::event::Event::UserEvent(app_event) => {
                    // The app state decides whether we continue or exit.
                    self.state.on_app_event(
                        &mut self.window_state,
                        event_instant,
                        app_event,
                    )
                }
                winit::event::Event::WindowEvent { window_id, event } => {
                    // This might, in turn, generate AppEvents.
                    self.window_state.on_window_event(
                        event_instant,
                        window_id,
                        event,
                    );

                    // Wait for the next event.
                    ControlFlow::Poll
                }
                winit::event::Event::RedrawRequested(_) => {
                    // we don't count this as an event for the purposes of
                    // updating last_update (because it would cause an infinite
                    // loop)
                    //
                    // Here is the only place we render, and only if the window
                    // isn't occluded. The render call decides the control flow.
                    self.window_state.render(event_instant).unwrap()
                }
                // redraw if main events cleared
                winit::event::Event::MainEventsCleared => {
                    // We only want to redraw if there are no events to process.
                    // Otherwise, we'll redraw too often and it'll slow down the
                    // main loop. This right here limits the speed of the entire
                    // event loop. Otherwise the loop spins as fast as it can
                    // and consumes 100% CPU. Ask me how I know :)
                    //
                    // TL;DR: This blocks the event loop until the next event.
                    self.window_state.window().request_redraw();

                    // RedrawRequested should be the next event, so we'll
                    // continue to the next event.
                    ControlFlow::Poll
                }
                _ => ControlFlow::Poll,
            }
        });
    }
}

/// The state of the window and its resources, but not the app data or renderer.
///
/// This is adapted from wgpu docs.
pub struct WindowState<T: 'static> {
    surface: wgpu::Surface,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    /// Current number of columns.
    n_cols: u32,
    /// Current theme,
    theme: Theme,
    /// The current scale factor.
    scale_factor: f64,
    /// The last time input was detected.
    last_window_event: Instant,
    /// Timestamp of the last frame.
    last_frame_instant: Instant,
    /// The frame number.
    frame_num: u64,
    /// The last cursor position (physical), and the current cursor position.
    old_cursor_pos: (std::time::Instant, winit::dpi::PhysicalPosition<f64>),
    /// If the window is occluded.
    occluded: bool,
    /// If the mouse is over the window.
    mouse_over: bool,
    /// If the window has focus.
    has_focus: bool,
    /// WindowUniform on CPU side.
    window_uniform: WindowUniform,
    /// The window uniform buffer.
    window_uniform_buffer: wgpu::Buffer,
    /// Window bind group.
    window_bind_group: wgpu::BindGroup,
    /// A mapping of device IDs to strokes for each button. This is used for
    /// detecting [`AppEvent::Click`] and [`AppEvent::Flick`].
    strokes: HashMap<DeviceId, Vec<(Instant, Touch)>>,
    /// Temporary plane mesh for testing.
    gpu_plane: GpuModel<state::Good, mesh::IndexU16>,
    /// Plane ol instance transforms. These are just x, y offsets. 64 tiles is
    /// the maximum number of tiles that can fit on the screen at once. These
    /// are updated after all other work is done in the `render` function, so
    /// they maybe out of date by a frame. You can, of course, abuse this
    /// to get some interesting effects that involve adjacent frames, but
    /// that's not what this is for.
    // TODO: Infinite scroll
    // TODO: One frame motion blur the position can be known from the difference
    // between the current frame's position the previous frame's position. If
    // that position is added to the uniform buffer, the shader will have access
    // to both positions and we can do a screen space directional blur since
    // this is a 2d app and we know the direction of the motion and velocity at
    // any given time. There may be a builtin function we can use.
    plane_offsets: [crate::geometry::point::Point<state::Good, f32, 2>; 256],
    /// The snap points for the current edge length (tile size). This is used to
    /// snap the edge length to the closest snap point. They are the intervals
    /// between
    /// [`SCALE_SNAP_POINTS`].
    snap_point_intervals: Vec<f32>,
    /// Whether the 2d camera should snap to the selected tile. This turns on
    /// when a new selection is made and off when an event like flick or
    /// touch scroll warrants it, since it's fine for the selection to be
    /// off screen in many cases.
    snap_to_selected: bool,
    /// The plane_instances buffer on the GPU.
    instance_buffer: wgpu::Buffer,
    /// The renderer.
    render_pipeline: wgpu::RenderPipeline,
    /// The 2D renderer.
    proxy: EventLoopProxy<Event<T>>,
    /// The cursor. Holds the cursor position and button state.
    ///
    /// It is not guaranteed that the state of the position and the buttons
    /// are ordered, but the position and buttons themselves are atomic, so
    /// for example, the x and y position are always from the same event.
    cursor: Cursor,
    /// !!! must be last !!!
    ///
    /// Per `wgpu` docs and [rust docs], which I trust.
    /// This silly thing here must outlive everything else in this struct.
    ///
    /// "The fields of a struct are dropped in declaration order"
    ///
    /// Which is not what I expected. I expected the fields to be dropped in
    /// reverse initialization order, but that's not the case. So, the window
    /// must be last. But it makes sense since you can have any number of
    /// constructors, but only one destructor. Therefore, the destructor must
    /// be able to destroy the struct in any state, so the state cannot depend
    /// on the order of initialization. - mdegans
    ///
    /// [rust docs]: https://doc.rust-lang.org/reference/destructors.html
    window: Window,
}

impl<T> WindowState<T> {
    pub async fn new(
        window: Window,
        proxy: EventLoopProxy<Event<T>>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let size = window.inner_size();

        // The instance is a handle to our GPU
        // Backends::all => Vulkan + Metal + DX12 + Browser WebGPU
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            dx12_shader_compiler: Default::default(),
        });

        // # Safety
        //
        // The surface needs to live as long as the window that created it.
        // State owns the window so this should be safe.
        let surface = unsafe { instance.create_surface(&window) }.unwrap();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or("error requesting adapter")?;

        let (device, queue) = adapter
            .request_device(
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
            )
            .await?;

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width,
            height: size.height,
            present_mode: surface_caps.present_modes[0],
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
        };

        surface.configure(&device, &config);

        let plane = TILE_1X1_BLACK
            .clone()
            .to_model_with_material(Box::new(TileMaterial));

        let render_pipeline =
            Self::create_render_pipeline(&device, &queue, plane.materials());

        // window uninform stuff to pass some window state to the shader.
        let window_uniform = WindowUniform::default();

        let window_uniform_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Window Uniform Buffer"),
                contents: bytemuck::cast_slice(&[WindowUniform::default()]),
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST,
            });

        let window_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &render_pipeline.get_bind_group_layout(1),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: window_uniform_buffer.as_entire_binding(),
                }],
                label: Some("window_bind_group"),
            });

        // Create our instance buffer for the tile instances.
        let window_bounds = crate::geometry::b_box::BBox::from_min_max(
            [-1.0, -1.0].try_into().unwrap(),
            [1.0, 1.0].try_into().unwrap(),
        )
        .unwrap();

        let plane_instances = window_bounds
            .try_layout_grid_positions(
                window_uniform.edge_length,
                window_uniform.scroll_offset,
                window_uniform.aspect_ratio,
            )
            .unwrap();

        let instance_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Instance Buffer"),
                contents: bytemuck::cast_slice(&plane_instances),
                usage: wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::COPY_DST,
            });

        // Calculate intervals between snap points.
        let intervals = SCALE_SNAP_POINTS
            .windows(2)
            .map(|win| (win[0] + win[1]) / 2.0)
            .collect();

        Ok(Self {
            last_window_event: Instant::now(),
            surface,
            config,
            frame_num: 0,
            last_frame_instant: Instant::now() - Duration::from_secs(1),
            cursor: Cursor::default(),
            old_cursor_pos: (
                Instant::now(),
                winit::dpi::PhysicalPosition::new(0.0, 0.0),
            ),
            window_uniform,
            theme: Theme::Dark,
            strokes: HashMap::new(),
            window_bind_group,
            n_cols: (2.0 / window_uniform.edge_length) as u32,
            mouse_over: false,
            snap_point_intervals: intervals,
            occluded: false,
            has_focus: false,
            snap_to_selected: true,
            window_uniform_buffer,
            gpu_plane: plane.to_gpu(&device, &queue).unwrap(),
            plane_offsets: plane_instances,
            instance_buffer,
            queue,
            device,
            render_pipeline,
            scale_factor: window.scale_factor(),
            proxy,
            window,
        })
    }

    /// Set the theme.
    pub fn set_theme(&mut self, theme: Theme) {
        self.theme = theme;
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
    fn update_plane_offsets(&mut self) {
        const WINDOW_BOUNDS: BBox<state::Good, f32, 2> = BBox {
            min: Point {
                data: [-1.0, -1.0],
                state: std::marker::PhantomData::<state::Good>,
            },
            max: Point {
                data: [1.0, 1.0],
                state: std::marker::PhantomData::<state::Good>,
            },
        };

        self.plane_offsets = WINDOW_BOUNDS
            .try_layout_grid_positions(
                self.window_uniform.edge_length,
                self.window_uniform.scroll_offset,
                self.window_uniform.aspect_ratio,
            )
            // We want to panic if the failure conditions for
            // try_layout_grid_positions are met.
            .unwrap();
    }

    /// Get the positional offset of the selected plane. This may be off by a
    /// frame if [`update_plane_offsets`] has not yet been called.
    // TODO(mdegans): Make y center of the screen gravitate towards this plane
    // when scrolling. Otherwise the selected plane can be off screen.
    pub fn get_selected_plane_offset(&self) -> Point<state::Good, f32, 2> {
        self.plane_offsets[self.window_uniform.selection as usize]
    }

    /// Get the bounds of the selected plane. A [`BBox`] has a handy `contains`n
    /// method that can be used to query whether, say, a cursor position is
    /// within the bounds of the selected plane.
    pub fn get_selected_plane_bbox(&self) -> BBox<state::Good, f32, 2> {
        let min = self.get_selected_plane_offset();
        let max = [
            min[0] + self.window_uniform.edge_length,
            min[1] + self.window_uniform.edge_length,
        ]
        .try_into()
        .unwrap();

        BBox::from_min_max(min, max).unwrap()
    }

    /// Return an immutable reference to the underlying Window.
    pub fn window(&self) -> &Window {
        &self.window
    }

    /// Handle touch events.
    ///
    /// This is a helper function for [`on_window_event`].
    ///
    /// This is called from [`on_window_event`] when a [`WindowEvent::Touch`] is
    /// received. It is not available on Mac OS because Steve Jobs said so and
    /// his ghost haunts the halls of Apple.
    fn on_touch(&mut self, touch: Touch) {
        log::trace!("Touch event: {:?}", touch);
        match touch.phase {
            winit::event::TouchPhase::Started => {
                // There is no stroke for this device, create it.
                self.strokes
                    .get_mut(&touch.device_id)
                    .unwrap()
                    .push((Instant::now(), touch));
            }
            winit::event::TouchPhase::Moved => {
                // If there is an existing stroke, append to it.
                self.strokes
                    .get_mut(&touch.device_id)
                    .map(|stroke| stroke.push((Instant::now(), touch)));
            }
            winit::event::TouchPhase::Ended => {
                let stroke = self.strokes.remove(&touch.device_id).unwrap();
                self.proxy
                    .send_event(Event::Stroke {
                        device_id: touch.device_id,
                        stroke,
                    })
                    .ok();
            }
            winit::event::TouchPhase::Cancelled => {
                self.strokes.remove(&touch.device_id);
            }
        }
    }

    /// Handle keyboard input. This event is fired after a given key is pressed
    /// *and* released. It is a single char. It does not handle
    /// internationalization properly. For that, see [`WindowState::on_ime`].
    fn on_char(&mut self, c: char) {
        log::info!("Received character: {:?}", c);
    }

    /// This is fired on every single [`Event::WindowEvent`] and is used to
    /// manage logical window state. Here be where put pixels on the screen and
    /// handle input from the screen and the OS.'
    ///
    /// This is, hopefully organized, callback hell. It's a big match statement
    /// that calls a bunch of functions that handle the various events. It's
    /// not pretty, but it works, it's better than the alternative of a several
    /// thousand line single function. Good luck finding the missing curly brace
    /// or comma in that.
    pub fn on_window_event(
        &mut self,
        instant: Instant,
        id: WindowId,
        event: WindowEvent,
    ) {
        self.last_window_event = instant;
        match event {
            WindowEvent::ReceivedCharacter(c) => self.on_char(c),
            WindowEvent::Resized(size) => self.on_resize(size),
            // handle scale factor change
            WindowEvent::ScaleFactorChanged {
                scale_factor,
                new_inner_size,
            } => {
                self.on_scale_factor_changed(scale_factor, *new_inner_size);
            }
            WindowEvent::Moved(position) => self.on_moved(position),
            WindowEvent::Destroyed => {
                self.proxy.send_event(Event::Exit).ok();
            }
            WindowEvent::DroppedFile(path) => self.on_dropped_file(path),
            WindowEvent::HoveredFile(path) => self.on_hovered_file(Some(path)),
            WindowEvent::HoveredFileCancelled => self.on_hovered_file(None),
            WindowEvent::Focused(has_focus) => self.on_focus(has_focus),
            WindowEvent::KeyboardInput {
                device_id,
                input,
                is_synthetic,
            } => self.on_keyboard_input(device_id, input, is_synthetic),
            WindowEvent::ModifiersChanged(modifiers) => {
                self.on_modifiers_changed(modifiers)
            }
            WindowEvent::Ime(ime) => self.on_ime(ime),
            WindowEvent::CursorMoved {
                device_id,
                position,
                ..
            } => self.on_cursor_moved(device_id, instant, position),
            WindowEvent::CursorEntered { device_id } => {
                self.on_cursor_entered(device_id)
            }
            WindowEvent::CursorLeft { device_id } => {
                self.on_cursor_left(device_id)
            }
            WindowEvent::MouseWheel {
                device_id,
                delta,
                phase,
                ..
            } => self.on_mouse_wheel(device_id, delta, phase),
            WindowEvent::MouseInput {
                device_id,
                state,
                button,
                ..
            } => self.on_mouse_input(device_id, state, button),
            WindowEvent::TouchpadMagnify {
                device_id,
                delta,
                phase,
            } => self.on_touchpad_magnify(device_id, delta, phase),
            WindowEvent::SmartMagnify { device_id } => {
                self.on_smart_magify(device_id)
            }
            WindowEvent::TouchpadRotate {
                device_id,
                delta,
                phase,
            } => self.on_touchpad_rotate(device_id, delta, phase),
            WindowEvent::TouchpadPressure {
                device_id,
                pressure,
                stage,
            } => self.on_touchpad_pressure(device_id, pressure, stage),
            WindowEvent::AxisMotion {
                device_id,
                axis,
                value,
            } => self.on_axis_motion(device_id, axis, value),
            WindowEvent::Touch(touch) => self.on_touch(touch),
            WindowEvent::ThemeChanged(theme) => self.set_theme(theme),
            WindowEvent::Occluded(is_occluded) => self.on_occluded(is_occluded),
            WindowEvent::CloseRequested => {
                self.proxy.send_event(Event::Exit).ok();
            }
        };
    }

    /// Called when the scale factor changes.
    fn on_scale_factor_changed(
        &mut self,
        scale_factor: f64,
        new_inner_size: winit::dpi::PhysicalSize<u32>,
    ) {
        self.scale_factor = scale_factor;
        self.on_resize(new_inner_size);
    }

    /// Called when the window gains or loses focus.
    ///
    /// This sets `self.has_focus` and calls [`on_focus_gained`] or
    /// [`on_focus_lost`].
    ///
    /// [`on_focus_gained`]: WindowState::on_focus_gained
    /// [`on_focus_lost`]: WindowState::on_focus_lost
    fn on_focus(&mut self, has_focus: bool) {
        self.has_focus = has_focus;
        if has_focus {
            self.on_focus_gained();
        } else {
            self.on_focus_lost();
        }
    }

    /// Called when the window gains focus.
    ///
    /// This is a no-op, but anything can go here.
    fn on_focus_gained(&mut self) {
        log::info!("Window gained focus.");
    }

    /// Called when the window loses focus.
    ///
    /// This is a no-op, but anything can go here.
    fn on_focus_lost(&mut self) {
        log::info!("Window lost focus.");
    }

    /// Called when the window is moved.
    fn on_moved(&mut self, pos: PhysicalPosition<i32>) {
        // nothing to do yet
        log::info!("Window moved to {:?}", pos);
    }

    /// Called when the window is resized.
    fn on_resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        log::info!("Window resized to {:?}", new_size);

        if new_size.width > 0 && new_size.height > 0 {
            self.window_uniform.aspect_ratio =
                new_size.width as f32 / new_size.height as f32;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    /// Called when a file is dropped on the window.
    fn on_dropped_file(&mut self, path: std::path::PathBuf) {
        log::info!("File dropped: {:?}", path);
    }

    /// Called when a file is *hovered* over the window, but before it is
    /// dropped.
    fn on_hovered_file(&mut self, path: Option<std::path::PathBuf>) {
        log::info!("File hovered: {:?}", path);
    }

    /// Called on keyboard input.
    fn on_keyboard_input(
        &mut self,
        device_id: DeviceId,
        input: KeyboardInput,
        is_synthetic: bool,
    ) {
        log::info!("Keyboard input: {:?}", input);

        // Ignore synthetic events unless the feature is enabled.
        #[cfg(not(feature = "enable_synthetic"))]
        {
            if is_synthetic {
                return;
            }
        }

        match input {
            KeyboardInput {
                state: ElementState::Pressed,
                virtual_keycode: Some(code),
                ..
            } => match code {
                VirtualKeyCode::Up => {
                    self.window_uniform.selection =
                        self.window_uniform.selection.wrapping_sub(self.n_cols)
                            % 256;
                }
                // TODO: ring buffer of buffers
                //
                // So, we're limiting to 256 now, but we'll add multiple buffers
                // of 4096 and then always be loading the adjacent buffer later
                // on. This will allow us to have a theoretically infinite
                // number of tiles. We will have a ring buffer of buffers.
                VirtualKeyCode::Down => {
                    self.window_uniform.selection =
                        (self.window_uniform.selection + self.n_cols) % 256;
                }
                VirtualKeyCode::Left => {
                    self.window_uniform.selection =
                        self.window_uniform.selection.wrapping_sub(1) % 256;
                }
                VirtualKeyCode::Right => {
                    self.window_uniform.selection =
                        (self.window_uniform.selection + 1) % 256;
                }
                VirtualKeyCode::Escape => {
                    self.proxy.send_event(Event::Exit).ok();
                }
                _ => {}
            },
            _ => {}
        };

        // handle selection change
        self.on_selection_change();
    }

    /// Called when the selection changes.
    fn on_selection_change(&mut self) {
        // This is the previous frame's offset, which is actually what we want
        // since the mouse position is off by a frame as well. They are both
        // N-1, so it works out.
        let bbox = self.get_selected_plane_bbox();

        // Turn snapping on.
        self.snap_to_selected = true;

        log::info!(
            "Selection changed: (selectio, bbox, y_offset) ({:#?}, {:#?}, {:#?})",
            self.window_uniform.selection,
            bbox,
            self.window_uniform.scroll_offset,
        );
    }

    /// Called when modifier keys are pressed or released.
    fn on_modifiers_changed(&mut self, modifiers: ModifiersState) {
        log::info!("Modifiers changed: {:?}", modifiers);
    }

    /// Called on certain IME events. This is required to handle international
    /// input properly. That's a nighmare, so we'll punt on it for now.
    ///
    /// PR requests welcome.
    fn on_ime(&mut self, ime: Ime) {
        log::info!("IME event: {:?}", ime);
    }

    /// Called when the cursor enters the window.
    fn on_cursor_entered(&mut self, device_id: DeviceId) {
        log::info!("Cursor entered: {:?}", device_id);
        // there should not be a partial stroke, because we remove it
        // immeditely when the cursor leaves in `on_cursor_left`.
        debug_assert!(self.strokes.get(&device_id).is_none());
        self.mouse_over = true
    }

    /// Called when the cursor leaves the window.
    fn on_cursor_left(&mut self, device_id: DeviceId) {
        log::info!("Cursor left: {:?}", device_id);
        // If there is a partial stroke, remove it and send it as a Stroke
        // event. We want to allow strokes that terminate at the edge of the
        // window.
        match self.strokes.entry(device_id) {
            hash_map::Entry::Occupied(entry) => {
                // There is a stroke, remove it and send it as a Stroke event.
                // Strokes that end at the edge of the window are allowed.
                let stroke = entry.remove();
                self.proxy
                    .send_event(Event::Stroke { device_id, stroke })
                    .ok();
            }
            hash_map::Entry::Vacant(_) => {}
        }

        self.mouse_over = false;
    }

    /// Called when the cursor moves.
    ///
    /// This is an operating system thing, not a direct input thing. It's
    /// called when the cursor moves, even if the mouse is not over the window.
    fn on_cursor_moved(
        &mut self,
        device_id: DeviceId,
        instant: Instant,
        position: PhysicalPosition<f64>,
    ) {
        log::debug!("Cursor moved: {:?}", position);
        // Update the position of the cursor. This is an atomic cursor that is
        // safe to be shared across threads and is guaranteed to outlive all
        // other threads. It is not guaranteed that the cursor's position
        self.cursor
            .update_position(position.to_logical(self.scale_factor));

        // Update the cursor position in the window uniform. These coordinates
        // match the fragment shader's coordinate system.
        self.window_uniform.cursor_position =
            [position.x as f32, position.y as f32];

        log::debug!(
            "Cursor position: {:?}",
            self.window_uniform.cursor_position
        );

        // update cursor velocity in pixels per second
        let (old_instant, old_position) = self.old_cursor_pos;

        let mut delta_p = position;
        delta_p.x -= old_position.x;
        delta_p.y -= old_position.y;
        let delta_t = instant.duration_since(old_instant);

        self.old_cursor_pos = (instant, position);

        // euclidean distance traveled in pixels
        let distance = (delta_p.x * delta_p.x + delta_p.y * delta_p.y).sqrt();

        // todo: use distance

        match self.strokes.entry(device_id) {
            // there is no stroke for this device, ignore it.
            hash_map::Entry::Vacant(_) => {}
            // we have a stroke for this device, append to it.
            hash_map::Entry::Occupied(mut entry) => {
                log::debug!("Appending to stroke: {:?}", position);
                entry.get_mut().push((
                    Instant::now(),
                    Touch {
                        device_id,
                        phase: TouchPhase::Moved,
                        location: position,
                        force: None,
                        id: 0,
                    },
                ));
            }
        }
    }

    fn on_mouse_wheel(
        &mut self,
        device_id: DeviceId,
        delta: MouseScrollDelta,
        phase: TouchPhase,
    ) {
        log::debug!("Mouse wheel: {delta:?}");

        // We should turn snapping off if the user scrolls.
        self.snap_to_selected = false;

        match delta {
            MouseScrollDelta::LineDelta(_, down) => {
                self.window_uniform.scroll_offset -=
                    down / 256.0 * self.scale_factor as f32;
            }
            MouseScrollDelta::PixelDelta(physical_position) => {
                let pos: LogicalPosition<f32> =
                    physical_position.to_logical(self.scale_factor);
                self.window_uniform.scroll_offset -=
                    (pos.y / self.config.height as f32) * 2.0;
            }
        };
        self.window_uniform.scroll_offset =
            self.window_uniform.scroll_offset.max(0.0);
        log::debug!("Scroll offset: {:?}", self.window_uniform.scroll_offset)
    }

    fn on_mouse_input(
        &mut self,
        device_id: DeviceId,
        state: ElementState,
        button: MouseButton,
    ) {
        log::info!("Mouse input: {button:?}:{state:?}");
        match state {
            ElementState::Pressed => {
                // We fake touchpad pressure so there's a visual cue that the
                // mouse is down and it's the same as the touchpad pressure.
                self.window_uniform.touchpad_pressure = 0.25;

                // Create or append to a stroke for this device.
                self.strokes
                    .entry(device_id)
                    .or_insert_with(|| {
                        log::info!(
                            "Creating stroke for device: {:?}",
                            device_id
                        );
                        Vec::with_capacity(64)
                    })
                    .push((
                        Instant::now(),
                        Touch {
                            device_id,
                            phase: TouchPhase::Started,
                            location: self
                                .cursor
                                .position()
                                .to_physical(self.scale_factor),
                            force: None,
                            id: 0,
                        },
                    ))
            }
            ElementState::Released => {
                // We fake touchpad pressure so there's a visual cue that the
                // mouse is down and it's the same as the touchpad pressure.
                self.window_uniform.touchpad_pressure = 0.0;

                // There is a stroke for this device, remove it and send it as a
                // Stroke event.
                match self.strokes.entry(device_id) {
                    hash_map::Entry::Occupied(entry) => {
                        let stroke = entry.remove();
                        log::info!("Sending stroke with len: {}", stroke.len());
                        self.proxy
                            .send_event(Event::Stroke { device_id, stroke })
                            .ok();
                    }
                    // It's valid for this to be vacant since a stroke also ends
                    // when the cursor leaves the window, and probably some
                    // other cases.
                    hash_map::Entry::Vacant(_) => {}
                }
            }
        }
    }

    fn on_touchpad_magnify(
        &mut self,
        device_id: DeviceId,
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
                self.snap_to_selected = true;
            }
            TouchPhase::Moved => {
                let old = self.window_uniform.edge_length;
                self.window_uniform.edge_length += delta as f32;
                self.window_uniform.edge_length =
                    self.window_uniform.edge_length.min(1.0).max(0.25);
                if old != self.window_uniform.edge_length {
                    // This changes the number of columns. It only needs to
                    // change when the edge length changes (so far) and the edge
                    // length only changes here (so far). And in render.
                    self.n_cols =
                        // 2.0 because it's the width of the window in
                        // normalized device coordinates.
                        (2.0 / self.window_uniform.edge_length) as u32;
                    log::info!(
                        "Touchpad magnify change: Columns: {:?} Edge length; {:?}",
                        self.n_cols,
                        self.window_uniform.edge_length
                    );
                }
            }
            TouchPhase::Ended => {}
            TouchPhase::Cancelled => {}
        }
    }

    fn on_smart_magify(&mut self, device_id: DeviceId) {
        log::info!("Smart magnify");
    }

    fn on_touchpad_rotate(
        &mut self,
        device_id: DeviceId,
        delta: f32,
        phase: TouchPhase,
    ) {
        log::info!("Touchpad rotate: {:?}", delta);
    }

    fn on_touchpad_pressure(
        &mut self,
        device_id: DeviceId,
        pressure: f32,
        stage: i64,
    ) {
        log::info!("Touchpad (pressure, stage): ({pressure:?}, {stage:?})");
        self.window_uniform.touchpad_pressure = pressure;
    }

    fn on_axis_motion(
        &mut self,
        device_id: DeviceId,
        axis: winit::event::AxisId,
        value: f64,
    ) {
        log::info!("Axis motion: {:?}", value);
    }

    /// Called when the window is occluded.
    fn on_occluded(&mut self, occluded: bool) {
        self.occluded = occluded;
        if occluded {
            self.on_occlude();
        } else {
            self.on_reveal();
        }
    }

    /// Called when the window is occluded.
    fn on_occlude(&mut self) {
        log::info!("Window occluded");
    }

    /// Called when the window is revealed.
    fn on_reveal(&mut self) {
        log::info!("Window revealed");
    }

    /// Create the render pipeline.
    ///
    /// This initializes the render pipeline. It's called once at startup.
    fn create_render_pipeline(
        device: &wgpu::Device,
        queue: &Queue,
        materials: &[Box<dyn Material>],
    ) -> wgpu::RenderPipeline {
        // FIXME: this function needs to be refactored to support multiple
        // materials. We're slowly organizing the code around this.
        let module = materials[0].load_shader_module(device);

        // The format for the bind group layout is a slice of references to bind
        // group layouts. It only has to live until the pipeline is created, so
        // we can create a vector of references to the bind group layouts and
        // then push the window uniform bind group layout onto the end of it.
        let bind_group_layouts = materials
            .iter()
            // Right now we only support vertex colors and diffuse textures.
            .map(|material| material.diffuse_bind_group_layout(device))
            .collect::<Vec<_>>();

        let mut bind_group_layout_refs =
            bind_group_layouts.iter().collect::<Vec<_>>();

        let window_uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Window Uniform Bind Group Layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX
                        | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        bind_group_layout_refs.push(&window_uniform_bind_group_layout);

        log::debug!("Bind group layouts: {:?}", bind_group_layout_refs);

        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Render Pipeline Layout"),
                // FIXME: Generate this from the materials. This code will break
                // as soon as we add another material.
                bind_group_layouts: bind_group_layout_refs.as_slice(),
                push_constant_ranges: &[],
            });

        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Render Pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: "vs_main",
                buffers: &[
                    // Tile mesh
                    DefaultVertex::vertex_buffer_layout(),
                    // Tile instance data
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<
                            Point<state::Good, f32, 2>,
                        >() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[wgpu::VertexAttribute {
                            format: Point::<state::Good, f32, 2>::VERTEX_FORMAT,
                            offset: 0,
                            // FIXME: Put this somewhere else. Eventually we
                            // should generate the shader from the Model which
                            // contains both the mesh and the materials.
                            shader_location: 5,
                        }],
                    },
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Bgra8UnormSrgb,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
                unclipped_depth: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: Default::default(),
        })
    }

    /// Render the frame. This should be called every frame. It is blocking,
    /// so it should be called after all other events are handled. The logic
    /// is handled by the event loop and is adapted from the wgpu book.
    ///
    /// Most stuff here is temporary and will be refactored into a scene graph
    /// and material system.
    fn render(
        &mut self,
        instant: Instant,
    ) -> Result<ControlFlow, wgpu::SurfaceError> {
        if self.occluded {
            // This is a hack because while occlusion is detected propertly,
            // returning `ControlFlow::Poll` doesn't seem to yield the thread
            // for whatever reason, so the event loop spins and uses 100% CPU.
            std::thread::sleep(Duration::from_millis(100));
            // What I really want to do is block until we're revealed again,
            // but I haven't found a way to do that, but for now this is fine.
            //
            // Does not appear to wait until the next event:
            // return Ok(ControlFlow::Poll);
        }

        if self.frame_num % 120 == 0 {
            // TODO(mdegans): smooth this out, since there's a lot of jitter
            // because the clock time can dilate slighty. This will require a
            // buffer of 12 frames or so.
            let fps = (instant - self.last_frame_instant).as_secs_f64().recip();
            log::info!("FPS:{:.2}", fps);
        }

        // Cheapo animation. This snaps the edge length to the closest interval.
        let closest_edge_length =
            self.snap_point_intervals.iter().fold(0.0, |closest, len| {
                if (self.window_uniform.edge_length - len).abs()
                    < (self.window_uniform.edge_length - closest).abs()
                {
                    *len
                } else {
                    closest
                }
            });
        self.window_uniform.edge_length =
            ((self.window_uniform.edge_length * 15.0) + closest_edge_length)
                / 16.0;
        self.n_cols =
                // 2.0 because it's the width of the window in
                // normalized device coordinates.
                (2.0 / self.window_uniform.edge_length) as u32;

        // This snaps the "camera" to the target tile. This works at all zoom
        // levels.
        if self.snap_to_selected {
            // Ok, so the target position for the "camera" is the edge length
            // * row of the selected tile.
            let row = (self.window_uniform.selection / self.n_cols)
                // This puts the tile closer to the center of the screen and it
                // works at all zoom levels.
                .saturating_sub(self.n_cols.ilog2().saturating_sub(1));
            // So this is the same formula used in bbox::try_layout... It might
            // be better for that function to return the border.
            let border = (2.0 % self.window_uniform.edge_length)
                / (self.n_cols as f32 + 1.0);
            let target_offset =
                (self.window_uniform.edge_length + border) * row as f32;

            // This is a hacky way of doing animation that will depend on the
            // display refresh. Each iteration we get closer by a quarter of the
            // distance. It also sets the y blur to the scroll delta over the
            // previous frame.
            let mut distance = self.window_uniform.scroll_offset;
            self.window_uniform.scroll_offset =
                ((self.window_uniform.scroll_offset * 3.0) + target_offset)
                    / 4.0;
            distance -= self.window_uniform.scroll_offset;
            self.window_uniform.y_blur = (distance / 2.0).abs();
        }

        // This updates the offsets for the each plane's top left corner.
        self.update_plane_offsets();

        // This gets the texture that we'll render to from the surface.
        let output = self.surface.get_current_texture()?;

        // This creates a view of the texture that'll allow us to render to the
        // texture. Logically this should be somewhere else, stored with a
        // Texture, in fact the wgpu docs do that later in the tutorial. this
        // kind of balooned. This is fine. It's already better.
        // FIXME(mdegans): This should be a method on Texture which should be
        // returned from a `Node` of a `Material` or something like that. Maya
        // would be my inspiration here, but Blender has also done node based
        // materials for a while now.
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // Commands get stuffed into this, which encodes them for the GPU
        // which will get them later from the other end of the queue.
        let mut encoder = self.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("Render Encoder"),
            },
        );
        {
            // FIXME(mdegans): This belongs in a node of a material. A material
            // should be a graph of nodes. This is recycled tutorial code.
            log::debug!("Render pass");
            let mut render_pass =
                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Render Pass"),
                    color_attachments: &[Some(
                        wgpu::RenderPassColorAttachment {
                            view: &view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.0,
                                    g: 0.0,
                                    b: 0.0,
                                    a: 0.0,
                                }),
                                store: true,
                            },
                        },
                    )],
                    depth_stencil_attachment: None,
                });

            render_pass.set_pipeline(&self.render_pipeline);

            let materials = self.gpu_plane.data.materials.iter();

            // The window bind group is always the last one.
            render_pass.set_bind_group(
                materials.len().try_into().unwrap(),
                &self.window_bind_group,
                &[],
            );

            // Update the window uniform buffer on the GPU. This is a chunk of
            // data that is position independent (it's a single struct) and
            // passed to the shader.
            //
            // This is perfect for passing window state to the shader, like
            // mouse position, etc.
            let uniform_buf = &[self.window_uniform];
            let data = bytemuck::cast_slice(uniform_buf);
            self.queue
                .write_buffer(&self.window_uniform_buffer, 0, data);

            // Update instance positions

            // This is here, called at the end with `render`) because otherwise
            // it's costly to change very single time edge_length, scroll_offset
            // or aspect_ratio changes.

            self.queue.write_buffer(
                &self.instance_buffer,
                0,
                bytemuck::cast_slice(&self.plane_offsets),
            );

            // This adds a lot of command buffers to the encoder. Like most of
            // this function, this belongs in a node of a material.
            let mut bind_group_index = 0;
            let mut vertex_buffer_index = 0;
            for (gpu_mesh, material) in self
                .gpu_plane
                .data
                .meshes
                .iter()
                .zip(self.gpu_plane.data.materials.iter())
            {
                if let Some(bind_group) = &material.diffuse_bind_group {
                    render_pass.set_bind_group(
                        bind_group_index,
                        bind_group,
                        &[],
                    );
                    bind_group_index += 1;
                }
                render_pass.set_vertex_buffer(
                    vertex_buffer_index,
                    gpu_mesh.vertex_buffer.slice(..),
                );
                vertex_buffer_index += 1;

                render_pass.set_vertex_buffer(
                    vertex_buffer_index,
                    self.instance_buffer.slice(..),
                );
                vertex_buffer_index += 1;

                render_pass.set_index_buffer(
                    gpu_mesh.index_buffer.slice(..),
                    gpu_mesh.index_format(),
                );

                render_pass.draw_indexed(
                    0..gpu_mesh.n_indices.into(),
                    0,
                    0..self.plane_offsets.len().try_into().unwrap(),
                );
            }
        }

        // Submit will accept anything that implements IntoIter.
        //
        // When vsync is enabled, this will block until the next vsync.
        // Otherwise all of your fans will spin up to 100% and your laptop will
        // combust. If the main loop isn't blocked somewhere else, that is.
        self.queue.submit(std::iter::once(encoder.finish()));
        // This needs to be called after submit above. I am not really sure why.
        // the docs don't say. I think it's because the GPU is still using the
        // texture until submit is called, so we can't present it until then.
        output.present();

        self.frame_num += 1;
        self.last_frame_instant = instant;

        // We want to begin the next frame as soon as possible, so we return
        // Poll. Wait behavior is ideal, but it doesn't seem to work on my
        // Macbook Pro. It's probably a bug in winit or wgpu, or in this code
        // or in MacOS. I am pretty sure I'm not holding it wrong since I asked
        // somebody much smarter than me and they said it should work. Event
        // driven programming is hard. And fun. Mostly hard. And fun.
        //
        // FIXME: Profile with Wait vs Poll on all platforms. See what the CPU
        // usage is like. There is a speed limiter in render() that should
        // mitigate the CPU usage, but it's not perfect. Most machines will use
        // vsync anyway, so this is probably fine, but it should be addressed so
        // Wait works on all platforms without any jank. Or we set it at build
        // time per-platform with a const and a feature flag.
        //
        // My feeling is we want to poll here immediately, but everywhere else
        // we should wait. This is because we want to be able to respond to
        // events as soon as possible, but we don't want to spin the CPU. Even
        // then the more I think about it the harder it is to justify... No. We
        // absolutely start the next logical frame as soon as possible. There
        // is drawing to do and time to lose. We can't wait for the next event
        // if we're drawing even moderately expensive stuff. It'll jank.
        //
        // This is a good candidate for a feature flag. Latency-sensitive
        // applications will want to poll, but most applications will want to
        // wait. The User callback also controls this, but only for that event
        // (to ensure that if the user callback returns a new event, it's run
        // immediately, without yielding). There is a bug where we're not
        // yielding (because poll is set every time everywhere else), but I know
        // where it is and it's not here. That's not the Macbook issue, but it's
        // the reason why assignment to `control_flow` will have to change in
        // the call to `event_loop.run` way way above.
        Ok(ControlFlow::Poll)
    }
}
