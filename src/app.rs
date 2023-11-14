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
    geometry::{
        b_box::BBox,
        point::{vec2, Point},
    },
    menu::Menu,
    model::{
        material::{Material, TileMaterial},
        mesh::{self, primitives::TILE_1X1_BLACK, HasIndexFormat},
        texture::atlas::{self},
        vertex::{DefaultInstance, DefaultVertex, HasVertexBufferLayout},
        GpuModel, HasMaterials,
    },
    object::state,
    window::WindowState,
};

/// The maximum length of a click in number of points. If the mouse is not moved
/// more than this number of events in between press and release, it's
/// considered a click.
const CLICK_MAX_LEN: usize = 20;

/// The minimum velocity in pixels per second to be considered a flick. A flick
/// is more than `CLICK_MAX_LEN` points with a velocity greater than this.
const FLICK_MIN_VELOCITY: f64 = 100000.0;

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
                window.atlas.handle_event(&window.queue, app_event);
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
