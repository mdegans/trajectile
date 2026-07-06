use std::{borrow::Cow, time::Instant};

use winit::{
    dpi::PhysicalPosition,
    event::Touch,
    event_loop::{ControlFlow, EventLoop, EventLoopProxy},
};

use crate::{
    input::detect_click_flick_drag_drop,
    menu::MenuScreen,
    model::texture::atlas::{self},
    object::state,
    window::Window,
    Menu,
};

/// The [`App`] event type where T is the user event type when
/// [`App::with_user_event`] is used.
#[derive(Debug)]
pub(crate) enum CrateEvent<T: 'static> {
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
    /// An [`image::Image`] has been loaded for a tile id as u16.
    ImageLoaded {
        /// The tile index that requested the image.
        index: u16,
        /// The [`image::DynamicImage`] that was loaded.
        image: image::DynamicImage,
        /// The label for the image. This is used for debugging.
        label: Cow<'static, str>,
    },
    /// An [`atlas::SubTexture`] has been freed. It may be reused or sent to the
    /// [`atlas::Atlas`] for reuse. A SubTexture may not be dropped or it will
    /// cause a panic, so you must call [`atlas::SubTexture::release`] when you
    /// are done with it. It is easiest to just store these in a [`Vec`].
    SubTextureReleased { sub_texture: atlas::SubTexture<T> },
    /// [`App`] handles this by routing it to the [`atlas::Atlas`].
    SubTextureWrite {
        /// The [`atlas::SubTexture`] that will be written to.
        sub_texture: atlas::SubTexture<T>,
        /// The image to write to the [`atlas::SubTexture`].
        image: image::DynamicImage,
    },
    /// [`SubTexture`] has been loaded. This is sent from the [`atlas::Atlas`]
    /// when a [`SubTexture`] has sucessfully written to.
    SubTextureReady {
        /// The [`atlas::SubTexture`] that was written to.
        sub_texture: atlas::SubTexture<T>,
        /// The [`image::DynamicImage`] that was copied to the
        /// [`atlas::SubTexture`].
        image: image::DynamicImage,
    },
    #[cfg(not(target_arch = "wasm32"))]
    #[cfg(feature = "command")]
    /// Launch a command.
    LaunchCommand {
        /// The command to execute.
        exe: std::path::PathBuf,
        /// The arguments to pass to the command.
        args: Vec<std::path::PathBuf>,
    },
    /// App Event.
    AppEvent {
        /// The user event.
        event: Event<T>,
    },
}

/// Public event type.
#[derive(Debug)]
pub enum Event<T> {
    /// Redraw event. The user should handle this by redrawing anything that
    /// needs to be redrawn. This is called once per frame after all other
    /// events have been handled.
    Redraw,
    /// Input event.
    Input { input: InputEvent },
    /// Custom user event.
    UserEvent {
        /// The user event.
        event: T,
    },
}

/// Input event type.
#[derive(Debug)]
pub enum InputEvent {
    /// Raw [`DeviceEvent`].
    ///
    /// [`DeviceEvent`]: winit::event::DeviceEvent
    DeviceEvent {
        device_id: winit::event::DeviceId,
        event: winit::event::DeviceEvent,
    },
    /// Keyboard input event. When the menu is open, this is handled by the menu
    /// and not forwarded to the user.
    KeyboardInput {
        device_id: winit::event::DeviceId,
        event: winit::event::KeyEvent,
        is_synthetic: bool,
    },
    /// Mouse button event. When the menu is open, this is handled by the menu.
    MouseInput {
        device_id: winit::event::DeviceId,
        state: winit::event::ElementState,
        button: winit::event::MouseButton,
    },
    /// Mouse wheel event. When the menu is open, this is handled by the menu.
    MouseWheel {
        device_id: winit::event::DeviceId,
        delta: winit::event::MouseScrollDelta,
        phase: winit::event::TouchPhase,
    },
    /// Modifiers changed. When the menu is open, this is handled by the menu.
    ModifiersChanged {
        modifiers: winit::keyboard::ModifiersState,
    },
}

/// Main entrypoint for the app.
// TODO: add a `run_with` method that takes a user callback to handle AppEvents.
pub struct App<T>
where
    T: 'static,
{
    state: AppState<T>,
    window: Window<T>,
    event_loop: EventLoop<CrateEvent<T>>,
}

/// The state of the app, both [`persistent`]` and [`ephemeral`]`.
///
/// [`persistent`]: PersistentAppState
/// [`ephemeral`]: EphemeralAppState
struct AppState<T: 'static> {
    persistent: PersistentAppState,
    ephemeral: EphemeralAppState<T>,
}

/// Persistent state of the app. We want to load and save config, menu, etc.
#[derive(Debug)]
struct PersistentAppState {
    // /// Main Menu.
    // menu: Option<MenuScreen<state::Good, T>>,
}

/// Ephermal state of the app.
struct EphemeralAppState<T: 'static> {
    /// A channel to send user events to the event loop. This is passed to the
    /// user event handler and wraps a [`Proxy`].
    ///
    /// [`Proxy`]: winit::event_loop::EventLoopProxy
    channel: Channel<T>,
    /// Background image.
    background: Background,
}

pub struct Background {
    image: image::DynamicImage,
    updated: bool,
}

impl Background {
    pub fn new() -> Self {
        Self {
            image: image::RgbaImage::new(256, 256).into(),
            updated: true,
        }
    }

    pub fn write_to<F>(&mut self, f: F)
    where
        F: FnOnce(&mut image::DynamicImage),
    {
        f(&mut self.image);
        self.updated = true;
    }

    pub(crate) fn handle_update<T>(
        &mut self,
        queue: &wgpu::Queue,
        sub_texture: &atlas::SubTexture<T>,
        atlas: &atlas::Atlas<T>,
    ) {
        if self.updated {
            self.updated = false;
            atlas.write_to_subtexture(queue, sub_texture, &self.image);
        }
    }
}

impl<T> AppState<T> {
    /// Handle an [`AppEvent`]. Window events are forwarded to
    /// [`WindowState::on_window_event`]. This is the core main loop.
    ///
    /// If there be blocking, start looking here. It's one of these fuckers
    /// below.
    /// Returns the [`ControlFlow`] to set, or `None` if the event loop should
    /// exit (`ControlFlow::Exit` no longer exists in winit 0.30; the caller
    /// must call `ActiveEventLoop::exit` instead).
    pub fn on_crate_event(
        &mut self,
        window: &mut Window<T>,
        instant: Instant,
        crate_event: CrateEvent<T>,
    ) -> Option<ControlFlow> {
        match crate_event {
            CrateEvent::AppEvent { .. } => {
                panic!("UserEvent should be handled by `App::run`")
            }
            CrateEvent::ImageLoaded {
                index,
                image,
                label,
            } => {
                window.menu_screen.on_image_loaded(index, image, label);
            }
            CrateEvent::SubTextureReleased { .. }
            | CrateEvent::SubTextureWrite { .. } => {
                window
                    .menu_screen
                    .atlas
                    .handle_event(&window.queue, crate_event);
            }
            CrateEvent::SubTextureReady { sub_texture, image } => {
                window.menu_screen.on_sub_texture_ready(sub_texture, image);
            }
            CrateEvent::Stroke { device_id, stroke } => {
                // This can never infinite loop because this function call can
                // never ever return a Stroke event variant. It saves a trip
                // through the event loop, which could introduce latency to our
                // input.
                return self.on_crate_event(
                    window,
                    instant,
                    detect_click_flick_drag_drop(device_id, stroke),
                );
            }
            CrateEvent::Click {
                device_id,
                position,
            } => {
                window.menu_screen.on_click(
                    device_id,
                    position.to_logical(window.scale_factor),
                    &window.config,
                );
                log::info!(
                    "Click event at position (physical, logical): ({:?}, {:?})",
                    position,
                    position.to_logical::<f32>(window.scale_factor)
                );
            }
            CrateEvent::Flick {
                device_id: _,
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
            CrateEvent::DragDrop {
                device_id: _,
                from,
                to,
            } => {
                log::info!("DragDrop event from {from:?} to {to:?}.");
            }
            #[cfg(not(target_arch = "wasm32"))]
            #[cfg(feature = "command")]
            CrateEvent::LaunchCommand { exe, args } => {
                log::info!("LaunchCommand event for exe: {:?} {:?}", exe, args);
            }
            CrateEvent::Exit => {
                log::debug!("Exit event");

                window.menu_screen.on_exit();

                // TODO: The user should handle this event. User wants to exit.
                // TODO: Save the app state.

                return None;
            }
        };

        Some(ControlFlow::Wait)
    }
}

/// A channel to send user events to the event loop. This is cheap to clone and
/// can be sent to other threads. Events will be received unless the event loop
/// has exited, in which case there is a logic error and some thread has
/// outlived the event loop, which must live in the main thread.
#[derive(Debug, Clone)]
pub struct Channel<T: 'static> {
    inner: EventLoopProxy<CrateEvent<T>>,
}

impl<T> Channel<T> {
    pub fn send_event(&self, user_event: T) {
        self.inner
            .send_event(CrateEvent::AppEvent {
                event: Event::UserEvent { event: user_event },
            })
            .ok();
    }
}

impl<T> App<T> {
    /// Create a new [`App`] with no user data and a default event type.
    pub async fn new() -> Result<App<()>, Box<dyn std::error::Error>> {
        App::<()>::with_user_event().await
    }

    /// Create a new [`App`] from a [`Menu`].
    pub async fn from_menu(
        menu: Menu,
    ) -> Result<Self, Box<dyn std::error::Error>>
    where
        T: Send,
    {
        let event_loop =
            EventLoop::<CrateEvent<T>>::with_user_event().build()?;
        #[allow(deprecated)]
        let winit_window = event_loop.create_window(
            winit::window::Window::default_attributes()
                .with_title("Trajectile"),
        )?;
        let window_state =
            Window::new(menu, winit_window, event_loop.create_proxy()).await?;

        Ok(Self {
            state: AppState {
                persistent: PersistentAppState {},
                ephemeral: EphemeralAppState {
                    channel: Channel {
                        inner: event_loop.create_proxy(),
                    },
                    background: Background::new(),
                },
            },
            event_loop,
            window: window_state,
        })
    }

    /// Get a mutable reference to the [`MenuScreen`].
    pub fn menu(&mut self) -> &mut MenuScreen<state::Render, T> {
        &mut self.window.menu_screen
    }

    /// Create a new [`App`] with a custom user event type.
    pub async fn with_user_event() -> Result<Self, Box<dyn std::error::Error>>
    where
        T: Send,
    {
        let event_loop =
            EventLoop::<CrateEvent<T>>::with_user_event().build()?;
        #[allow(deprecated)]
        let window = event_loop.create_window(
            winit::window::Window::default_attributes()
                .with_title("Trajectile"),
        )?;
        let window_state =
            Window::new(Menu::default(), window, event_loop.create_proxy())
                .await?;

        App::from_loop_and_window(event_loop, window_state)
    }

    /// Create a new [`App`] from a [`Window`].
    pub fn from_window_state(
        window_state: Window<T>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let event_loop =
            EventLoop::<CrateEvent<T>>::with_user_event().build()?;
        Self::from_loop_and_window(event_loop, window_state)
    }

    /// Create a new [`App`] from a [`winit::window::Window`]. This is the only
    /// entrypoint that works on web.
    pub async fn from_winit(
        winit_window: winit::window::Window,
    ) -> Result<Self, Box<dyn std::error::Error>>
    where
        T: Send,
    {
        let event_loop =
            EventLoop::<CrateEvent<T>>::with_user_event().build()?;

        #[cfg(target_arch = "wasm32")]
        {
            // Winit prevents sizing with CSS, so we have to set
            // the size manually when on web.
            use winit::dpi::PhysicalSize;
            winit_window.set_inner_size(PhysicalSize::new(450, 400));

            use winit::platform::web::WindowExtWebSys;
            web_sys::window()
                .and_then(|win| win.document())
                .and_then(|doc| {
                    let dst = doc.get_element_by_id("wasm-example")?;
                    let canvas = web_sys::Element::from(winit_window.canvas());
                    dst.append_child(&canvas).ok()?;
                    Some(())
                })
                .expect("Couldn't append canvas to document body.");
        }

        let window = Window::new(
            Menu::default(),
            winit_window,
            event_loop.create_proxy(),
        )
        .await?;

        Self::from_loop_and_window(event_loop, window)
    }

    /// Create a new [`App`] from an [`EventLoop`] and a [`WindowState`].
    pub(crate) fn from_loop_and_window(
        event_loop: EventLoop<CrateEvent<T>>,
        window_state: Window<T>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self {
            state: AppState {
                persistent: PersistentAppState {},
                ephemeral: EphemeralAppState {
                    channel: Channel {
                        inner: event_loop.create_proxy(),
                    },
                    background: Background::new(),
                },
            },
            event_loop,
            window: window_state,
        })
    }

    /// `run` the event loop in the current thread. This hijacks the thread.
    ///
    ///
    ///
    /// [`Proxy`]: https://docs.rs/winit/0.22.2/winit/event_loop/struct.EventLoopProxy.html
    pub async fn run<F>(mut self, mut user_event_handler: F) -> !
    where
        F: 'static
            + FnMut(
                Event<T>,
                &mut Channel<T>,
                &mut MenuScreen<state::Render, T>,
                &mut Background,
            ),
    {
        cfg_if::cfg_if! {
            if #[cfg(target_arch = "wasm32")] {
                std::panic::set_hook(Box::new(console_error_panic_hook::hook));
                console_log::init_with_level(log::Level::Warn).expect("Couldn't initialize logger");
            } else {
                env_logger::init();
            }
        }

        // Run the event loop. `EventLoop::run` is deprecated in winit 0.30 in
        // favor of `run_app`, but we keep the closure-based event loop.
        #[allow(deprecated)]
        self.event_loop
            .run(move |event, elwt| {
                let event_instant = Instant::now();

                // handle and dispatch events. `None` means exit.
                let control_flow: Option<ControlFlow> = match event {
                    winit::event::Event::UserEvent(crate_event) => {
                        match crate_event {
                            CrateEvent::AppEvent { event } => {
                                user_event_handler(
                                    event,
                                    &mut self.state.ephemeral.channel,
                                    &mut self.window.menu_screen,
                                    &mut self.state.ephemeral.background,
                                );
                                Some(ControlFlow::Wait)
                            }
                            _ => self.state.on_crate_event(
                                &mut self.window,
                                event_instant,
                                crate_event,
                            ),
                        }
                    }
                    winit::event::Event::DeviceEvent { device_id, event } => {
                        user_event_handler(
                            Event::Input {
                                input: InputEvent::DeviceEvent {
                                    device_id,
                                    event,
                                },
                            },
                            &mut self.state.ephemeral.channel,
                            &mut self.window.menu_screen,
                            &mut self.state.ephemeral.background,
                        );
                        Some(ControlFlow::Wait)
                    }
                    winit::event::Event::WindowEvent {
                        window_id,
                        event:
                            winit::event::WindowEvent::RedrawRequested,
                    } => {
                        let _ = window_id;
                        // Call the user event handler with a redraw event.
                        user_event_handler(
                            Event::Redraw,
                            &mut self.state.ephemeral.channel,
                            &mut self.window.menu_screen,
                            &mut self.state.ephemeral.background,
                        );

                        if !elwt.exiting() {
                            // Update background.
                            self.state.ephemeral.background.handle_update(
                                &self.window.queue,
                                // If exit has been triggered, the subtexture may
                                // not exist and this call will cause a panic. This
                                // is why we check to see if Exit has been triggered
                                // before calling... This could be designed better.
                                // FIXME: find a better way to do this.
                                &self
                                    .window
                                    .menu_screen
                                    .background_sub_texture(),
                                &self.window.menu_screen.atlas,
                            );
                        }

                        // we don't count this as an event for the purposes of
                        // updating last_update (because it would cause an infinite
                        // loop)
                        //
                        // Here is the only place we render, and only if the window
                        // isn't occluded. The render call decides the control flow.
                        Some(self.window.render(event_instant))
                    }
                    winit::event::Event::WindowEvent { window_id, event } => {
                        if self.window.menu_screen.visible {
                            self.window.on_window_event(
                                event_instant,
                                window_id,
                                event,
                            );
                        } else {
                            match event {
                                // TODO:
                                winit::event::WindowEvent::MouseInput {
                                    device_id,
                                    state,
                                    button,
                                    ..
                                } => {
                                    user_event_handler(
                                        Event::Input {
                                            input: InputEvent::MouseInput {
                                                device_id,
                                                state,
                                                button,
                                            },
                                        },
                                        &mut self.state.ephemeral.channel,
                                        &mut self.window.menu_screen,
                                        &mut self.state.ephemeral.background,
                                    );
                                }
                                winit::event::WindowEvent::MouseWheel {
                                    device_id,
                                    delta,
                                    phase,
                                    ..
                                } => {
                                    user_event_handler(
                                        Event::Input {
                                            input: InputEvent::MouseWheel {
                                                device_id,
                                                delta,
                                                phase,
                                            },
                                        },
                                        &mut self.state.ephemeral.channel,
                                        &mut self.window.menu_screen,
                                        &mut self.state.ephemeral.background,
                                    );
                                }
                                winit::event::WindowEvent::KeyboardInput {
                                    device_id,
                                    event,
                                    is_synthetic,
                                } => {
                                    user_event_handler(
                                        Event::Input {
                                            input: InputEvent::KeyboardInput {
                                                device_id,
                                                event,
                                                is_synthetic,
                                            },
                                        },
                                        &mut self.state.ephemeral.channel,
                                        &mut self.window.menu_screen,
                                        &mut self.state.ephemeral.background,
                                    );
                                }
                                // All other events are handled by the window state.
                                event => self.window.on_window_event(
                                    event_instant,
                                    window_id,
                                    event,
                                ),
                            }
                        }

                        // Wait for the next event.
                        Some(ControlFlow::Wait)
                    }
                    // redraw when about to wait (was `MainEventsCleared`)
                    winit::event::Event::AboutToWait => {
                        // We only want to redraw if there are no events to process.
                        // Otherwise, we'll redraw too often and it'll slow down the
                        // main loop. This right here limits the speed of the entire
                        // event loop. Otherwise the loop spins as fast as it can
                        // and consumes 100% CPU. Ask me how I know :)
                        //
                        // TL;DR: This blocks the event loop until the next event.
                        self.window.window.request_redraw();

                        // RedrawRequested should be the next event, so we'll
                        // continue to the next event.
                        Some(ControlFlow::Wait)
                    }
                    _ => Some(ControlFlow::Wait),
                };

                match control_flow {
                    Some(control_flow) => elwt.set_control_flow(control_flow),
                    // `ControlFlow::Exit` is gone in winit 0.30.
                    None => elwt.exit(),
                }
            })
            .unwrap();

        // In winit 0.28 `EventLoop::run` never returned. In winit 0.30 it
        // returns when the loop exits, so exit the process here to preserve
        // the `-> !` signature and old behavior.
        std::process::exit(0);
    }
}
