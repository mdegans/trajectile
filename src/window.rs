use std::collections::{hash_map, HashMap};

use crate::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;
use winit::{
    dpi::{LogicalPosition, PhysicalPosition},
    event::{
        DeviceId, ElementState, Ime, KeyEvent, Modifiers, MouseButton,
        MouseScrollDelta, Touch, TouchPhase, WindowEvent,
    },
    event_loop::{ControlFlow, EventLoopProxy},
    keyboard::PhysicalKey,
    window::{Theme, WindowId},
};

use crate::{
    menu::{Menu, MenuScreen},
    model::{
        material::{Material, TileMaterial},
        mesh::{self, HasIndexFormat},
        vertex::{HasVertexBufferLayout, Instance, Vertex},
        GpuModel, HasMaterials,
    },
    object::state,
};

/// Window uniform to pass to the shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Uniform {
    /// Cursor logical position.
    pub(crate) cursor_position: [f32; 2],
    pub(crate) y_blur: f32,
    /// The touchpad pressure.
    pub(crate) touchpad_pressure: f32,
}

impl Default for Uniform {
    fn default() -> Self {
        Self {
            cursor_position: [0.0, 0.0],
            y_blur: 0.0,
            touchpad_pressure: 0.0,
        }
    }
}

/// The state of the window and its resources, but not the app data or renderer.
///
/// This is adapted from wgpu docs.
pub struct Window<T: 'static> {
    surface: wgpu::Surface<'static>,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) config: wgpu::SurfaceConfiguration,
    /// Current theme,
    theme: Theme,
    /// The current scale factor.
    pub(crate) scale_factor: f64,
    /// The last time input was detected.
    last_window_event: Instant,
    /// Timestamp of the last frame.
    last_frame_instant: Instant,
    /// The frame number.
    frame_num: u64,
    /// The last cursor position (physical), and the current cursor position.
    old_cursor_pos: (Instant, winit::dpi::PhysicalPosition<f64>),
    /// If the window is occluded.
    occluded: bool,
    /// If the mouse is over the window.
    mouse_over: bool,
    /// If the window has focus.
    has_focus: bool,
    /// WindowUniform on CPU side.
    pub(crate) uniform: Uniform,
    /// The window uniform buffer.
    window_uniform_buffer: wgpu::Buffer,
    /// Window bind group.
    window_bind_group: wgpu::BindGroup,
    /// A mapping of device IDs to strokes for each button. This is used for
    /// detecting [`AppEvent::Click`] and [`AppEvent::Flick`].
    strokes: HashMap<DeviceId, Vec<(Instant, Touch)>>,
    /// Temporary plane mesh for testing.
    gpu_plane: GpuModel<state::Render, mesh::IndexU16>,
    /// The renderer.
    render_pipeline: wgpu::RenderPipeline,
    /// The 2D renderer.
    pub(crate) proxy: EventLoopProxy<crate::app::CrateEvent<T>>,
    /// Menu screen.
    pub(crate) menu_screen: MenuScreen<state::Render, T>,
    /// Texture Atlas
    /// !!! must be last !!!
    //
    // Per `wgpu` docs and [rust docs], which I trust.
    // This silly thing here must outlive everything else in this struct.
    //
    // "The fields of a struct are dropped in declaration order"
    //
    // Which is not what I expected. I expected the fields to be dropped in
    // reverse initialization order, but that's not the case. So, the window
    // must be last. But it makes sense since you can have any number of
    // constructors, but only one destructor. Therefore, the destructor must
    // be able to destroy the struct in any state, so the state cannot depend
    // on the order of initialization. - mdegans
    //
    // [rust docs]: https://doc.rust-lang.org/reference/destructors.html
    pub(crate) window: std::sync::Arc<winit::window::Window>,
}

impl<T: 'static> Window<T> {
    pub(crate) async fn new(
        menu: Menu,
        winit_window: winit::window::Window,
        proxy: EventLoopProxy<crate::app::CrateEvent<T>>,
    ) -> Result<Self, Box<dyn std::error::Error>>
    where
        T: Send,
    {
        let winit_window = std::sync::Arc::new(winit_window);

        #[cfg(target_arch = "wasm32")]
        {
            // Append the winit canvas to the element matching `index.html`.
            // This must happen before sizing: a detached canvas has no
            // layout, so a size request would be lost.
            use winit::platform::web::WindowExtWebSys;
            web_sys::window()
                .and_then(|win| win.document())
                .and_then(|doc| {
                    let dst = doc.get_element_by_id("wasm-trajectile")?;
                    let canvas = web_sys::Element::from(winit_window.canvas()?);
                    dst.append_child(&canvas).ok()?;
                    Some(())
                })
                .expect("Couldn't append canvas to document body.");

            // Winit prevents sizing with CSS, so we have to set the size
            // manually when on web.
            use winit::dpi::PhysicalSize;
            let _ =
                winit_window.request_inner_size(PhysicalSize::new(450, 400));
        }

        let size = winit_window.inner_size();

        // The instance is a handle to our GPU
        // Backends::all => Vulkan + Metal + DX12 + Browser WebGPU
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        // The surface needs to live as long as the window that created it,
        // so we pass a clone of the `Arc` to the surface.
        let surface = instance.create_surface(winit_window.clone()).unwrap();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: wgpu::Features::empty(),
                required_limits: if cfg!(target_arch = "wasm32") {
                    wgpu::Limits::downlevel_webgl2_defaults()
                } else {
                    wgpu::Limits::default()
                },
                label: None,
                ..Default::default()
            })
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
            // On web the canvas may not have been laid out yet, reporting a
            // 0x0 size, and configuring a 0x0 surface is a validation error.
            // The `Resized` event that follows layout sets the real size.
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: surface_caps.present_modes[0],
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::Auto,
            desired_maximum_frame_latency: 2,
        };

        surface.configure(&device, &config);

        let plane = mesh::primitives::TILE_1X1_BLACK
            .clone()
            .to_model_with_material(Box::new(TileMaterial));

        let render_pipeline = Self::create_render_pipeline(
            &device,
            plane.materials(),
            config.format,
        );

        // window uninform stuff to pass some window state to the shader.
        let uniform = Uniform::default();
        let window_uniform_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Window Uniform Buffer"),
                contents: bytemuck::cast_slice(&[Uniform::default()]),
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST,
            });

        let mut menu_screen =
            MenuScreen::new(menu, &device, &queue, proxy.clone());
        menu_screen.uniform.aspect_ratio =
            config.width as f32 / config.height as f32;

        let window_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &render_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: window_uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: menu_screen
                            .uniform_buffer
                            .as_entire_binding(),
                    },
                ],
                label: Some("window_bind_group"),
            });

        Ok(Self {
            last_window_event: Instant::now(),
            surface,
            config,
            frame_num: 0,
            // `checked_sub` because on web the clock starts near zero, and
            // subtracting past its origin panics.
            last_frame_instant: Instant::now()
                .checked_sub(Duration::from_secs(1))
                .unwrap_or_else(Instant::now),
            old_cursor_pos: (
                Instant::now(),
                winit::dpi::PhysicalPosition::new(0.0, 0.0),
            ),
            uniform,
            theme: Theme::Dark,
            strokes: HashMap::new(),
            window_bind_group,
            mouse_over: false,
            occluded: false,
            has_focus: false,
            window_uniform_buffer,
            gpu_plane: plane
                .to_gpu(&device, &menu_screen.atlas.texture)
                .unwrap(),
            menu_screen,
            queue,
            device,
            render_pipeline,
            scale_factor: winit_window.scale_factor(),
            proxy,
            window: winit_window,
        })
    }

    /// Set the theme.
    pub fn set_theme(&mut self, theme: Theme) {
        self.theme = theme;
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
                    .send_event(crate::app::CrateEvent::Stroke {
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
        _id: WindowId,
        event: WindowEvent,
    ) {
        self.last_window_event = instant;
        match event {
            WindowEvent::Resized(size) => self.on_resize(size),
            // handle scale factor change
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                // The new inner size is no longer part of this event. It is
                // reported by the subsequent `Resized` event, but we also
                // resize here with the current inner size to keep the old
                // behavior.
                let new_inner_size = self.window.inner_size();
                self.on_scale_factor_changed(scale_factor, new_inner_size);
            }
            WindowEvent::Moved(position) => self.on_moved(position),
            WindowEvent::Destroyed => {
                self.proxy.send_event(crate::app::CrateEvent::Exit).ok();
            }
            WindowEvent::DroppedFile(path) => self.on_dropped_file(path),
            WindowEvent::HoveredFile(path) => self.on_hovered_file(Some(path)),
            WindowEvent::HoveredFileCancelled => self.on_hovered_file(None),
            WindowEvent::Focused(has_focus) => self.on_focus(has_focus),
            WindowEvent::KeyboardInput {
                device_id,
                event,
                is_synthetic,
            } => self.on_keyboard_input(device_id, event, is_synthetic),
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
            } => {
                self.menu_screen.on_mouse_input(device_id, state, button);
                self.on_mouse_input(device_id, state, button);
            }
            WindowEvent::PinchGesture {
                device_id,
                delta,
                phase,
                // Touchpad events are only used by the menu.
            } => self
                .menu_screen
                .on_touchpad_magnify(device_id, delta, phase),
            WindowEvent::DoubleTapGesture { device_id } => {
                self.on_smart_magify(device_id)
            }
            WindowEvent::RotationGesture {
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
            WindowEvent::Touch(touch) => {
                self.menu_screen.on_touch(&touch);
                self.on_touch(touch);
            }
            WindowEvent::ThemeChanged(theme) => self.set_theme(theme),
            WindowEvent::Occluded(is_occluded) => self.on_occluded(is_occluded),
            WindowEvent::CloseRequested => {
                self.proxy.send_event(crate::app::CrateEvent::Exit).ok();
            }
            // New event variants in winit 0.30 (e.g. `ActivationTokenDone`,
            // `PanGesture`, `RedrawRequested`) are not handled here.
            _ => {}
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

        // On Mac OS Sonoma (14) we get a bad `new_size` on startup (u32::MAX)
        // which breaks the aspect ratio. To fix this, we'll ignore any size
        // where an edge > u16::MAX (a reasonable max).
        if new_size.height > u16::MAX as u32 || new_size.width > u16::MAX as u32
        {
            return;
        }

        if new_size.width > 0 && new_size.height > 0 {
            self.menu_screen.uniform.aspect_ratio =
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
        _device_id: DeviceId,
        event: KeyEvent,
        is_synthetic: bool,
    ) {
        log::info!("Keyboard input: {:?}", event);

        // Ignore synthetic events unless the feature is enabled.
        #[cfg(not(feature = "enable_synthetic"))]
        {
            if is_synthetic {
                return;
            }
        }

        // `ReceivedCharacter` is gone in winit 0.30. The equivalent is the
        // `text` of the `KeyEvent`.
        if event.state == ElementState::Pressed {
            if let Some(text) = &event.text {
                for c in text.chars() {
                    self.on_char(c);
                }
            }
        }

        match event {
            KeyEvent {
                state: ElementState::Pressed,
                physical_key: PhysicalKey::Code(code),
                ..
            } => self.menu_screen.navigate(code),
            _ => {}
        };
    }

    /// Called when modifier keys are pressed or released.
    fn on_modifiers_changed(&mut self, modifiers: Modifiers) {
        log::info!("Modifiers changed: {:?}", modifiers.state());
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
                    .send_event(crate::app::CrateEvent::Stroke {
                        device_id,
                        stroke,
                    })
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

        // Update the cursor position in the window uniform. These coordinates
        // match the fragment shader's coordinate system.
        self.uniform.cursor_position = [position.x as f32, position.y as f32];

        log::debug!("Cursor position: {:?}", self.uniform.cursor_position);

        // Update cursor velocity in pixels per second.
        let (old_instant, old_position) = self.old_cursor_pos;

        let mut delta_p = position;
        delta_p.x -= old_position.x;
        delta_p.y -= old_position.y;
        let delta_t = instant.duration_since(old_instant);

        self.old_cursor_pos = (instant, position);

        // Euclidean distance traveled in pixels.
        let distance = (delta_p.x * delta_p.x + delta_p.y * delta_p.y).sqrt();

        // TODO: Use distance.
        let speed = distance / delta_t.as_secs_f64();

        // Update the menu.
        self.menu_screen.on_cursor_moved(
            device_id,
            position.to_logical(self.scale_factor),
            speed,
            delta_p.y,
            &self.config,
        );

        // If there is a stroke for this device, append to it.
        match self.strokes.entry(device_id) {
            // There is no stroke for this device, ignore it.
            hash_map::Entry::Vacant(_) => {}
            // We have a stroke for this device, append to it.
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
        _device_id: DeviceId,
        delta: MouseScrollDelta,
        _phase: TouchPhase,
    ) {
        log::debug!("Mouse wheel: {delta:?}");

        self.menu_screen
            .on_mouse_wheel(delta, self.scale_factor, &self.config);

        log::debug!("Scroll offset: {:?}", self.menu_screen.camera_y_offset)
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
                self.uniform.touchpad_pressure = 0.25;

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
                            location: PhysicalPosition::from_logical(
                                LogicalPosition::<f32>::from(
                                    self.uniform.cursor_position,
                                ),
                                self.scale_factor,
                            ),
                            force: None,
                            id: 0,
                        },
                    ))
            }
            ElementState::Released => {
                // We fake touchpad pressure so there's a visual cue that the
                // mouse is down and it's the same as the touchpad pressure.
                self.uniform.touchpad_pressure = 0.0;

                // There is a stroke for this device, remove it and send it as a
                // Stroke event.
                match self.strokes.entry(device_id) {
                    hash_map::Entry::Occupied(entry) => {
                        let stroke = entry.remove();
                        log::info!("Sending stroke with len: {}", stroke.len());
                        self.proxy
                            .send_event(crate::app::CrateEvent::Stroke {
                                device_id,
                                stroke,
                            })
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

    fn on_smart_magify(&mut self, _device_id: DeviceId) {
        log::info!("Smart magnify");
    }

    fn on_touchpad_rotate(
        &mut self,
        _device_id: DeviceId,
        delta: f32,
        _phase: TouchPhase,
    ) {
        log::info!("Touchpad rotate: {:?}", delta);
    }

    fn on_touchpad_pressure(
        &mut self,
        _device_id: DeviceId,
        mut pressure: f32,
        stage: i64,
    ) {
        log::info!("Touchpad (pressure, stage): ({pressure:?}, {stage:?})");
        if stage == 2 {
            pressure += 1.0;
        }
        self.uniform.touchpad_pressure = pressure * stage as f32;
    }

    fn on_axis_motion(
        &mut self,
        _device_id: DeviceId,
        _axis: winit::event::AxisId,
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
        materials: &[Box<dyn Material>],
        surface_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        // FIXME: this function needs to be refactored to support multiple
        // materials. We're slowly organizing the code around this.
        let module = materials[0].load_shader_module(device);

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Uniform Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX
                            | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX
                            | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        // The format for the bind group layout is a slice of references to bind
        // group layouts. It only has to live until the pipeline is created, so
        // we can create a vector of references to the bind group layouts and
        // then push the window uniform bind group layout onto the end of it.
        let diffuse_bind_group_layout = materials
            .iter()
            // Right now we only support vertex colors and diffuse textures.
            .map(|material| material.diffuse_bind_group_layout(device))
            .next()
            .unwrap();

        let bind_group_layout_refs = vec![
            Some(&uniform_bind_group_layout),
            Some(&diffuse_bind_group_layout),
        ];

        log::info!("Bind group layouts: {:#?}", bind_group_layout_refs);

        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Trajectile Pipeline Layout"),
                // FIXME: Generate this from the materials. This code will break
                // as soon as we add another material.
                bind_group_layouts: bind_group_layout_refs.as_slice(),
                // `push_constant_ranges` was replaced by `immediate_size` in
                // wgpu. The old code passed an empty slice, so the default of
                // `0` is equivalent.
                immediate_size: 0,
            });

        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Render Pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[
                    // Tile mesh
                    Some(Vertex::vertex_buffer_layout()),
                    // Tile instance data
                    Some(Instance::vertex_buffer_layout()),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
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
            multiview_mask: Default::default(),
            cache: None,
        })
    }

    /// Render the frame. This should be called every frame. It is blocking,
    /// so it should be called after all other events are handled. The logic
    /// is handled by the event loop and is adapted from the wgpu book.
    ///
    /// Most stuff here is temporary and will be refactored into a scene graph
    /// and material system.
    pub(crate) fn render(&mut self, instant: Instant) -> ControlFlow {
        if self.occluded {
            // This is a hack because while occlusion is detected propertly,
            // returning `ControlFlow::Wait` doesn't seem to yield the thread
            // for whatever reason, so the event loop spins and uses 100% CPU.
            std::thread::sleep(Duration::from_millis(100));
            // What I really want to do is block until we're revealed again,
            // but I haven't found a way to do that, but for w this is fine.
            //
            // Does not appear to wait until the next event:
            // return Ok(ControlFlow::Wait);
        }

        if self.frame_num % 120 == 0 {
            // TODO(mdegans): smooth this out, since there's a lot of jitter
            // because the clock time can dilate slighty. This will require a
            // buffer of 12 frames or so.
            let fps = (instant - self.last_frame_instant).as_secs_f64().recip();
            log::info!("FPS:{:.2}", fps);
        }

        // This gets the texture that we'll render to from the surface.
        //
        // `get_current_texture` no longer returns a `Result`. Instead each
        // failure mode is a variant of `CurrentSurfaceTexture` and is handled
        // here with the conventional semantics (reconfigure on lost/outdated,
        // warn and skip the frame on timeout, etc.).
        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture) => texture,
            // The texture is still usable, but the surface should be
            // reconfigured. The next `Resized` event usually takes care of
            // that, so we just render this frame as-is.
            wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            wgpu::CurrentSurfaceTexture::Timeout => {
                log::warn!("Surface timeout. Skipping frame.");
                return ControlFlow::Wait;
            }
            wgpu::CurrentSurfaceTexture::Occluded => {
                // Skip the frame until the window is revealed again.
                return ControlFlow::Wait;
            }
            wgpu::CurrentSurfaceTexture::Lost
            | wgpu::CurrentSurfaceTexture::Outdated => {
                // Reconfigure the surface and skip this frame.
                log::warn!("Surface lost or outdated. Reconfiguring.");
                self.surface.configure(&self.device, &self.config);
                return ControlFlow::Wait;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                // This was a panic (`.unwrap()` on a `SurfaceError`) before
                // the wgpu upgrade, so keep those semantics.
                panic!("Validation error acquiring surface texture.");
            }
        };

        // This creates a view of the texture that'll allow us to render to the
        // texture. Logically this should be somewhere else, stored with a
        // Texture, in fact the wgpu docs do that later in the tutorial. this
        // kind of balooned. This is fine. It's already better.
        // FIXME(mdegans): This should be a method on Texture which should be
        // returned from a `Node` of a `Material` or something like that. Maya
        // would be my inspiration here, but Blender has also done node based
        // materials for a while now.
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor {
            ..Default::default()
        });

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
                                store: wgpu::StoreOp::Store,
                            },
                            depth_slice: None,
                        },
                    )],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

            render_pass.set_pipeline(&self.render_pipeline);

            let mut bind_group_index = 0;
            render_pass.set_bind_group(
                bind_group_index,
                &self.window_bind_group,
                &[],
            );
            bind_group_index += 1;

            // Update the window uniform buffer on the GPU. This is a chunk of
            // data that is position independent (it's a single struct) and
            // passed to the shader.
            //
            // This is perfect for passing window state to the shader, like
            // mouse position, etc.
            let uniform_buf = &[self.uniform];
            let data = bytemuck::cast_slice(uniform_buf);
            self.queue
                .write_buffer(&self.window_uniform_buffer, 0, data);
            self.menu_screen.update(&self.queue);

            // Update instance positions

            // This is here, called at the end with `render`) because otherwise
            // it's costly to change very single time edge_length, scroll_offset
            // or aspect_ratio changes.

            // This adds a lot of command buffers to the encoder.
            // TODO: material system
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
                } else {
                    // temporary debug measure
                    panic!("No diffuse bind group");
                }
                render_pass.set_vertex_buffer(
                    vertex_buffer_index,
                    gpu_mesh.vertex_buffer.slice(..),
                );
                vertex_buffer_index += 1;

                render_pass.set_vertex_buffer(
                    vertex_buffer_index,
                    self.menu_screen.instance_buffer.slice(..),
                );
                vertex_buffer_index += 1;

                render_pass.set_index_buffer(
                    gpu_mesh.index_buffer.slice(..),
                    gpu_mesh.index_format(),
                );

                render_pass.draw_indexed(
                    0..gpu_mesh.n_indices.into(),
                    0,
                    0..self.menu_screen.instances.len().try_into().unwrap(),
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
        // In wgpu 30, presentation moved from `SurfaceTexture::present` to
        // `Queue::present`.
        self.queue.present(output);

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
        ControlFlow::Wait
    }
}
