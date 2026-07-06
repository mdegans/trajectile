use std::sync::atomic::AtomicU32;

use image::DynamicImage;
use wgpu::TexelCopyBufferLayout;
use winit::event_loop::EventLoopClosed;

use crate::{
    app,
    geometry::{BBox, Point},
    object::state,
};

use super::Texture;

/// Subdivisions of the [`Atlas::texture`] in both the x and y directions.
const TEX_SUBDIVS: u8 = 16;
const SUBDIV_WIDTH_PIXELS: u32 = TEX_SUBDIVS as u32 * TEX_SUBDIVS as u32;

/// The number of [`Atlas`]es that have been created. This is used to generate
/// unique [`Atlas`] ids.
static ATLAS_COUNT: AtomicU32 = AtomicU32::new(0);

/// A `SubTexture` is *like a* 2d slice of an [`Atlas`]. It represents unique
/// ownership of some UV coordinates in the [`Atlas`]'s texture. It allows
/// writing to that chunk through a built-in channel. This can happen from any
/// thread, but the `SubTexture` must be sent back to the [`Atlas`] before it is
/// dropped. If it is not sent back to the [`Atlas`] before it is dropped, **the
/// program will panic**.
///
/// To send the `SubTexture` back to the [`Atlas`], call [`SubTexture::release`]
/// which will consume the `SubTexture` and send it back to the [`Atlas`].
///
// NOTE: This is because if sent itself back automatically the consequences of
// not handing the resulting [`SubTextureReleased`] event would be an infinite loop
// of [`SubTextureReleased`] events, which would cause the program to hang or spin.
// This is a good thing, because it means that if there is a panic, you know
// exactly where the bug is and a descriptive error message is printed giving
// the subtexture label and id. You are forced to handle the lifetime of the
// `SubTexture` and if you don't, the program will panic, but it is not very
// hard to handle the lifetime of the `SubTexture`.
/// # Panics
///
/// * If the [`SubTexture`] is dropped without being freed.
/// * If when the [`Atlas`] is dropped, any subtexture has not been freed.
///
/// # Class Invariants:
///
/// * It is guaranteed that the `SubTexture`  and UV coordinates are always
///   valid, unique, and non-overlapping with other `SubTexture`s.
///
/// * It is guaranteed that the [`Atlas`] texture always outlives the
///   `SubTexture` because if the [`Atlas`] is dropped without all `SubTexture`s
///   being returned to the Atlas, the program will panic. As long as the
///   [`SubTextureReleased`] event is handled, this will not happen.
///
/// * The `SubTexture`]is unique and non-overlapping because only the [`Atlas`]
///   creates them and it ensures that no `SubTexture`s overlap. `SubTexture`
///   does not implement [`Clone`] or [`Copy`] and is immutable, so it is
///   impossible to create a duplicate of a `SubTexture` or modify it to overlap
///   with another `SubTexture`.
///
/// [`SubTextureReleased`]: crate::app::Event::SubTextureReleased
/// [`SubTextureReady`]: crate::app::Event::SubTextureReady
/// [`EventLoop`]: winit::event_loop::EventLoop
// !!! Attn! SubTexture must never implement Copy or Clone !!!
#[derive(Debug)]
pub struct SubTexture<T: 'static> {
    pub(crate) proxy: winit::event_loop::EventLoopProxy<app::CrateEvent<T>>,
    pub(crate) id: SubTextureID,
    pub(crate) label: Option<std::borrow::Cow<'static, str>>,
    /// If this is true when dropped, it means the SubTexture was not freed.
    /// Only the [`Atlas`] can set this to true, so it is impossible for the
    /// SubTexture to be dropped without being freed.
    pub(crate) armed: bool,
}

impl<T> SubTexture<T> {
    /// Get the [`SubTextureID`] identifying the [`SubTexture`].
    pub fn id(&self) -> SubTextureID {
        self.id
    }

    /// Get a unique index for this subtexture between 0 and 255.
    pub fn index(&self) -> u8 {
        self.id.index()
    }

    /// Replace the contents of the [`SubTexture`] with the given image. This
    /// returns immediately with the [`SubTextureID`] of the [`SubTexture`]. The
    /// types of the [`DynamicImage`] and the [`SubTexture`] must match. The
    /// image dimensions must also be a multiple of 256 in both the x and y
    /// directions. The maximum image size is 4096x4096 pixels, which is one
    /// [`Atlas::texture`].
    ///
    /// This consumes self because it is a logical write operation and the
    /// [`Atlas`] must own the [`SubTexture`] to write to it. When the image is
    /// copied, a [`SubTextureReady`] event will be sent to the [`EventLoop`]
    /// with a matching [`SubTextureID`]. This is how you get your
    /// [`SubTexture`] back.
    ///
    /// [`EventLoop`]: winit::event_loop::EventLoop
    /// [`SubTextureReady`]: crate::app::AppEvent::SubTextureReady
    pub fn replace(
        self,
        image: image::DynamicImage,
    ) -> Result<SubTextureID, EventLoopClosed<T>> {
        let id = self.id;
        self.proxy
            .clone()
            .send_event(app::CrateEvent::SubTextureWrite {
                sub_texture: self,
                image,
            })
            .ok();

        Ok(id)
    }

    /// Get the UV coordinates of the [`SubTexture`] within the [`Atlas::texture`].
    ///
    /// The min coordinate is also the offset into the [`Atlas::texture`].
    pub fn uv(&self) -> BBox<state::Good, f32, 2> {
        self.id.uv()
    }

    /// The width of the [`SubTexture`] in pixels.
    pub fn width(&self) -> u32 {
        (self.id.coords.max[0] - self.id.coords.min[0]) as u32
            * SUBDIV_WIDTH_PIXELS
    }

    /// The height of the [`SubTexture`] in pixels.
    pub fn height(&self) -> u32 {
        (self.id.coords.max[1] - self.id.coords.min[1]) as u32
            * SUBDIV_WIDTH_PIXELS
    }

    /// The [`Extent3d`] of the [`SubTexture`] in pixels.
    ///
    /// [`Extent3d`]: wgpu::Extent3d
    pub fn extent_3d(&self) -> wgpu::Extent3d {
        wgpu::Extent3d {
            width: self.width(),
            height: self.height(),
            depth_or_array_layers: 1,
        }
    }

    /// The origin of the [`SubTexture`] in pixels.
    pub fn origin(&self) -> wgpu::Origin3d {
        wgpu::Origin3d {
            x: self.id.coords.min[0] as u32 * SUBDIV_WIDTH_PIXELS,
            y: self.id.coords.min[1] as u32 * SUBDIV_WIDTH_PIXELS,
            z: 0,
        }
    }

    /// Send the [`SubTexture`] back into the [`EventLoop`] in a
    /// [`SubTextureReleased`] event to be reused or returned to the [`Atlas`].
    /// If the event loop is closed this will return an error.
    ///
    /// [`EventLoop`]: winit::event_loop::EventLoop
    /// [`SubTextureReleased`]: crate::app::Event::SubTextureReleased
    pub(crate) fn release(
        self,
    ) -> Result<(), EventLoopClosed<app::CrateEvent<T>>> {
        self.proxy
            .clone()
            .send_event(app::CrateEvent::SubTextureReleased {
                sub_texture: self,
            })
    }
}

impl<T> Drop for SubTexture<T> {
    /// A [`SubTexture`] will panic when dropped to uphold the class invariants.
    ///
    /// [`EventLoop`]: winit::event_loop::EventLoop
    fn drop(&mut self) {
        if self.armed {
            let message = format!(
                "SubTexture `{}` at coordinates: {:?} dropped without being freed. Calling `subtexture.free()` is required before the end of the scope where this panic occurred.",
                self.label.as_ref().map(|s| s.as_ref()).unwrap_or(" No Label"),
                self.id.coords,
            );
            panic!("{}", message.as_str());
        }
    }
}

/// An opaque identifier for a [`SubTexture`]. This is used to identify a chunk
/// of an [`Atlas::texture`] in a specific [`Atlas`]. It also describes the UV
/// offsets of the [`SubTexture`] within the [`Atlas::texture`].
///
/// # Class Invariants:
/// * `min < max`
/// * `max > 0`
/// * `min < TEX_SUBDIVS`
/// * `max <= TEX_SUBDIVS`
///
/// [`BBox`]: crate::geometry::BBox
/// [`Good`]: crate::object::state::Good
/// [`State`]: crate::object::state::State
/// [`from_bbox`]: crate::model::texture::atlas::SubTextureID::from_bbox
#[derive(PartialEq, PartialOrd, Hash, Debug, Clone, Copy, Eq)]
#[repr(C)]
pub struct SubTextureID {
    /// Identifier for the [`Atlas`] that created the [`SubTexture`].
    atlas_id: u32,
    /// The bounding box of the [`SubTexture`] within the [`Atlas::texture`].
    coords: BBox<state::Good, u8, 2>,
}
static_assertions::const_assert!(std::mem::size_of::<SubTextureID>() == 8);
static_assertions::const_assert!(std::mem::align_of::<SubTextureID>() == 4);

impl SubTextureID {
    /// The id of the [`Atlas`] that created the [`SubTexture`]. This can be
    /// used to look up [`Atlas`]es in something like a [`HashMap`]. If there
    /// is only one [`Atlas`], this is not necessary.
    pub fn atlas_id(&self) -> u32 {
        self.atlas_id
    }

    pub fn index(&self) -> u8 {
        self.coords.min[0] as u8 + self.coords.min[1] * TEX_SUBDIVS as u8
    }

    fn from_bbox(
        atlas_id: u32,
        bbox: BBox<state::Good, u8, 2>,
    ) -> Result<Self, &'static str> {
        for (min, max) in bbox.min.iter().zip(bbox.max.iter()) {
            // Any of these triggering means some invariants to BBox in the Good
            // state have been violated. min < max is a BBox invariant, and min
            // < TEX_SUBDIVS and max <= TEX_SUBDIVS are invariants of the
            // SubTextureId. max > 0 because BBox's invariant is min < max, and
            // min is u8 so if min is 0 then max must be at least 1. This
            // guarantees that the bounding box is non-empty. It is safe to use
            // the min and max values as indices into the atlas texture.
            debug_assert!(min < max);
            debug_assert!(max != &0);
            if min >= &TEX_SUBDIVS {
                return Err("min must be less than TEX_SUBDIVS");
            }
            if max > &TEX_SUBDIVS {
                return Err("max must be less than or equal to TEX_SUBDIVS");
            }
        }

        Ok(Self {
            atlas_id,
            coords: bbox,
        })
    }

    /// Get the UV coordinates used by the [`SubTexture`].
    pub(crate) fn uv(&self) -> BBox<state::Good, f32, 2> {
        let min = Point::try_from([
            self.coords.min[0] as f32 / TEX_SUBDIVS as f32,
            self.coords.min[1] as f32 / TEX_SUBDIVS as f32,
        ])
        .unwrap();
        let max = Point::try_from([
            self.coords.max[0] as f32 / TEX_SUBDIVS as f32,
            self.coords.max[1] as f32 / TEX_SUBDIVS as f32,
        ])
        .unwrap();

        BBox::from_min_max(min, max).unwrap()
    }
}

#[derive(Copy, Clone, Debug, PartialEq, derive_more::IsVariant)]
pub(crate) enum Slot {
    /// The [`Slot`] [`is_free`].
    ///
    /// [`is_free`]: Slot::is_free
    Free,
    /// The [`Slot`] [`is_used`] by a [`SubTexture`].
    ///
    /// [`is_used`]: Slot::is_used
    Used {
        /// The [`SubTextureID`] of the [`SubTexture`] using the [`Slot`].
        id: SubTextureID,
    },
}

/// An [`Atlas`] is a large texture that leases chunks of itself out as
/// [`SubTexture`]s. [`SubTexture`]s are non-overlapping chunks of the
/// [`Atlas::texture`] that can be written to from any thread.
///
/// **NOTE: Atlas must handle events using [`handle_event`] or the program will
/// panic.** If there is more than one [`Atlas`], the [`Atlas`] must be
/// identified by the [`SubTexture::atlas_id`]. Sending a [`SubTexture`] to the
/// wrong [`Atlas`] will result in a panic.
///
/// # Panics
///
/// * If the [`Atlas`] is dropped without all [`SubTexture`]s being freed. This
///   guarantees that no subtextures are left orphaned and that all leased
///   resources are returned to the [`Atlas`].
///
/// # Class Invariants:
///
/// * All [`SubTexture`]s are unique and non-overlapping, regardless of which
///   [`Atlas`] they belong to.
///
/// * SubTextures will always outlive the [`Atlas`] because if the [`Atlas`] is
///   dropped without all [`SubTexture`]s being freed, the program will panic.
///
/// * Resources cannot leak except in cases where a SubTexture panics in another
///   thread, however this will lead to the [`Atlas`] panicing when dropped.
///   The missing resource will be identified by the [`SubTexture`]'s label and
///   id in the panic message.
///
/// # Safety:
///
/// The [`Atlas`]n can never result in memory unsafety because it does not
/// actually allocate anything. It passes around unique UV coordinates within
/// the texture and a channel to write to that space, not actual memory
/// addresses.
///
/// The [`Atlas`] can leak resources if [`SubTexture`]s are not freed, however
/// in the cases where this can happen, a panic is guaranteed so no resources
/// will be leaked silently.
///
/// [`handle_event`]: crate::model::texture::atlas::Atlas::handle_event
#[derive(Debug)]
pub struct Atlas<T: 'static> {
    /// 4096x4096 [`Texture`]. This is enough for 16x16 256x256 pixel tiles.
    /// This is public for convenience, but it should not be modified directly
    /// unless you understand the consequences.
    pub texture: crate::model::Texture,
    /// This is a grid of slots that are either free or used by a [`SubTexture`].
    grid_states: [[Slot; TEX_SUBDIVS as usize]; TEX_SUBDIVS as usize],
    /// The event loop proxy used to send events to the main loop.
    proxy: winit::event_loop::EventLoopProxy<app::CrateEvent<T>>,
    /// The kind of image used to create the [`Atlas`].
    color_type: image::ColorType,
    /// Atlas id. This is used to identify the [`Atlas`] when handling events.
    /// This is for multiple-atlas support, but it's not used yet.
    pub(crate) id: u32,
}

// impl<T> !Sync for Atlas<T> {}
//
// NOTE: `winit::event_loop::EventLoopProxy` became `Sync` in winit 0.30, so
// `Atlas` is now `Sync` and the old `assert_not_impl_any!(Atlas<()>: Sync)`
// assertion no longer holds. Mutation still requires `&mut self`, so the
// data-race reasoning in `put_image` is unaffected.

#[derive(Debug, thiserror::Error)]
/// There is no room to copy the image into the [`Atlas`]. The [`Atlas`] may
/// still have room for smaller images.
pub enum AllocationError<T> {
    #[error("There is no room to copy the image into the Atlas.")]
    CantFit,
    #[error("Event loop has closed.")]
    EventLoopClosed(#[from] EventLoopClosed<T>),
}

impl<T> Atlas<T> {
    /// Create a new [`Atlas`] with a blank 4096x4096 Rgba 8 bit image.
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        proxy: winit::event_loop::EventLoopProxy<app::CrateEvent<T>>,
    ) -> Self {
        Self::from_image(
            device,
            queue,
            proxy,
            image::DynamicImage::new_rgba8(4096, 4096),
        )
    }

    /// Create a new [`Atlas`] from an image.
    ///
    /// # Panics
    /// * If the image is not 4096x4096 pixels.
    /// * On unsupported image formats, but most formats are supported.
    pub(crate) fn from_image(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        proxy: winit::event_loop::EventLoopProxy<app::CrateEvent<T>>,
        image: image::DynamicImage,
    ) -> Self {
        if image.height() != 4096 || image.width() != 4096 {
            panic!("Atlas must be 4096x4096 pixels");
        }
        let color_type = image.color();
        assert!(color_type.bits_per_pixel() % 8 == 0);

        let id = ATLAS_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        let texture = Texture::new(
            std::borrow::Cow::Borrowed(std::any::type_name::<Self>()),
            &device,
            &queue,
            &image,
            &wgpu::SamplerDescriptor {
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Nearest,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                label: Some(std::any::type_name::<Self>()),
                ..Default::default()
            },
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            &[],
        )
        .unwrap();

        let slot_states =
            [[Slot::Free; TEX_SUBDIVS as usize]; TEX_SUBDIVS as usize];

        Self {
            texture,
            grid_states: slot_states,
            proxy,
            color_type,
            id,
        }
    }

    /// Matches the [`SubTexture::atlas_id`] of all leased [`SubTexture`]s to
    /// the [`Atlas`]. This is used to identify the [`Atlas`] when handling
    /// events involving multiple [`Atlas`]es.
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Returns true if the [`Atlas`] is full.
    pub fn is_full(&self) -> bool {
        for row in self.grid_states.iter() {
            for slot in row.iter() {
                if slot.is_free() {
                    return false;
                }
            }
        }

        true
    }

    /// Iterate over all the [`Slot`]s in the [`Atlas`];
    fn slots(&self) -> impl Iterator<Item = &Slot> + '_ {
        self.grid_states.iter().flatten()
    }

    /// Returns true if the [`Atlas`] is empty.
    pub fn is_empty(&self) -> bool {
        self.slots().all(Slot::is_free)
    }

    /// Iterate over the labels of all the [`SubTexture`]s in the [`Atlas`].
    pub fn used_ids(&self) -> impl Iterator<Item = &SubTextureID> + '_ {
        self.slots().filter_map(|slot| match slot {
            Slot::Used { id } => Some(id),
            Slot::Free => None,
        })
    }

    /// Returns the bytes per pixel of the [`Atlas`].
    pub fn bytes_per_pixel(&self) -> u8 {
        let bpp = self.color_type.bits_per_pixel();
        bpp as u8 / 8
    }

    /// Move a [`DynamicImage`] into the [`Atlas`]. This returns immediately.
    pub fn put_image(
        &mut self,
        image: DynamicImage,
        label: Option<std::borrow::Cow<'static, str>>,
    ) -> Result<SubTextureID, AllocationError<T>> {
        let width = image.width();
        let height = image.height();

        if width == 0
            || height == 0
            || width % SUBDIV_WIDTH_PIXELS != 0
            || height % SUBDIV_WIDTH_PIXELS != 0
        {
            panic!("Image must be a multiple of SUBDIV_WIDTH_PIXELSxSUBDIV_WIDTH_PIXELS pixels");
        }

        let width: u8 = (width / SUBDIV_WIDTH_PIXELS).try_into().unwrap();
        let height: u8 = (height / SUBDIV_WIDTH_PIXELS).try_into().unwrap();

        'row: for y in 0..TEX_SUBDIVS {
            'col: for x in 0..TEX_SUBDIVS {
                if self.grid_states[y as usize][x as usize].is_free() {
                    // We found a free slot. Are all of the slots around it free
                    // too?
                    for yd in 0..height {
                        if y + yd >= TEX_SUBDIVS {
                            // This slot is out of bounds in the Y direction
                            // which means x,y has no chance of fitting.
                            return Err(AllocationError::CantFit);
                        }
                        for xd in 0..width {
                            if x + xd >= TEX_SUBDIVS {
                                // This slot is out of bounds in the x direction
                                // so we should try the next row.
                                continue 'row;
                            }
                            if !self.grid_states[(y + yd) as usize]
                                [(x + xd) as usize]
                                .is_free()
                            {
                                // This slot is not free. We should try the next
                                // column.
                                continue 'col;
                            }
                        }
                    }

                    // There are enough free slots around this slot to fit the
                    // image.
                    let id = SubTextureID::from_bbox(
                        self.id,
                        BBox::from_min_max(
                            [x, y].into(),
                            [x + width, y + height].into(),
                        )
                        .unwrap(),
                    )
                    .unwrap();

                    // Data races are impossible because we are not Sync so only
                    // one thread can be calling this method at a time. The
                    // SubTexture, however is Send and Sync, so it can be shared
                    // between threads.
                    for y in id.coords.min[1]..id.coords.max[1] {
                        for x in id.coords.min[0]..id.coords.max[0] {
                            self.grid_states[y as usize][x as usize] =
                                Slot::Used { id };
                        }
                    }

                    // Schedule the image to be copied to the GPU.
                    SubTexture {
                        id,
                        label,
                        proxy: self.proxy.clone(),
                        armed: true,
                    }
                    .replace(image)?;

                    // Return the identifier.
                    return Ok(id);
                }
            }
        }

        // We couldn't find a free slot.
        Err(AllocationError::CantFit)
    }

    /// [`Queue`] an upload of a [`DynamicImage`] to a [`SubTexture`] on a
    /// [`Device`].
    ///
    /// [`Device`]: wgpu::Device
    /// [`DynamicImage`]: image::DynamicImage
    /// [`Queue`]: wgpu::Queue
    pub(crate) fn handle_subtexture_write(
        &self,
        queue: &wgpu::Queue,
        sub_texture: SubTexture<T>,
        image: image::DynamicImage,
    ) -> Result<(), EventLoopClosed<app::CrateEvent<T>>> {
        self.write_to_subtexture(queue, &sub_texture, &image);

        self.proxy
            .send_event(app::CrateEvent::SubTextureReady { sub_texture, image })
    }

    /// [`Queue`] an upload of a [`DynamicImage`] to a [`SubTexture`] on a
    /// [`Device`] by reference.
    ///
    /// [`Device`]: wgpu::Device
    /// [`DynamicImage`]: image::DynamicImage
    /// [`Queue`]: wgpu::Queue
    pub(crate) fn write_to_subtexture(
        &self,
        queue: &wgpu::Queue,
        sub_texture: &SubTexture<T>,
        image: &image::DynamicImage,
    ) {
        log::info!(
            "Writing texture for SubTexture: {:?}",
            sub_texture.id.index()
        );

        debug_assert_eq!(
            image.color(),
            self.color_type,
            "Image color type must match the Atlas color type."
        );

        debug_assert_eq!(
            image.height(),
            sub_texture.height() as u32,
            "Image height must match the SubTexture height."
        );

        debug_assert_eq!(
            image.as_bytes().len(),
            sub_texture.width() as usize
                * sub_texture.height() as usize
                * self.bytes_per_pixel() as usize
        );

        // Schedule the image to be copied to the GPU. This does not block. Data
        // copy begins immediately and is finished at the next `submit` call.
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture.inner,
                mip_level: 0,
                origin: sub_texture.origin(),
                aspect: wgpu::TextureAspect::All,
            },
            &image.as_bytes(),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(
                    sub_texture.width() * self.bytes_per_pixel() as u32,
                ),
                rows_per_image: Some(sub_texture.height()),
                // rows_per_image: None,
            },
            sub_texture.extent_3d(),
        );
    }

    /// Free a [`SubTexture`]. All [`SubTexture`]s must return here before the
    /// program exits and the [`Atlas`] is dropped or a panic will occur.
    ///
    /// # Panics
    ///
    /// * If the [`SubTexture`] is not owned by this [`Atlas`].
    ///
    /// [`Atlas::handle_event`] will call this automatically on
    /// [`SubTextureReleased`].
    ///
    /// [`SubTextureReleased`]: crate::app::AppEvent::SubTextureReleased
    pub fn free(&mut self, mut sub_texture: SubTexture<T>) {
        assert_eq!(sub_texture.id.atlas_id, self.id);
        sub_texture.armed = false;
        let id = sub_texture.id;

        for x in id.coords.min[0]..id.coords.max[0] {
            for y in id.coords.min[1]..id.coords.max[1] {
                // If this triggers, we've made a mistake in reasoning about
                // concurrency. This is not really a double free, but it is
                // a memory safety issue becuase we could be writing to a slot
                // that is being used by another thread (if we shared the
                // atlas between threads, which we don't)
                debug_assert!(
                    self.grid_states[y as usize][x as usize]
                        == Slot::Used { id },
                    "Attempted double free in Atlas."
                );
                self.grid_states[y as usize][x as usize] = Slot::Free;
            }
        }
    }

    /// Handle an [`AppEvent`]. It is recommended to call this from the main
    /// loop to avoid a panic.
    ///
    /// * In the case of a [`SubTextureWrite`], the image is copied to the GPU.
    /// * In the case of a [`SubTextureReleased`], the [`SubTexture`] is freed.
    ///
    /// # Panics
    /// If the event is not:
    /// * [`SubTextureWrite`]
    /// * [`SubTextureReleased`]
    ///
    /// [`SubTextureWrite`]: crate::app::AppEvent::SubTextureWrite
    /// [`SubTextureReleased`]: crate::app::AppEvent::SubTextureReleased
    pub(crate) fn handle_event(
        &mut self,
        queue: &wgpu::Queue,
        event: app::CrateEvent<T>,
    ) {
        match event {
            app::CrateEvent::SubTextureWrite { sub_texture, image } => {
                self.handle_subtexture_write(queue, sub_texture, image).ok();
            }
            app::CrateEvent::SubTextureReleased { sub_texture } => {
                self.free(sub_texture);
            }
            _ => panic!("Unexpected event in Atlas::handle_event"),
        }
    }
}

impl<T> Drop for Atlas<T> {
    /// This enforces the invariant that all [`SubTexture`]s are returned to the
    /// [`Atlas`] before it is dropped.
    fn drop(&mut self) {
        if !self.is_empty() {
            let missing = self
                .used_ids()
                .map(|id| format!("{:?}", id.coords))
                .collect::<Vec<_>>();
            panic!("Atlas dropped without all SubTextures being freed first. This is a logic error in the program. Textures missing:\n{:#?}",
            missing);
        }
    }
}
