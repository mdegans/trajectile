use std::sync::atomic::AtomicU32;

use image::DynamicImage;
use wgpu::TexelCopyBufferLayout;

use crate::app;

use super::Texture;

/// Width and height in pixels of one [`Atlas`] layer (one tile image).
pub(crate) const LAYER_WIDTH_PIXELS: u32 = 256;

/// Number of layers in the [`Atlas`] texture. 256 is the WebGL2 guaranteed
/// minimum for `max_texture_array_layers`, so this is safe everywhere.
///
/// TODO(mdegans): derive capacity from
/// `device.limits().max_texture_array_layers` if this ever needs to grow (and
/// check `max_texture_dimension_2d` if [`LAYER_WIDTH_PIXELS`] grows).
const LAYER_COUNT: usize = 256;

/// A reserved, never-allocated layer. wgpu zero-initializes textures, so this
/// layer is permanently transparent black. Tiles without an image sample it
/// and end up with just their solid instance color.
pub(crate) const BLANK_LAYER: u8 = (LAYER_COUNT - 1) as u8;

/// The number of [`Atlas`]es that have been created. This is used to generate
/// unique [`Atlas`] ids.
static ATLAS_COUNT: AtomicU32 = AtomicU32::new(0);

/// A `SubTexture` is a lease on one layer of an [`Atlas`]'s array texture.
/// Dropping it sends a [`SubTextureReleased`] event back to the [`Atlas`]
/// through the event loop, returning the layer for reuse. If the event loop
/// has already closed (app exit), the release is logged and skipped — the
/// whole [`Atlas`] is going away anyway.
///
/// # Class Invariants:
///
/// * A layer is leased to at most one live `SubTexture`. Only the [`Atlas`]
///   creates them, `SubTexture` is neither [`Clone`] nor [`Copy`], and the
///   layer is not reallocated until the lease is returned via `Drop` or
///   [`Atlas::free`].
///
/// [`SubTextureReleased`]: crate::app::CrateEvent::SubTextureReleased
// !!! Attn! SubTexture must never implement Copy or Clone !!!
#[derive(Debug)]
pub struct SubTexture<T: 'static> {
    pub(crate) proxy: winit::event_loop::EventLoopProxy<app::CrateEvent<T>>,
    pub(crate) id: SubTextureID,
    pub(crate) label: Option<std::borrow::Cow<'static, str>>,
    /// True while this handle owns the layer lease. [`Atlas::free`] disarms
    /// the handle before dropping it so the release event is sent exactly
    /// once.
    pub(crate) armed: bool,
}

impl<T> SubTexture<T> {
    /// Get the [`SubTextureID`] identifying the [`SubTexture`].
    pub fn id(&self) -> SubTextureID {
        self.id
    }

    /// The layer of the [`Atlas`] texture this [`SubTexture`] leases, also
    /// used as a unique index between 0 and 255.
    pub fn index(&self) -> u8 {
        self.id.index()
    }
}

impl<T> Drop for SubTexture<T> {
    /// Send the lease back to the [`Atlas`] as a [`SubTextureReleased`]
    /// event. The event carries a re-armed handle; if the event itself is
    /// dropped unprocessed (event loop closing), that handle's send fails and
    /// the chain ends there.
    ///
    /// [`SubTextureReleased`]: crate::app::CrateEvent::SubTextureReleased
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;

        let sub_texture = SubTexture {
            proxy: self.proxy.clone(),
            id: self.id,
            label: self.label.take(),
            armed: true,
        };

        if let Err(winit::event_loop::EventLoopClosed(event)) = self
            .proxy
            .send_event(app::CrateEvent::SubTextureReleased { sub_texture })
        {
            // The event loop is gone, so the Atlas is going down with it.
            // Disarm the copy inside the returned event so its drop is inert.
            if let app::CrateEvent::SubTextureReleased { mut sub_texture } =
                event
            {
                sub_texture.armed = false;
                log::debug!(
                    "SubTexture {} released after event loop closed.",
                    sub_texture.id.index()
                );
            }
        }
    }
}

/// An opaque identifier for a [`SubTexture`]: an [`Atlas`] id and a layer of
/// its array texture.
#[derive(PartialEq, PartialOrd, Hash, Debug, Clone, Copy, Eq)]
pub struct SubTextureID {
    /// Identifier for the [`Atlas`] that created the [`SubTexture`].
    atlas_id: u32,
    /// The layer of the [`Atlas`] texture.
    layer: u8,
}

impl SubTextureID {
    /// The id of the [`Atlas`] that created the [`SubTexture`]. This can be
    /// used to look up [`Atlas`]es in something like a [`HashMap`]. If there
    /// is only one [`Atlas`], this is not necessary.
    pub fn atlas_id(&self) -> u32 {
        self.atlas_id
    }

    /// The layer of the [`Atlas`] texture, also used as a unique index
    /// between 0 and 255.
    pub fn index(&self) -> u8 {
        self.layer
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

/// An [`Atlas`] is a 256x256x256 array texture that leases layers of itself
/// out as [`SubTexture`]s. Writes go directly through the [`wgpu::Queue`]
/// (which is thread-safe), so `put_image` is synchronous: the returned
/// [`SubTexture`] is immediately renderable.
///
/// Because each image is its own layer, linear filtering and (future)
/// mipmapping can never bleed between images, unlike a conventional packed
/// atlas.
#[derive(Debug)]
pub struct Atlas<T: 'static> {
    /// 256x256 [`Texture`] with 256 array layers. This is public for
    /// convenience, but it should not be modified directly unless you
    /// understand the consequences.
    pub texture: crate::model::Texture,
    /// Lease state of each layer. The last layer is reserved: see
    /// [`BLANK_LAYER`].
    layers: [Slot; LAYER_COUNT],
    /// The event loop proxy handed to leased [`SubTexture`]s so their drops
    /// can send [`SubTextureReleased`] events.
    ///
    /// [`SubTextureReleased`]: crate::app::CrateEvent::SubTextureReleased
    proxy: winit::event_loop::EventLoopProxy<app::CrateEvent<T>>,
    /// The queue used to write images to the texture. [`wgpu::Queue`] is
    /// internally reference-counted and thread-safe.
    queue: wgpu::Queue,
    /// Atlas id. This is used to identify the [`Atlas`] when handling events.
    /// This is for multiple-atlas support, but it's not used yet.
    pub(crate) id: u32,
}

#[derive(Debug, thiserror::Error)]
/// There are no free layers left in the [`Atlas`].
pub enum AllocationError {
    #[error("There are no free layers left in the Atlas.")]
    CantFit,
}

impl<T> Atlas<T> {
    /// Create a new [`Atlas`]. All layers start zero-initialized
    /// (transparent black).
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        proxy: winit::event_loop::EventLoopProxy<app::CrateEvent<T>>,
    ) -> Self {
        let id = ATLAS_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        let texture = Texture::new_array(
            std::borrow::Cow::Borrowed(std::any::type_name::<Self>()),
            device,
            LAYER_WIDTH_PIXELS,
            LAYER_COUNT as u32,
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
        );

        Self {
            texture,
            layers: [Slot::Free; LAYER_COUNT],
            proxy,
            queue: queue.clone(),
            id,
        }
    }

    /// Matches the [`SubTexture::atlas_id`] of all leased [`SubTexture`]s to
    /// the [`Atlas`]. This is used to identify the [`Atlas`] when handling
    /// events involving multiple [`Atlas`]es.
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Iterate over all the allocatable [`Slot`]s in the [`Atlas`] (excludes
    /// the reserved [`BLANK_LAYER`]).
    fn slots(&self) -> impl Iterator<Item = &Slot> + '_ {
        self.layers[..BLANK_LAYER as usize].iter()
    }

    /// Returns true if the [`Atlas`] is full.
    pub fn is_full(&self) -> bool {
        self.slots().all(Slot::is_used)
    }

    /// Returns true if the [`Atlas`] is empty.
    pub fn is_empty(&self) -> bool {
        self.slots().all(Slot::is_free)
    }

    /// Iterate over the ids of all the leased [`SubTexture`]s in the
    /// [`Atlas`].
    pub fn used_ids(&self) -> impl Iterator<Item = &SubTextureID> + '_ {
        self.slots().filter_map(|slot| match slot {
            Slot::Used { id } => Some(id),
            Slot::Free => None,
        })
    }

    /// Copy a [`DynamicImage`] into a free layer of the [`Atlas`] and return
    /// the [`SubTexture`] leasing that layer. The write is scheduled on the
    /// [`wgpu::Queue`] immediately, so the layer is renderable as soon as
    /// this returns.
    ///
    /// The image is converted to RGBA8 and resized (crop-to-fill) to
    /// 256x256 if it isn't already.
    pub fn put_image(
        &mut self,
        image: DynamicImage,
        label: Option<std::borrow::Cow<'static, str>>,
    ) -> Result<SubTexture<T>, AllocationError> {
        let layer = self
            .layers
            .iter()
            .take(BLANK_LAYER as usize)
            .position(Slot::is_free)
            .ok_or(AllocationError::CantFit)? as u8;

        let id = SubTextureID {
            atlas_id: self.id,
            layer,
        };
        self.layers[layer as usize] = Slot::Used { id };

        let sub_texture = SubTexture {
            proxy: self.proxy.clone(),
            id,
            label,
            armed: true,
        };

        let image = if image.width() != LAYER_WIDTH_PIXELS
            || image.height() != LAYER_WIDTH_PIXELS
        {
            image.resize_to_fill(
                LAYER_WIDTH_PIXELS,
                LAYER_WIDTH_PIXELS,
                image::imageops::FilterType::Triangle,
            )
        } else {
            image
        };

        self.write_to_subtexture(&self.queue, &sub_texture, &image);

        Ok(sub_texture)
    }

    /// [`Queue`] an upload of a [`DynamicImage`] to a [`SubTexture`]'s layer.
    /// The image must be 256x256; it is converted to RGBA8 if needed.
    ///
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

        debug_assert_eq!(sub_texture.id.atlas_id, self.id);
        assert_eq!(
            (image.width(), image.height()),
            (LAYER_WIDTH_PIXELS, LAYER_WIDTH_PIXELS),
            "Image dimensions must match the Atlas layer dimensions."
        );

        // Borrow if the image is already RGBA8, convert otherwise.
        let rgba: std::borrow::Cow<image::RgbaImage> = match image.as_rgba8() {
            Some(rgba) => std::borrow::Cow::Borrowed(rgba),
            None => std::borrow::Cow::Owned(image.to_rgba8()),
        };

        // Schedule the image to be copied to the GPU. This does not block.
        // Data copy begins immediately and is finished at the next `submit`
        // call.
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture.inner,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: sub_texture.id.layer as u32,
                },
                aspect: wgpu::TextureAspect::All,
            },
            rgba.as_raw(),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(LAYER_WIDTH_PIXELS * 4),
                rows_per_image: Some(LAYER_WIDTH_PIXELS),
            },
            wgpu::Extent3d {
                width: LAYER_WIDTH_PIXELS,
                height: LAYER_WIDTH_PIXELS,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Return a leased layer to the [`Atlas`] for reuse. [`App`] calls this
    /// on [`SubTextureReleased`], which [`SubTexture`]s send on drop — call
    /// it directly only to reclaim a layer without waiting on the event loop.
    ///
    /// # Panics
    ///
    /// * If the [`SubTexture`] is not owned by this [`Atlas`].
    ///
    /// [`App`]: crate::app::App
    /// [`SubTextureReleased`]: crate::app::CrateEvent::SubTextureReleased
    pub fn free(&mut self, mut sub_texture: SubTexture<T>) {
        assert_eq!(sub_texture.id.atlas_id, self.id);
        // Disarm so the drop at the end of this scope doesn't send a
        // (redundant) release event.
        sub_texture.armed = false;
        let id = sub_texture.id;

        // If this triggers, a release event was double-handled somehow.
        debug_assert!(
            self.layers[id.layer as usize] == Slot::Used { id },
            "Attempted double free in Atlas."
        );
        self.layers[id.layer as usize] = Slot::Free;
    }
}
