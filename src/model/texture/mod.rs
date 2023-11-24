// from "Learn Wgpu"
//
// The original code had the sampler bundled in with the texture, but I wanted
// to separate them to use the same sampler for multiple textures.
use wgpu::util::DeviceExt;

pub mod atlas;

/// A [`Texture`] is a [`wgpu::Texture`] with a [`wgpu::Sampler`] and a bunch of
/// other texture-related boilerlate.
#[derive(Debug)]
pub struct Texture {
    pub label: std::borrow::Cow<'static, str>,
    pub inner: wgpu::Texture,
    pub sampler: wgpu::Sampler,
    pub view: wgpu::TextureView,
}

// `wgpu` source` does this, and it's a good idea.
static_assertions::assert_impl_all!(Texture: Send, Sync);

impl Texture {
    pub fn from_bytes_full<'td>(
        label: std::borrow::Cow<'static, str>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
        sampler_desc: &wgpu::SamplerDescriptor,
        usage: wgpu::TextureUsages,
        view_formats: &[wgpu::TextureFormat],
    ) -> image::ImageResult<Self> {
        let img = image::load_from_memory(bytes)?;
        Self::from_image_full(
            label,
            device,
            queue,
            &img,
            sampler_desc,
            usage,
            view_formats,
        )
    }

    /// Create a [`Texture`] from a DynamicImage with the follwing settings:
    ///
    /// * address modes are clamp to edge
    /// * all filters are [`wgpu::FilterMode::Nearest`]
    ///
    /// The rest is whatever the default is. Currently the goal is a menu app
    /// with tiles, and it's 2d so there shouldn't be any mipmaps or anything.
    ///
    /// It is easier to
    pub fn from_image(
        label: std::borrow::Cow<'static, str>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        img: &image::DynamicImage,
    ) -> image::ImageResult<Self> {
        Self::from_image_full(
            label,
            device,
            queue,
            img,
            &wgpu::SamplerDescriptor {
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Nearest,
                min_filter: wgpu::FilterMode::Nearest,
                mipmap_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            },
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            &[],
        )
    }

    pub fn from_image_full<'td>(
        label: std::borrow::Cow<'static, str>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        img: &image::DynamicImage,
        sampler_descriptor: &wgpu::SamplerDescriptor,
        usage: wgpu::TextureUsages,
        view_formats: &[wgpu::TextureFormat],
    ) -> image::ImageResult<Self> {
        let height = img.height();
        let width = img.width();

        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let texture_descriptor = match img {
            image::DynamicImage::ImageRgba8(_) => wgpu::TextureDescriptor {
                label: Some(label.as_ref()),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage,
                view_formats,
            },
            image::DynamicImage::ImageLuma8(_) => wgpu::TextureDescriptor {
                label: Some(label.as_ref()),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage,
                view_formats,
            },
            image::DynamicImage::ImageLumaA8(_) => wgpu::TextureDescriptor {
                label: Some(label.as_ref()),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rg8Unorm,
                usage,
                view_formats,
            },
            image::DynamicImage::ImageRgb8(_) => {
                unimplemented!("Because 4 is better than 3.")
            }
            image::DynamicImage::ImageLuma16(_) => wgpu::TextureDescriptor {
                label: Some(label.as_ref()),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R16Unorm,
                usage,
                view_formats,
            },
            image::DynamicImage::ImageLumaA16(_) => wgpu::TextureDescriptor {
                label: Some(label.as_ref()),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rg16Unorm,
                usage,
                view_formats,
            },
            image::DynamicImage::ImageRgb16(_) => {
                unimplemented!("Because 4 is better than 3.")
            }
            image::DynamicImage::ImageRgba16(_) => wgpu::TextureDescriptor {
                label: Some(label.as_ref()),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Unorm,
                usage,
                view_formats,
            },
            image::DynamicImage::ImageRgb32F(_) => {
                unimplemented!("Because 4 is better than 3.")
            }
            image::DynamicImage::ImageRgba32F(_) => wgpu::TextureDescriptor {
                label: Some(label.as_ref()),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage,
                view_formats,
            },
            _ => unimplemented!("There is a new image type. Bother the devs."),
        };

        let texture = device.create_texture_with_data(
            queue,
            &texture_descriptor,
            img.as_bytes(),
        );

        let sampler = device.create_sampler(sampler_descriptor);
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label.as_ref()),
            format: Some(texture_descriptor.format),
            ..Default::default()
        });

        Ok(Self {
            label,
            inner: texture.into(),
            sampler,
            view,
        })
    }

    pub fn into_wgpu(self) -> wgpu::Texture {
        self.inner
    }
}
