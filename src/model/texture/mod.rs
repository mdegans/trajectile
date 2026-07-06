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

// `wgpu` source` does this, and it's a good idea. On wasm the web backend is
// single-threaded and wgpu types are not Send/Sync there.
#[cfg(not(target_arch = "wasm32"))]
static_assertions::assert_impl_all!(Texture: Send, Sync);

impl Texture {
    pub fn new<'td>(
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
            wgpu::util::TextureDataOrder::default(),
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

    /// Create a square RGBA8 sRGB array texture with `layers` layers of
    /// `size` x `size` pixels. All layers start zero-initialized (transparent
    /// black); write to them with [`wgpu::Queue::write_texture`].
    pub fn new_array(
        label: std::borrow::Cow<'static, str>,
        device: &wgpu::Device,
        size: u32,
        layers: u32,
        sampler_descriptor: &wgpu::SamplerDescriptor,
        usage: wgpu::TextureUsages,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label.as_ref()),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage,
            view_formats: &[],
        });

        let sampler = device.create_sampler(sampler_descriptor);
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label.as_ref()),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        Self {
            label,
            inner: texture,
            sampler,
            view,
        }
    }
}
