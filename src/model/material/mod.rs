use image::{DynamicImage, ImageResult};
use wgpu::{Device, Queue, ShaderModuleDescriptor};

use super::texture;

/// Default [`Material`]. This is the default material when a Mesh is converted
/// to a [`Model`] without a material. It's just the [`Material`] trait's
/// default implementation.
///
/// [`Model`]: crate::model::Model
pub struct DefaultMaterial;
impl Material for DefaultMaterial {}

pub struct TileMaterial;
impl Material for TileMaterial {
    fn load_shader_source(&self) -> wgpu::ShaderSource {
        wgpu::ShaderSource::Wgsl(include_str!("tile_material.wgsl").into())
    }

    fn load_diffuse_image(&self) -> ImageResult<DynamicImage> {
        let mut tilemap = image::RgbaImage::new(4096, 4096);
        let width = f64::from(tilemap.width());
        let height = f64::from(tilemap.height());

        for (x, y, pixel) in tilemap.enumerate_pixels_mut() {
            // Draw gradient with border every 16 pixels expanding from the
            // top-left corner.
            let r = f64::from(if (x + 1) % 16 == 0 {
                255.0
            } else {
                (x as f64 / width) * 255.0
            });
            let g = f64::from(if (x + 1) % 16 == 0 {
                255.0
            } else {
                (y as f64 / height) * 255.0
            });
            pixel[0] = r as u8;
            pixel[1] = g as u8;
            pixel[2] = 0;
            pixel[3] = 255;
        }

        Ok(DynamicImage::ImageRgba8(tilemap))
    }

    /// The tile material uses a linear filter for minification to make the
    /// tiles sharper and to reduce aliasing. Mag filter should still be
    /// nearest.
    fn diffuse_min_filter(&self) -> wgpu::FilterMode {
        wgpu::FilterMode::Linear
    }
}

/// A [`Material`] is a set of textures and parameters that describe how a
/// [`Model`] should be rendered.
///
/// Any `load` methods may perform blocking I/O. They will be called from an
/// asset loading thread pool.
///
/// [`Model`]: crate::model::Model
pub trait Material {
    /// `label` for the material. This is used for debugging. The default is
    /// the type name.
    fn label(&self) -> &str {
        std::any::type_name::<Self>()
    }

    /// [`ShaderSource`] for the [`Material`].
    ///
    /// [`ShaderSource`]: wgpu::ShaderSource
    fn load_shader_source(&self) -> wgpu::ShaderSource {
        wgpu::ShaderSource::Wgsl(include_str!("tile_material.wgsl").into())
    }

    /// Shader module descriptor.
    fn load_shader_module_descriptor(&self) -> ShaderModuleDescriptor {
        wgpu::ShaderModuleDescriptor {
            label: Some(self.label()),
            source: self.load_shader_source().into(),
        }
    }

    /// Load the shader module.
    fn load_shader_module(&self, device: &Device) -> wgpu::ShaderModule {
        device.create_shader_module(self.load_shader_module_descriptor())
    }

    /// Load the encoded diffuse data. `png` and `jpg` are supported.
    fn load_diffuse_bytes(&self) -> &[u8] {
        include_bytes!("default_material_diffuse.png")
    }

    /// Try to decode any [`diffuse_bytes`] into an image.
    ///
    /// [`diffuse_bytes`]: Material::diffuse_bytes
    fn load_diffuse_image(&self) -> ImageResult<DynamicImage> {
        image::load_from_memory(self.load_diffuse_bytes())
    }

    /// Diffuse texture usage.
    fn diffuse_texture_usage(&self) -> wgpu::TextureUsages {
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST
    }

    /// Diffuse view formats.
    fn diffuse_view_formats(&self) -> &[wgpu::TextureFormat] {
        &[]
    }

    /// Magnification filter for the diffuse texture. Defaults to [`Nearest`].
    ///
    /// [`Nearest`]: wgpu::FilterMode::Nearest
    fn diffuse_mag_filter(&self) -> wgpu::FilterMode {
        wgpu::FilterMode::Nearest
    }

    /// Minification filter for the diffuse texture. Defaults to [`Nearest`].
    ///
    /// [`Nearest`]: wgpu::FilterMode::Nearest
    fn diffuse_min_filter(&self) -> wgpu::FilterMode {
        wgpu::FilterMode::Nearest
    }

    /// Mipmap filter for the diffuse texture. Defaults to [`Nearest`].
    ///
    /// [`Nearest`]: wgpu::FilterMode::Nearest
    fn diffuse_mipmap_filter(&self) -> wgpu::FilterMode {
        wgpu::FilterMode::Nearest
    }

    /// Sampler descriptor for the diffuse texture.
    fn sampler_desc(&self) -> wgpu::SamplerDescriptor {
        wgpu::SamplerDescriptor {
            label: Some(self.label()),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: self.diffuse_mag_filter(),
            min_filter: self.diffuse_min_filter(),
            mipmap_filter: self.diffuse_mipmap_filter(),
            ..Default::default()
        }
    }

    /// Create diffuse texture, if any
    fn create_diffuse_texture(
        &self,
        label: std::borrow::Cow<'static, str>,
        device: &Device,
        queue: &Queue,
    ) -> ImageResult<texture::Texture> {
        let image = self.load_diffuse_image()?;

        texture::Texture::from_image_full(
            label,
            device,
            queue,
            &image,
            &self.sampler_desc(),
            self.diffuse_texture_usage(),
            self.diffuse_view_formats(),
        )
    }

    fn diffuse_bind_group_layout_descriptor(
        &self,
    ) -> wgpu::BindGroupLayoutDescriptor {
        wgpu::BindGroupLayoutDescriptor {
            label: Some(self.label()),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float {
                            filterable: true,
                        },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    // This should match the filterable field of the
                    // corresponding Texture entry above.
                    ty: wgpu::BindingType::Sampler(
                        wgpu::SamplerBindingType::Filtering,
                    ),
                    count: None,
                },
            ],
        }
    }

    fn diffuse_bind_group_layout(
        &self,
        device: &Device,
    ) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(
            &self.diffuse_bind_group_layout_descriptor(),
        )
    }

    /// Start copying the diffuse texture to the GPU and return the [`Texture`]
    /// and associated [`BindGroup`].
    fn diffuse_bind_group(
        &self,
        label: std::borrow::Cow<'static, str>,
        device: &Device,
        queue: &wgpu::Queue,
    ) -> ImageResult<(texture::Texture, wgpu::BindGroup)> {
        let texture = self.create_diffuse_texture(label, device, queue)?;

        let layout = self.diffuse_bind_group_layout(device);

        let label = format!("{} diffuse bind group", self.label());

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label.as_str()),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&texture.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&texture.sampler),
                },
            ],
        });

        Ok((texture, bind_group))
    }
}
