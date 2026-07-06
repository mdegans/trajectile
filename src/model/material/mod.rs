use wgpu::{Device, ShaderModuleDescriptor};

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
}

/// A [`Material`] describes how a [`Model`] should be rendered.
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
                        view_dimension: wgpu::TextureViewDimension::D2Array,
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
    ///
    /// [`Texture`]: crate::model::texture::Texture
    /// [`BindGroup`]: wgpu::BindGroup
    fn diffuse_bind_group(
        &self,
        device: &Device,
        texture: &texture::Texture,
    ) -> wgpu::BindGroup {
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

        bind_group
    }
}
