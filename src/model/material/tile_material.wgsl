// Vertex shader

// Shared state between the WindowState and this shader.
struct WindowUniform {
    // Cursor logical position.
    cursor_position: vec2<f32>,
    /// This u8x4 contains the
    /// x: index of the selected tile
    selection: u32,
    /// Y blur (vertical motion blur). TODO: Implement. Two possible ways: a
    /// second render pass with a shader that blurs the texture, or we can pass
    /// the instance index to the fragment shader and, where samples are outside
    /// an instance's uv bounds, set the color to background color (currently
    /// black). The latter is probably faster, but migth have some artifacts
    /// near the edge of a tile where the blur is cut off. Still probably less
    /// noticeable than with no blur at all. 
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
    // TODO: Remove scroll offset. It's in try_layout_grid_positions now.
    scroll_offset: f32,
}

@group(1) @binding(0) // 1.
var<uniform> window: WindowUniform;


struct VertexInput {
    @location(0) position: vec2<f32>,
    @location(2) uv_coords: vec2<f32>,
    @builtin(instance_index) instance_index: u32,
};

struct InstanceInput {
    @location(5) color: vec4<f32>,
    @location(6) x_y_offsets: vec2<f32>,
    @location(7) reserved: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) p: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv_coords: vec2<f32>,
};

@vertex
fn vs_main(
    model: VertexInput,
    instance: InstanceInput,
) -> VertexOutput {
    var out: VertexOutput;

    // Base color is the instance color.
    out.color = instance.color;

    // Highlight the selected tile.
    let highlight = f32(model.instance_index == window.selection) / 4.0;
    out.color.x = highlight;
    out.color.y = highlight;
    out.color.z = highlight;

    // Offset the UV coords to match the tile by 1/16th of the texture. The
    // texture has room for 256 tiles of 256x256 pixels each.
    out.uv_coords = model.uv_coords;
    out.uv_coords.x += 1.0 / 16.0 * f32(model.instance_index % u32(16));
    out.uv_coords.y += 1.0 / 16.0 * f32(model.instance_index / u32(16));

    // The plane is 1x1. The top left coordinate of the tile is at origin (0,0).
    // `model.position.x * window.edge_length` scales so the tile is
    // edge_length * edge_length. The -1.0 and +1.0 offsets the tile so it's
    // at the top left corner of the screen, where the layout coordinates begin.
    // The tile's aspect ratio is corrected for here for the tile itself and
    // in the layout for the grid, the coordinates of which are in fragment
    // shader space where (0.0, 0.0) is top left and (1.0, 1.0) is bottom right.
    out.p.x = model.position.x * window.edge_length - 1.0 + instance.x_y_offsets.x;
    out.p.y = model.position.y * window.edge_length * window.aspect_ratio + 1.0 + instance.x_y_offsets.y;

    // This affects draw order, but tiles don't actually overlap so it doesn't
    // matter. If it's set, it gets used.
    out.p.z = f32(f32(model.instance_index) / 256.0);
    out.p.w = 1.0;

    return out;
}

// Fragment shader

@group(0) @binding(0)
var t_diffuse: texture_2d<f32>;
@group(0) @binding(1)
var s_diffuse: sampler;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    var sample = textureSample(t_diffuse, s_diffuse, in.uv_coords);

    sample.x += in.color.x;
    sample.y += in.color.y;
    sample.z += in.color.z;

    if window.touchpad_pressure > 0.0 {
        // Cursor shadow.
        let d = distance(in.p.xy, window.cursor_position) / 100.0 / window.edge_length;

        // Bing suggested this to make my gradient smoother. It works! Thanks Bing!
        let s = smoothstep(0.0, window.touchpad_pressure, d);

        sample.x *= s;
        sample.y *= s;
        sample.z *= s;
    }

    return vec4<f32>(sample.xyz, sample.w);
}