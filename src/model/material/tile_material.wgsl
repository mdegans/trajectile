// Vertex shader

// Shared state between the crate::window::Window and this shader.
struct WindowUniform {
    // Cursor logical position.
    cursor_position: vec2<f32>,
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
}

// Shared state between the crate::menu::Menu and this shader.
struct MenuUniform {
    selected: u32,
    visibility: f32,
    edge_length: f32,
    aspect_ratio: f32,
}

@group(1) @binding(0)
var<uniform> window: WindowUniform;

@group(1) @binding(1)
var<uniform> menu: MenuUniform;

struct VertexInput {
    @location(0) position: vec2<f32>,
    @location(1) uv_coords: vec2<f32>,
    @builtin(instance_index) instance_index: u32,
};

struct InstanceInput {
    @location(2) color: vec4<f32>,
    @location(3) offset_x_y: vec2<f32>,
    @location(4) offset_u_v: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) p: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv_coords: vec2<f32>,
};

// TODO: Inline the geometry. We can cut out a bunch of code in the app logic if
// we create it here directly. We can fake motion blur by making the upper and
// lower vertices of the quad slightly transparent. The tile will have a "Tail"
// that fades out as it moves, and it's stupid easy to do. We are just moving
// some vertices around. On the leading edge, the vertices are set to the same
// position as the leading edge. On the tail, they are set to the previous
// position. The previous position is stored in a uniform buffer. It will not
// blur the texture, but it will blur the tail of the tile, which has a jarring
// transition between the tile and the background. It will look like the tile is
// sliding instead of a bunch of squares overlayed oddly as it does now. Within
// the tile we can probably filter vertically to fix the inside of each tile. We
// just need to make a 1d blur kernel and apply it to each column of the
// texture. We would need a separate buffer for that, so it might not be worth
// it. Or we can chop this file up into pieces and generate it dynamically on
// app init. That would be a lot of work, but it would be a lot of fun too.
//
// The goal here is to have a blur that is fast enough to run on nearly anything
// and it should look good enough to work, especially if we set the texture
// repeat mode to clamp to edge. That way the blur will streak off the tail of
// the tile "correctly" if we're clever with our UV coords. We don't need to
// blur the inside of the tile.

@vertex
fn vs_main(
    model: VertexInput,
    instance: InstanceInput,
) -> VertexOutput {
    var out: VertexOutput;

    // Base color is the instance color.
    out.color = instance.color;
    out.color.x *= menu.visibility;
    out.color.y *= menu.visibility;
    out.color.z *= menu.visibility;
    out.color.w *= menu.visibility;

    // UV coords are the model UV coords.
    out.uv_coords += model.uv_coords + instance.offset_u_v;

    // Offset the UV coords to match the tile by 1/16th of the texture. The
    // texture has room for 256 tiles of 256x256 pixels each.

    // The plane is 1x1. The top left coordinate of the tile is at origin (0,0).
    // `model.position.x * window.edge_length` scales so the tile is
    // edge_length * edge_length. The -1.0 and +1.0 offsets the tile so it's
    // at the top left corner of the screen, where the layout coordinates begin.
    // The tile's aspect ratio is corrected for here for the tile itself and
    // in the layout for the grid, the coordinates of which are in fragment
    // shader space where (0.0, 0.0) is top left and (1.0, 1.0) is bottom right.
    out.p.x = model.position.x * menu.edge_length - 1.0 + instance.offset_x_y.x;
    out.p.y = model.position.y * menu.edge_length * menu.aspect_ratio + 1.0 + instance.offset_x_y.y;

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

    sample += in.color;

    if window.touchpad_pressure > 0.0 {
        // Cursor shadow.
        let d = distance(in.p.xy, window.cursor_position) / 100.0 / menu.edge_length;

        // Bing suggested this to make my gradient smoother. It works! Thanks Bing!
        let s = smoothstep(0.0, window.touchpad_pressure, d);

        sample.x *= s;
        sample.y *= s;
        sample.z *= s;
    } else {
        // Find some work to put here. Something that can't happen with the
        // cursor down and with similar complexity to the above.
    }

    return sample;
}