// Vertex shader

// Shared state between the crate::window::Window and this shader.
struct WindowUniform {
    // Cursor logical p.
    cursor_p: vec2<f32>,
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

@group(0) @binding(0)
var<uniform> window: WindowUniform;

@group(0) @binding(1)
var<uniform> menu: MenuUniform;

struct VertexInput {
    @location(0) p: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @builtin(instance_index) instance_index: u32,
    @builtin(vertex_index) vertex_index: u32,
};

struct InstanceInput {
    @location(2) color: vec4<f32>,
    @location(3) offset_x_y: vec2<f32>,
    @location(4) offset_uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) p: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,
};

// TODO: Inline the geometry. We can cut out a bunch of code in the app logic if
// we create it here directly. We can fake motion blur by making the upper and
// lower vertices of the quad slightly transparent. The tile will have a "Tail"
// that fades out as it moves, and it's stupid easy to do. We are just moving
// some vertices around. On the leading edge, the vertices are set to the same
// p as the leading edge. On the tail, they are set to the previous
// p. The previous p is stored in a uniform buffer. It will not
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

const BACKGROUND_VERTEX_POSITIONS = array<vec2<f32>, 4>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 1.0),
);

@vertex
fn vs_main(
    in: VertexInput,
    instance: InstanceInput,
) -> VertexOutput {
    var out: VertexOutput;

    // UV coords are the in's UV coords plus the instance's offset.
    out.uv = in.uv + instance.offset_uv;

    // The plane is 1x1. The top left coordinate of the tile is at origin (0,0).
    // `in.p.x * window.edge_length` scales so the tile is edge_length
    // * edge_length.
    if in.instance_index == u32(0) {
        // The first instance is the background. It is drawn behind everything.
        // out.p.x = (in.p.x * 2.0) - 1.0;
        // out.p.y = (in.p.y * 2.0 * menu.aspect_ratio) + 1.0;
        switch in.vertex_index {
            case 0u: {
                out.p.x = -1.0;
                out.p.y = 1.0;
            }
            case 1u: {
                out.p.x = -1.0;
                out.p.y = -1.0;
            }
            case 2u: {
                out.p.x = 1.0;
                out.p.y = -1.0;
            }
            case 3u: {
                out.p.x = 1.0;
                out.p.y = 1.0;
            }
            case default: { 
                // unreachable
                out.p = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            }
        }
        
        // Out color is the identity color, because we multiply in the fragment
        // shader.
        // TODO: I think we can do it with addition, but every time I try I
        // break the blending. It isn't very important. It's just bothering me.
        out.color = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    } else {
        // The rest of the instances are tiles. They are drawn on top of the
        // background.
        out.p.x = in.p.x * menu.edge_length - 1.0 + instance.offset_x_y.x;
        out.p.y = in.p.y * menu.edge_length * menu.aspect_ratio + 1.0 + instance.offset_x_y.y;

        // Base color is the instance color.
        out.color = instance.color;

        // Which is multiplied by the menu visibility.
        out.color.w *= menu.visibility;
        out.color.x *= menu.visibility;
        out.color.y *= menu.visibility;
        out.color.z *= menu.visibility;
    }

    // Instances with a higher index are drawn on top.
    out.p.z = 1.0 - f32(f32(in.instance_index) / 256.0);
    out.p.w = 1.0;

    return out;
}

// Fragment shader

@group(1) @binding(0)
var t_diffuse: texture_2d<f32>;
@group(1) @binding(1)
var s_diffuse: sampler;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    var sample = textureSample(t_diffuse, s_diffuse, in.uv);

    sample *= in.color;

    if window.touchpad_pressure > 0.0 {
        // Cursor shadow.
        let d = distance(in.p.xy, window.cursor_p) / 100.0 / menu.edge_length;

        // Bing suggested this to make my gradient smoother. It works! Thanks
        // Bing! I pasted in a screenshot and asked a question, and they gave me
        // a great answer.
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