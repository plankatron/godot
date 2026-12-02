#[compute]

#version 450

#VERSION_DEFINES

// hyper-games #259 S2: MIN depth pyramid for GPU occlusion culling.
// Reverse-Z (1 = near, 0 = far), so MIN keeps the FARTHEST depth under a
// texel: an object is hidden only if it is behind everything there.
// Level 0 is the power-of-two size at or below the depth buffer, so every
// later level is an exact 2x2 reduction. Each level-0 texel covers 1-2
// source pixels per axis and reads every pixel it touches (conservative).

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#if defined(MODE_LEVEL0_MSAA)
layout(set = 0, binding = 0) uniform sampler2DMS source_ms;
#else
layout(set = 0, binding = 0) uniform sampler2D source;
#endif

#if defined(MODE_DEBUG)
layout(rgba8, set = 0, binding = 1) uniform restrict writeonly image2D dest;
#else
layout(r32f, set = 0, binding = 1) uniform restrict writeonly image2D dest;
#endif

layout(push_constant, std430) uniform Params {
	ivec2 source_size;
	ivec2 dest_size;
	int sample_count;
	int source_mip;
	float z_near;
	float z_far;
}
params;

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pos, params.dest_size))) {
		return;
	}

#if defined(MODE_LEVEL0) || defined(MODE_LEVEL0_MSAA)
	// Source pixel range covered by this texel: [floor(p*s/d), ceil((p+1)*s/d)).
	ivec2 from = (pos * params.source_size) / params.dest_size;
	ivec2 to = min(((pos + 1) * params.source_size + params.dest_size - 1) / params.dest_size, params.source_size);
	float depth = 1.0;
	for (int y = from.y; y < to.y; y++) {
		for (int x = from.x; x < to.x; x++) {
#if defined(MODE_LEVEL0_MSAA)
			for (int s = 0; s < params.sample_count; s++) {
				depth = min(depth, texelFetch(source_ms, ivec2(x, y), s).r);
			}
#else
			depth = min(depth, texelFetch(source, ivec2(x, y), 0).r);
#endif
		}
	}
	imageStore(dest, pos, vec4(depth));
#endif

#if defined(MODE_REDUCE)
	// Power-of-two chain: exact 2x2, clamped once an axis reaches 1 texel.
	ivec2 last = params.source_size - 1;
	ivec2 base = pos * 2;
	float depth = texelFetch(source, min(base, last), 0).r;
	depth = min(depth, texelFetch(source, min(base + ivec2(1, 0), last), 0).r);
	depth = min(depth, texelFetch(source, min(base + ivec2(0, 1), last), 0).r);
	depth = min(depth, texelFetch(source, min(base + ivec2(1, 1), last), 0).r);
	imageStore(dest, pos, vec4(depth));
#endif

#if defined(MODE_DEBUG)
	// Show one mip, stretched over the screen: log distance as grey, sky blue.
	vec2 uv = (vec2(pos) + 0.5) / vec2(params.dest_size);
	ivec2 mip_size = max(params.source_size >> params.source_mip, ivec2(1));
	float depth = texelFetch(source, min(ivec2(uv * vec2(mip_size)), mip_size - 1), params.source_mip).r;
	vec4 color = vec4(0.15, 0.25, 0.6, 1.0);
	if (depth > 0.0) {
		float n = params.z_near;
		float f = params.z_far;
		float dist = n * f / (depth * (f - n) + n);
		float t = clamp(log(dist / n) / log(f / n), 0.0, 1.0);
		color = vec4(vec3(1.0 - t), 1.0);
	}
	imageStore(dest, pos, color);
#endif
}
