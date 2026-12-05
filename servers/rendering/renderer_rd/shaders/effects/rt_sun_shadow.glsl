#[compute]

#version 460

#VERSION_DEFINES

// hyper-games #261 (user 2026-12-05): RAY-TRACED SUN SHADOW MASK. One thread per pixel of the
// opaque pass: reconstruct the surface from the depth pre-pass and shoot one shadow ray
// toward the sun through the scene TLAS (the path tracer's, built for the raster view by
// RenderForwardClusteredPT, the same one the many-lights lamp shadows use). Output: the sun's
// visibility (1 lit .. 0 shadowed) per pixel; the opaque pass reads it instead of the cascades.
// The ray is jittered inside the sun's disc (softshadow_angle) per pixel and frame, so a sun with
// an angular size gets a penumbra that TAA / DLSS resolve; with size 0 the shadow is hard.
//
// Ray resolution (user 2026-12-05, directional_shadow/ray_traced_resolution): with scale 2 or 4 the
// trace runs one ray per 2x2 / 4x4 block, from one pixel of the block that changes every frame
// (sample_pixel), into a low-res mask. MODE_UPSAMPLE then fills every full-res pixel from the 3x3
// low-res samples around it, weighted by distance and by how close each sample's depth is to the
// pixel's own (so a shadow does not bleed across a depth edge). TAA / DLSS smooth the rest.

#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_EXT_nonuniform_qualifier : require

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D depth_buffer;
#ifdef MODE_UPSAMPLE
layout(set = 0, binding = 1) uniform sampler2D lowres_visibility;
#endif
// Trace: the low-res mask (or the full-res one at scale 1). Upsample: the full-res mask.
// r = visibility, g = the traced pixel's view distance (-z; SKY_Z for sky), so the upsample needs no
// depth fetch + unprojection per sample. The opaque pass reads r.
layout(rg16f, set = 0, binding = 2) uniform restrict writeonly image2D out_visibility;
#define SKY_Z 65000.0

#ifndef MODE_UPSAMPLE
#include "../raytracing/raytracing_inc.glsl"

#include "../raytracing/raytracing_hit_inc.glsl"

// Sets 1 and 2 are declared EXACTLY like many_lights_shade.glsl's USE_RAY_QUERY_SHADOWS build, so
// the uniform sets RenderForwardClusteredPT builds for that shader bind here too.
layout(set = 1, binding = 0) uniform accelerationStructureEXT tlas;

layout(set = 1, binding = 1, std430) readonly buffer GeometryBuffer {
	GeometryData geometries[];
};

layout(set = 1, binding = 2, std430) readonly buffer MaterialBuffer {
	MaterialData materials[];
};

#include "../raytracing/raytracing_entry_material_inc.glsl"

layout(set = 1, binding = 3) uniform sampler SAMPLER_LINEAR_WITH_MIPMAPS_REPEAT;

layout(set = 1, binding = 4, std140) uniform RayQueryParams {
	mat4 view_to_world;
	uint shadow_mask; // shadow-caster groups of the TLAS mask, without the SELF_SHADOWING group
	uint pad0;
	uint pad1;
	uint pad2;
}
rq_params;

layout(set = 2, binding = 4) uniform texture2D bindless_textures[];

#include "../raytracing/raytracing_shadow_query_inc.glsl"

#define RQ_ALPHA_LOD 2.0
#endif

layout(push_constant, std430) uniform Params {
	mat4 inv_projection;
	vec4 to_sun; // xyz: view-space unit direction toward the sun; w: tan of the disc's half angle
	ivec2 screen_size;
	uint frame;
	float t_max;
	ivec2 lowres_size; // the trace's grid: ceil(screen_size / scale)
	uint scale; // 1, 2 or 4
	uint pad;
}
params;

uint pcg(uint v) {
	uint state = v * 747796405u + 2891336453u;
	uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
	return (word >> 22u) ^ word;
}

vec3 view_pos(ivec2 q) {
	q = clamp(q, ivec2(0), params.screen_size - 1);
	vec2 uv = (vec2(q) + 0.5) / vec2(params.screen_size);
	vec4 pv = params.inv_projection * vec4(uv * 2.0 - 1.0, texelFetch(depth_buffer, q, 0).r, 1.0);
	return pv.xyz / pv.w;
}

// The geometric normal from depth alone, so the pre-pass can stay depth-only (a normal + roughness
// pre-pass runs every material's fragment shader: +1 ms in the Mountain's caves, hyper-games #261).
// Per axis, the neighbour on the same surface is the one with the smaller depth step: that keeps
// silhouette pixels from bending toward the background. Only the ray offset and the "faces away
// from the sun" test read it; the opaque pass shades with its own normal.
vec3 depth_normal(ivec2 p, vec3 c) {
	vec3 l = view_pos(p - ivec2(1, 0));
	vec3 r = view_pos(p + ivec2(1, 0));
	vec3 d = view_pos(p - ivec2(0, 1));
	vec3 u = view_pos(p + ivec2(0, 1));
	vec3 dx = abs(r.z - c.z) < abs(c.z - l.z) ? r - c : c - l;
	vec3 dy = abs(u.z - c.z) < abs(c.z - d.z) ? u - c : c - d;
	vec3 n = normalize(cross(dy, dx));
	return dot(n, c) > 0.0 ? -n : n; // toward the camera (view space, camera at the origin)
}

// The full-res pixel low-res texel lp traces this frame: one of its scale x scale block, picked per
// block and frame. Both modes compute it the same way, so the upsample knows where each sample is.
ivec2 sample_pixel(ivec2 lp) {
	if (params.scale <= 1u) {
		return lp;
	}
	uint h = pcg(uint(lp.x) * 73856093u ^ uint(lp.y) * 19349663u ^ params.frame * 83492791u);
	ivec2 o = ivec2(h % params.scale, (h / params.scale) % params.scale);
	return min(lp * int(params.scale) + o, params.screen_size - 1);
}

#ifdef MODE_UPSAMPLE

void main() {
	const ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(p, params.screen_size))) {
		return;
	}
	if (texelFetch(depth_buffer, p, 0).r <= 0.0) {
		imageStore(out_visibility, p, vec4(1.0, SKY_Z, 0.0, 0.0));
		return;
	}
	float zp = -view_pos(p).z;
	// Depths within ~1 % (plus 2 cm) count as the same surface.
	float tolerance = 0.01 * abs(zp) + 0.02;
	ivec2 bl = p / int(params.scale);
	float sum = 0.0;
	float wsum = 0.0;
	float best_dz = 1e30;
	float best_vis = 1.0;
	for (int dy = -1; dy <= 1; dy++) {
		for (int dx = -1; dx <= 1; dx++) {
			ivec2 lp = bl + ivec2(dx, dy);
			if (any(lessThan(lp, ivec2(0))) || any(greaterThanEqual(lp, params.lowres_size))) {
				continue;
			}
			vec2 vz = texelFetch(lowres_visibility, lp, 0).rg;
			if (vz.y >= SKY_Z) {
				continue; // a sky sample says nothing about a surface
			}
			ivec2 sp = sample_pixel(lp);
			float vis = vz.x;
			float dz = abs(vz.y - zp);
			if (dz < best_dz) {
				best_dz = dz;
				best_vis = vis;
			}
			vec2 d = vec2(sp - p) / float(params.scale);
			float w = exp(-dot(d, d)) * exp(-dz / tolerance);
			sum += vis * w;
			wsum += w;
		}
	}
	// No sample on this surface (a thin object, an edge): take the one closest in depth.
	imageStore(out_visibility, p, vec4(wsum > 1e-4 ? sum / wsum : best_vis, zp, 0.0, 0.0));
}

#else

void main() {
	const ivec2 lp = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(lp, params.lowres_size))) {
		return;
	}
	const ivec2 p = sample_pixel(lp);
	float depth = texelFetch(depth_buffer, p, 0).r;
	if (depth <= 0.0) {
		imageStore(out_visibility, lp, vec4(1.0, SKY_Z, 0.0, 0.0));
		return;
	}
	vec2 uv = (vec2(p) + 0.5) / vec2(params.screen_size);
	vec4 pv = params.inv_projection * vec4(uv * 2.0 - 1.0, depth, 1.0);
	vec3 vertex = pv.xyz / pv.w;
	vec3 N = depth_normal(p, vertex);
	vec3 L = params.to_sun.xyz;

	uint rng = pcg(uint(p.x) + uint(p.y) * 65536u + params.frame * 0x9E3779B9u);
	if (params.to_sun.w > 0.0) {
		// A uniform point on the sun's disc, in the plane perpendicular to L.
		vec3 t1 = normalize(abs(L.y) < 0.99 ? cross(L, vec3(0.0, 1.0, 0.0)) : cross(L, vec3(1.0, 0.0, 0.0)));
		vec3 t2 = cross(L, t1);
		float r = sqrt(rand(rng)) * params.to_sun.w;
		float a = rand(rng) * 6.28318530718;
		L = normalize(L + (t1 * cos(a) + t2 * sin(a)) * r);
	}

	// Facing away from the sun: the surface shadows itself, no ray needed.
	if (dot(N, L) <= 0.0) {
		imageStore(out_visibility, lp, vec4(0.0, -vertex.z, 0.0, 0.0));
		return;
	}
	float offset = max(0.01, 0.002 * length(vertex));
	vec3 o = vertex + N * offset;
	vec3 origin = (rq_params.view_to_world * vec4(o, 1.0)).xyz;
	vec3 direction = normalize(mat3(rq_params.view_to_world) * L);
	vec3 t = ray_query_shadow_transmittance(origin, direction, 0.001, params.t_max, rq_params.shadow_mask, RQ_ALPHA_LOD, rng);
	imageStore(out_visibility, lp, vec4(dot(t, vec3(0.2126, 0.7152, 0.0722)), -vertex.z, 0.0, 0.0));
}

#endif
