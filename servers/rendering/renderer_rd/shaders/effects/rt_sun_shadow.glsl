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

#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_EXT_nonuniform_qualifier : require

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D depth_buffer;
layout(r16f, set = 0, binding = 2) uniform restrict writeonly image2D out_visibility;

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

layout(push_constant, std430) uniform Params {
	mat4 inv_projection;
	vec4 to_sun; // xyz: view-space unit direction toward the sun; w: tan of the disc's half angle
	ivec2 screen_size;
	uint frame;
	float t_max;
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

void main() {
	const ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(p, params.screen_size))) {
		return;
	}
	float depth = texelFetch(depth_buffer, p, 0).r;
	if (depth <= 0.0) {
		imageStore(out_visibility, p, vec4(1.0));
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
		imageStore(out_visibility, p, vec4(0.0));
		return;
	}
	float offset = max(0.01, 0.002 * length(vertex));
	vec3 o = vertex + N * offset;
	vec3 origin = (rq_params.view_to_world * vec4(o, 1.0)).xyz;
	vec3 direction = normalize(mat3(rq_params.view_to_world) * L);
	vec3 t = ray_query_shadow_transmittance(origin, direction, 0.001, params.t_max, rq_params.shadow_mask, RQ_ALPHA_LOD, rng);
	imageStore(out_visibility, p, vec4(dot(t, vec3(0.2126, 0.7152, 0.0722))));
}
