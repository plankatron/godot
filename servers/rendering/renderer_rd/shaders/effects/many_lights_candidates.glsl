#[compute]

#version 450

#VERSION_DEFINES

// hyper-games #261 M1: big-tile light candidates (stochastic tile-based lighting).
//
// One workgroup per 128x128 px screen tile:
//  1. Reduce the tile's depth range from the depth pre-pass and build the tile's
//     view-space AABB (the convex hull of its frustum slab).
//  2. Split all omni + spot lights into 16 strata (light index mod 16). Each of 16
//     threads picks ONE light from its stratum by single-pass weighted reservoir
//     sampling with a CONSERVATIVE weight: |colour luminance| x distance falloff at
//     the AABB's closest point (0 only where the light cannot reach any pixel of
//     the tile). Output per stratum: the light and 1/p = W_stratum / w_light.
//
// Sum over strata of f(pick) / p(pick) is an unbiased estimate of the tile's total
// direct light at any of its pixels, because p > 0 wherever f can be > 0. The
// opaque pass then resamples 1..4 of these 16 per pixel (see scene_forward_clustered.glsl).
// Spot cones are not used in the weight yet (conservative, only less efficient).

#define TILE_SIZE 128
#define STRATA 16
#define SETS 4 // independent candidate sets per tile; each pixel uses one at random (decorrelates the tile)
#define EMPTY_SLOT 0xFFFFFFFFu
#define SPOT_BIT 0x80000000u

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

#include "../light_data_inc.glsl"

layout(set = 0, binding = 0) uniform sampler2D depth_buffer;

layout(set = 0, binding = 1, std430) restrict readonly buffer OmniLights {
	LightData data[];
}
omni_lights;

layout(set = 0, binding = 2, std430) restrict readonly buffer SpotLights {
	LightData data[];
}
spot_lights;

// Per tile, SETS x STRATA entries (set-major) of uvec2(light | SPOT_BIT or EMPTY_SLOT, floatBitsToUint(1 / p)).
layout(set = 0, binding = 3, std430) restrict writeonly buffer Candidates {
	uvec2 data[];
}
candidates;

layout(push_constant, std430) uniform Params {
	mat4 inv_projection;
	ivec2 screen_size;
	ivec2 tile_count;
	uint omni_count;
	uint spot_count;
	uint frame;
	uint pad;
}
params;

shared uint tile_depth_min; // reverse-Z: largest value = nearest
shared uint tile_depth_max;
shared vec3 tile_aabb_min;
shared vec3 tile_aabb_max;

uint hash(uint x) {
	x ^= x >> 16;
	x *= 0x7feb352dU;
	x ^= x >> 15;
	x *= 0x846ca68bU;
	x ^= x >> 16;
	return x;
}

float random01(inout uint state) {
	state = hash(state);
	return float(state >> 8) * (1.0 / 16777216.0);
}

vec3 view_position(vec2 uv, float depth) {
	vec4 p = params.inv_projection * vec4(uv * 2.0 - 1.0, depth, 1.0);
	return p.xyz / p.w;
}

float falloff(float distance, float inv_radius, float decay) {
	// Same curve as get_omni_attenuation() in the scene shaders.
	float nd = distance * inv_radius;
	nd *= nd;
	nd *= nd;
	nd = max(1.0 - nd, 0.0);
	nd *= nd;
	return nd * pow(max(distance, 0.0001), -decay);
}

float light_weight(LightData light) {
	vec3 closest = clamp(light.position, tile_aabb_min, tile_aabb_max);
	float d = length(light.position - closest);
	if (d * light.inv_radius >= 1.0) {
		return 0.0;
	}
	float luminance = abs(dot(light.color, vec3(0.2126, 0.7152, 0.0722)));
	return luminance * falloff(d, light.inv_radius, light.attenuation);
}

void main() {
	const ivec2 tile = ivec2(gl_WorkGroupID.xy);
	const uint local = gl_LocalInvocationIndex;
	const uint tile_index = uint(tile.y * params.tile_count.x + tile.x);

	if (local == 0) {
		tile_depth_min = floatBitsToUint(1.0);
		tile_depth_max = 0u;
	}
	barrier();

	// 1. Depth range: each thread reads an 8x8 block of the 128x128 tile.
	const ivec2 tile_origin = tile * TILE_SIZE;
	const ivec2 block_origin = tile_origin + ivec2(gl_LocalInvocationID.xy) * 8;
	uint local_min = floatBitsToUint(1.0);
	uint local_max = 0u;
	for (int y = 0; y < 8; y++) {
		for (int x = 0; x < 8; x++) {
			ivec2 p = block_origin + ivec2(x, y);
			if (any(greaterThanEqual(p, params.screen_size))) {
				continue;
			}
			float d = texelFetch(depth_buffer, p, 0).r;
			if (d <= 0.0) {
				continue; // far plane / sky: no surface to light
			}
			uint bits = floatBitsToUint(d); // non-negative floats order like uints
			local_min = min(local_min, bits);
			local_max = max(local_max, bits);
		}
	}
	atomicMin(tile_depth_min, local_min);
	atomicMax(tile_depth_max, local_max);
	barrier();

	const bool empty_tile = tile_depth_max == 0u;

	if (local == 0 && !empty_tile) {
		vec2 uv0 = vec2(tile_origin) / vec2(params.screen_size);
		vec2 uv1 = vec2(min(tile_origin + TILE_SIZE, params.screen_size)) / vec2(params.screen_size);
		float dn = uintBitsToFloat(tile_depth_max); // nearest
		float df = uintBitsToFloat(tile_depth_min); // farthest
		vec3 lo = vec3(1e30);
		vec3 hi = vec3(-1e30);
		for (int i = 0; i < 8; i++) {
			vec2 uv = vec2((i & 1) != 0 ? uv1.x : uv0.x, (i & 2) != 0 ? uv1.y : uv0.y);
			vec3 v = view_position(uv, (i & 4) != 0 ? df : dn);
			lo = min(lo, v);
			hi = max(hi, v);
		}
		tile_aabb_min = lo;
		tile_aabb_max = hi;
	}
	barrier();

	if (local >= STRATA * SETS) {
		return;
	}
	const uint stratum = local % STRATA;

	const uint out_index = tile_index * STRATA * SETS + local;
	if (empty_tile) {
		candidates.data[out_index] = uvec2(EMPTY_SLOT, 0u);
		return;
	}

	// 2. One weighted pick per stratum over omni then spot lights (global index space).
	uint rng = hash(tile_index * 0x9E3779B9u ^ hash(params.frame * STRATA * SETS + local));
	const uint total = params.omni_count + params.spot_count;
	float weight_sum = 0.0;
	float picked_weight = 0.0;
	uint picked = EMPTY_SLOT;
	for (uint i = stratum; i < total; i += STRATA) {
		float w;
		uint encoded;
		if (i < params.omni_count) {
			w = light_weight(omni_lights.data[i]);
			encoded = i;
		} else {
			uint s = i - params.omni_count;
			w = light_weight(spot_lights.data[s]);
			encoded = s | SPOT_BIT;
		}
		if (w <= 0.0) {
			continue;
		}
		weight_sum += w;
		if (random01(rng) * weight_sum < w) {
			picked = encoded;
			picked_weight = w;
		}
	}

	if (picked == EMPTY_SLOT) {
		candidates.data[out_index] = uvec2(EMPTY_SLOT, 0u);
	} else {
		candidates.data[out_index] = uvec2(picked, floatBitsToUint(weight_sum / picked_weight));
	}
}
