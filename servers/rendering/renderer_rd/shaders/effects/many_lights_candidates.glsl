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
//
// DEPTH SLABS (hyper-games #261, the "tile squares"): a tile that covers a near wall AND the far
// room got ONE AABB spanning both, so its picks went to lamps that light only the far part; a
// near pixel then found few usable picks (p_hat 0) -> sparse speckle with hard tile edges. Each
// tile is now split at the geometric mean of its nearest/farthest view distance into SLABS = 2
// slabs, each with the AABB of its own pixels and its own candidates. Per tile: one header entry
// (x = split distance, float bits) then SLABS x SETS x STRATA entries; a pixel picks its slab
// from its own view distance.

#define TILE_SIZE 128
#define STRATA 16
#define SETS 4 // independent candidate sets per tile; each pixel uses one at random (decorrelates the tile)
#define SLABS 2
#define TILE_STRIDE (1u + SLABS * SETS * STRATA)
#define EMPTY_SLOT 0xFFFFFFFFu
#define SPOT_BIT 0x80000000u
#define AREA_STRATA 4u // of the STRATA, for area lights when there are any
#define AREA_BIT 0x40000000u // area lights (full-res path only; see AREA LIGHTS below)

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

// AREA LIGHTS (hyper-games #261, user 12-06): AreaLight3Ds join the pool after omni + spot (global
// index omni_count + spot_count + i, encoded i | AREA_BIT). Their shading is LTC: diffuse = color *
// form factor * attenuation_raw(d) * d^2 with d the distance to the closest point of the rectangle
// (light_process_area()), and the form factor <= min(1, A / (pi d^2)). So the weight is luminance *
// falloff(d) * min(d^2, A / pi), with d the distance from the slab AABB to the rectangle (AABB to
// center minus the half diagonal, conservative), and 0 only when the whole AABB is behind the
// rectangle's emitting side or out of range. area_count is 0 when the half-res pass reads these
// candidates (it has no area-light shading).
layout(set = 0, binding = 4, std430) restrict readonly buffer AreaLights {
	LightData data[];
}
area_lights;

// Per tile: header uvec2(floatBitsToUint(split view distance), 0), then SLABS x SETS x STRATA entries
// (slab-major, then set) of uvec2(light | SPOT_BIT or EMPTY_SLOT, floatBitsToUint(1 / p)).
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
	uint area_count;
}
params;

shared uint tile_depth_min; // reverse-Z: largest value = nearest
shared uint tile_depth_max;
shared float tile_split;
shared uint slab_depth_min[SLABS];
shared uint slab_depth_max[SLABS];
shared vec3 slab_aabb_min[SLABS];
shared vec3 slab_aabb_max[SLABS];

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

float view_distance(vec2 uv, float depth) {
	return -view_position(uv, depth).z;
}

float light_weight(LightData light, uint slab) {
	vec3 closest = clamp(light.position, slab_aabb_min[slab], slab_aabb_max[slab]);
	float d = length(light.position - closest);
	if (d * light.inv_radius >= 1.0) {
		return 0.0;
	}
	float luminance = abs(dot(light.color, vec3(0.2126, 0.7152, 0.0722)));
	return luminance * falloff(d, light.inv_radius, light.attenuation);
}

float area_light_weight(LightData light, uint slab) {
	const float A = length(light.area_width) * length(light.area_height);
	if (A <= 0.0) {
		return 0.0;
	}
	// Emits only toward +direction (light_process_area: dot(direction, vertex - position) > 0).
	bool any_front = false;
	for (int i = 0; i < 8; i++) {
		vec3 c = vec3((i & 1) != 0 ? slab_aabb_max[slab].x : slab_aabb_min[slab].x, (i & 2) != 0 ? slab_aabb_max[slab].y : slab_aabb_min[slab].y, (i & 4) != 0 ? slab_aabb_max[slab].z : slab_aabb_min[slab].z);
		any_front = any_front || dot(light.direction, c - light.position) > 0.0;
	}
	if (!any_front) {
		return 0.0;
	}
	vec3 closest = clamp(light.position, slab_aabb_min[slab], slab_aabb_max[slab]);
	float half_diagonal = 0.5 * max(length(light.area_width + light.area_height), length(light.area_width - light.area_height)); // center to farthest corner
	float d = max(length(light.position - closest) - half_diagonal, 0.0);
	if (d * light.inv_radius >= 1.0) {
		return 0.0;
	}
	float luminance = abs(dot(light.color, vec3(0.2126, 0.7152, 0.0722)));
	float dc = max(d, 0.0001);
	return luminance * falloff(dc, light.inv_radius, light.attenuation) * min(dc * dc, A * (1.0 / 3.14159265359));
}

void main() {
	const ivec2 tile = ivec2(gl_WorkGroupID.xy);
	const uint local = gl_LocalInvocationIndex;
	const uint tile_index = uint(tile.y * params.tile_count.x + tile.x);

	if (local == 0) {
		tile_depth_min = floatBitsToUint(1.0);
		tile_depth_max = 0u;
	}
	if (local < SLABS) {
		slab_depth_min[local] = floatBitsToUint(1.0);
		slab_depth_max[local] = 0u;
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
	const vec2 tile_center_uv = (vec2(tile_origin) + 0.5 * vec2(TILE_SIZE)) / vec2(params.screen_size);

	if (local == 0) {
		float split = 0.0;
		if (!empty_tile) {
			float zn = max(view_distance(tile_center_uv, uintBitsToFloat(tile_depth_max)), 0.0001);
			float zf = max(view_distance(tile_center_uv, uintBitsToFloat(tile_depth_min)), zn);
			split = sqrt(zn * zf);
		}
		tile_split = split;
		candidates.data[tile_index * TILE_STRIDE] = uvec2(floatBitsToUint(split), 0u);
	}
	barrier();

	// 1b. Per-slab depth range: the same 8x8 blocks, each pixel binned by its view distance with the
	// same rule the shading pixels use (slab 1 when farther than the split).
	if (!empty_tile) {
		uint smin[SLABS] = uint[](floatBitsToUint(1.0), floatBitsToUint(1.0));
		uint smax[SLABS] = uint[](0u, 0u);
		for (int y = 0; y < 8; y++) {
			for (int x = 0; x < 8; x++) {
				ivec2 p = block_origin + ivec2(x, y);
				if (any(greaterThanEqual(p, params.screen_size))) {
					continue;
				}
				float d = texelFetch(depth_buffer, p, 0).r;
				if (d <= 0.0) {
					continue;
				}
				vec2 uv = (vec2(p) + 0.5) / vec2(params.screen_size);
				uint slab = view_distance(uv, d) > tile_split ? 1u : 0u;
				uint bits = floatBitsToUint(d);
				smin[slab] = min(smin[slab], bits);
				smax[slab] = max(smax[slab], bits);
			}
		}
		for (uint k = 0u; k < SLABS; k++) {
			if (smax[k] != 0u) {
				atomicMin(slab_depth_min[k], smin[k]);
				atomicMax(slab_depth_max[k], smax[k]);
			}
		}
	}
	barrier();

	// A slab with no pixels here still gets candidates, over the WHOLE tile's range: a shading pixel
	// reconstructs its distance differently (interpolated vertex vs depth buffer), so on a wall facing
	// the camera (near == far == split) it can land in the slab this pass found empty. Writing EMPTY
	// there blacked out whole tile rows (START, measured 12-05).
	if (local < SLABS && !empty_tile) {
		const bool slab_empty = slab_depth_max[local] == 0u;
		vec2 uv0 = vec2(tile_origin) / vec2(params.screen_size);
		vec2 uv1 = vec2(min(tile_origin + TILE_SIZE, params.screen_size)) / vec2(params.screen_size);
		float dn = uintBitsToFloat(slab_empty ? tile_depth_max : slab_depth_max[local]); // nearest
		float df = uintBitsToFloat(slab_empty ? tile_depth_min : slab_depth_min[local]); // farthest
		vec3 lo = vec3(1e30);
		vec3 hi = vec3(-1e30);
		for (int i = 0; i < 8; i++) {
			vec2 uv = vec2((i & 1) != 0 ? uv1.x : uv0.x, (i & 2) != 0 ? uv1.y : uv0.y);
			vec3 v = view_position(uv, (i & 4) != 0 ? df : dn);
			lo = min(lo, v);
			hi = max(hi, v);
		}
		slab_aabb_min[local] = lo;
		slab_aabb_max[local] = hi;
	}
	barrier();

	if (empty_tile) {
		for (uint e = local; e < SLABS * STRATA * SETS; e += 256u) {
			candidates.data[tile_index * TILE_STRIDE + 1u + e] = uvec2(EMPTY_SLOT, 0u);
		}
		return;
	}

	// 2. One weighted pick per stratum over omni then spot lights (global index space). With
	// SETS = 16 there are more entries (512) than threads (256): each thread fills every 256th.
	const uint lamps = params.omni_count + params.spot_count;
	const uint total = lamps + params.area_count;
	// Area lights get their own AREA_STRATA strata (when there are any): mixed in with the lamps, the
	// big sky panels reach every tile, won most strata and left the lamps few picks, each with a huge
	// 1/p (START with the 19 sky panels: v1 0.77 of classic, 1 % of pixels clipped, 12-06).
	const uint area_strata = params.area_count > 0u ? AREA_STRATA : 0u;
	const uint lamp_strata = STRATA - area_strata;
	for (uint e = local; e < SLABS * STRATA * SETS; e += 256u) {
		const uint stratum = e % STRATA;
		const uint slab = e / (STRATA * SETS);
		const uint out_index = tile_index * TILE_STRIDE + 1u + e;
		uint rng = hash(tile_index * 0x9E3779B9u ^ hash(params.frame * SLABS * STRATA * SETS + e));
		float weight_sum = 0.0;
		float picked_weight = 0.0;
		uint picked = EMPTY_SLOT;
		const bool area_stratum = stratum >= lamp_strata;
		const uint first = area_stratum ? lamps + (stratum - lamp_strata) : stratum;
		const uint end = area_stratum ? total : lamps;
		const uint step = area_stratum ? area_strata : lamp_strata;
		for (uint i = first; i < end; i += step) {
			float w;
			uint encoded;
			if (i < params.omni_count) {
				w = light_weight(omni_lights.data[i], slab);
				encoded = i;
			} else if (i < lamps) {
				uint s = i - params.omni_count;
				w = light_weight(spot_lights.data[s], slab);
				encoded = s | SPOT_BIT;
			} else {
				uint a = i - lamps;
				w = area_light_weight(area_lights.data[a], slab);
				encoded = a | AREA_BIT;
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
}
