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
	uint fixed_lamps; // 0..FIXED: how many of the FIXED best are used
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

shared uint tile_depth_min; // reverse-Z: largest value = nearest
shared uint tile_depth_max;
shared float tile_split;
shared uint slab_depth_min[SLABS];
shared uint slab_depth_max[SLABS];
shared vec3 slab_aabb_min[SLABS];
shared vec3 slab_aabb_max[SLABS];

// FIXED LAMPS (hyper-games #261, 12-06, the "tile popping"): the lamp that dominates a nearby wall
// (a torch on a pillar) was just one entry in a weighted stratum, so it was IN a set only some
// frames and then counted with a large 1 / p: the whole tile (all pixels using that set) flashed
// together, even with a still camera. The fix HypeHype and RTXDI point to: the strongest lamps
// are not sampled at all. Each slab scores every lamp at 256 real surface points (one per 8x8
// block: luminance x falloff, summed), and its FIXED best become the first entries of EVERY set
// with 1 / p = 1. The other strata sample the remaining lamps as before (weights at the AABB,
// unchanged). Deterministic in a still frame, and still unbiased: each lamp is either always a
// candidate (p = 1) or sampled with its own 1 / p, never both.
#define FIXED 15u // at most STRATA - 1: one stratum always samples the rest
#define MAX_SCORED 512u // lamps beyond this are only ever sampled
shared vec4 score_point[256]; // view position, w = slab (or -1: no surface)
shared float lamp_score[SLABS * MAX_SCORED];
shared uint fixed_lamp[SLABS * FIXED];
shared uint fixed_count[SLABS];

// PER-SLAB LAMP LIST (#261 step 2, scaling past MAX_SCORED lamps): scoring and sampling walked
// EVERY lamp of the scene for every tile (scoring = lamps x 256 points), and only the first
// MAX_SCORED global indices could ever be fixed. Now each slab first lists the lamps with
// light_weight > 0 (their range reaches the slab AABB); every later step walks that list, so
// the cost follows the lamps that reach the tile, not the scene, and the MAX_SCORED cap is per
// slab. Exact: a lamp left out has weight 0 in the sampler and 0 score at every point (the
// points lie inside the AABB). A slab whose list overflows falls back to the global walk.
shared uint slab_list[SLABS * MAX_SCORED];
shared uint slab_count[SLABS];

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

// The slab's lamps: its list, or (list overflowed) every lamp by global index.
uint slab_lamp_count(uint slab, uint lamps) {
	return slab_count[slab] <= MAX_SCORED ? slab_count[slab] : lamps;
}

uint slab_lamp(uint slab, uint j) {
	return slab_count[slab] <= MAX_SCORED ? slab_list[slab * MAX_SCORED + j] : j;
}

LightData lamp_data(uint i) {
	return i < params.omni_count ? omni_lights.data[i] : spot_lights.data[i - params.omni_count];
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
		slab_count[local] = 0u;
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

	const uint lamps = params.omni_count + params.spot_count;

	// 1c. Score points: the centre pixel of this thread's 8x8 block.
	{
		ivec2 p = block_origin + ivec2(4);
		vec4 sp = vec4(0.0, 0.0, 0.0, -1.0);
		if (all(lessThan(p, params.screen_size))) {
			float d = texelFetch(depth_buffer, p, 0).r;
			if (d > 0.0) {
				vec2 uv = (vec2(p) + 0.5) / vec2(params.screen_size);
				vec3 v = view_position(uv, d);
				sp = vec4(v, -v.z > tile_split ? 1.0 : 0.0);
			}
		}
		score_point[local] = sp;
	}
	barrier();

	// 1c'. The per-slab lamp lists (order is arbitrary: strata are random draws anyway).
	for (uint i = local; i < lamps; i += 256u) {
		LightData light = lamp_data(i);
		for (uint slab = 0u; slab < SLABS; slab++) {
			if (light_weight(light, slab) > 0.0) {
				uint at = atomicAdd(slab_count[slab], 1u);
				if (at < MAX_SCORED) {
					slab_list[slab * MAX_SCORED + at] = i;
				}
			}
		}
	}
	barrier();

	// 1d. Score the first MAX_SCORED lamps of each slab at that slab's points.
	for (uint e = local; e < SLABS * MAX_SCORED; e += 256u) {
		const uint slab = e / MAX_SCORED;
		const uint j = e % MAX_SCORED;
		if (j >= slab_lamp_count(slab, lamps)) {
			continue;
		}
		LightData light = lamp_data(slab_lamp(slab, j));
		float luminance = abs(dot(light.color, vec3(0.2126, 0.7152, 0.0722)));
		float sc = 0.0;
		for (uint k = 0u; k < 256u; k++) {
			vec4 sp = score_point[k];
			if (sp.w < 0.0 || uint(sp.w) != slab) {
				continue;
			}
			float d = length(light.position - sp.xyz);
			if (d * light.inv_radius >= 1.0) {
				continue;
			}
			sc += falloff(d, light.inv_radius, light.attenuation);
		}
		lamp_score[e] = luminance * sc;
	}
	barrier();

	// 1e. The FIXED best per slab (one thread per slab; insertion into a list of FIXED).
	if (local < SLABS) {
		float best_score[FIXED];
		uint best[FIXED];
		for (uint f = 0u; f < FIXED; f++) {
			best_score[f] = 0.0;
			best[f] = EMPTY_SLOT;
		}
		for (uint j = 0u; j < min(slab_lamp_count(local, lamps), MAX_SCORED); j++) {
			float s = lamp_score[local * MAX_SCORED + j];
			if (s <= best_score[FIXED - 1u]) {
				continue;
			}
			uint f = FIXED - 1u;
			while (f > 0u && s > best_score[f - 1u]) {
				best_score[f] = best_score[f - 1u];
				best[f] = best[f - 1u];
				f--;
			}
			best_score[f] = s;
			best[f] = slab_lamp(local, j);
		}
		uint n = 0u;
		for (uint f = 0u; f < FIXED; f++) {
			fixed_lamp[local * FIXED + f] = best[f];
			n += best[f] != EMPTY_SLOT ? 1u : 0u;
		}
		// Keep at least one sampled lamp stratum for the lamps not fixed (unbiased).
		const uint lamp_strata_here = STRATA - (params.area_count > 0u ? AREA_STRATA : 0u);
		fixed_count[local] = min(min(n, params.fixed_lamps), lamp_strata_here - 1u);
	}
	barrier();

	// 2. One weighted pick per stratum over omni then spot lights (global index space). With
	// SETS = 16 there are more entries (512) than threads (256): each thread fills every 256th.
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
		const uint nfixed = fixed_count[slab];
		if (stratum < nfixed) {
			// A fixed lamp: in every set, always, 1 / p = 1.
			uint i = fixed_lamp[slab * FIXED + stratum];
			uint encoded = i < params.omni_count ? i : ((i - params.omni_count) | SPOT_BIT);
			candidates.data[out_index] = uvec2(encoded, floatBitsToUint(1.0));
			continue;
		}
		uint rng = hash(tile_index * 0x9E3779B9u ^ hash(params.frame * SLABS * STRATA * SETS + e));
		float weight_sum = 0.0;
		float picked_weight = 0.0;
		uint picked = EMPTY_SLOT;
		const bool area_stratum = stratum >= lamp_strata;
		// The sampled lamp strata are the ones after the fixed entries.
		// Lamp strata walk the slab's list (j); area strata walk the area lights (global).
		const uint first = area_stratum ? lamps + (stratum - lamp_strata) : stratum - nfixed;
		const uint end = area_stratum ? total : slab_lamp_count(slab, lamps);
		const uint step = area_stratum ? area_strata : lamp_strata - nfixed;
		for (uint j = first; j < end; j += step) {
			const uint i = area_stratum ? j : slab_lamp(slab, j);
			if (!area_stratum && j < MAX_SCORED) {
				bool is_fixed = false;
				for (uint f = 0u; f < nfixed; f++) {
					is_fixed = is_fixed || fixed_lamp[slab * FIXED + f] == i;
				}
				if (is_fixed) {
					continue;
				}
			}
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
