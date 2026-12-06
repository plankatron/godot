#[compute]

#version 460

#VERSION_DEFINES

// hyper-games #261 M2 (MegaLights shape): stochastic omni + spot lighting at HALF resolution,
// demodulated so the opaque pass can rebuild it exactly with its own material.
//
// One thread per half-res pixel. It reads the depth + normal/roughness pre-pass at one full-res
// pixel of its 2x2 block (which one rotates per frame), takes the same big-tile candidates as M1
// (many_lights_candidates.glsl), resamples SAMPLES of them by an unshadowed estimate and shades those
// with a hard shadow-map test. Output, per half-res pixel:
//   diffuse  = sum w * color * attenuation * shadow * lambert_NL          (rgb), view-space z (a)
//   spec_f0  = sum w * color * att * shadow * spec_amount * NL*D*G * (1 - Fc)
//   spec_f90 = sum w * color * att * shadow * spec_amount * NL*D*G * Fc
// with Fc = (1 - L.H)^5, so the material's specular is f0 * spec_f0 + f90 * spec_f90 (times its
// energy compensation): light_compute()'s F = f0 + (f90 - f0) * Fc, split exactly.
// Not covered (yet): light projectors, transmittance, rim, clearcoat, anisotropy, soft/penumbra
// shadows (one hardware-PCF tap instead), per-instance light masks and lightmapped static lights.
//
// USE_RAY_QUERY_SHADOWS (user 2026-12-04, MegaLights' default): each picked light gets one shadow ray
// through the scene TLAS (the path tracer's, built for the raster view by RenderForwardClusteredPT)
// instead of the atlas tap: full detail up close, and every shadow-casting light is shadowed, not
// only the ones that won an atlas slot. Same TLAS reader as the RT fog shadows
// (volumetric_fog_ray_query_inc.glsl): alpha-scissor and transparent casters included.

#define TILE_SIZE 128u
#define STRATA 16u
#define SETS 4u
#define SLABS 2u // per-tile depth slabs, see many_lights_candidates.glsl
#define TILE_STRIDE (1u + SLABS * SETS * STRATA)
#define EMPTY_SLOT 0xFFFFFFFFu
#define SPOT_BIT 0x80000000u
#define M_PI 3.14159265359

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#include "../light_data_inc.glsl"

layout(set = 0, binding = 0) uniform sampler2D depth_buffer;
layout(set = 0, binding = 1) uniform sampler2D normal_roughness_buffer;

layout(set = 0, binding = 2, std430) restrict readonly buffer OmniLights {
	LightData data[];
}
omni_lights;

layout(set = 0, binding = 3, std430) restrict readonly buffer SpotLights {
	LightData data[];
}
spot_lights;

layout(set = 0, binding = 4, std430) restrict readonly buffer Candidates {
	uvec2 data[];
}
candidates;

layout(set = 0, binding = 5) uniform sampler2DShadow shadow_atlas;

layout(rgba16f, set = 0, binding = 6) uniform restrict writeonly image2D out_diffuse;
layout(rgba16f, set = 0, binding = 7) uniform restrict writeonly image2D out_spec_f0;
layout(rgba16f, set = 0, binding = 8) uniform restrict writeonly image2D out_spec_f90;
// Normal-map detail: xyz = luminance-weighted mean light direction (view space; its length is
// the coherence k, 1 = one direction), w = dot(N, normalize(xyz)) with the normal shaded here.
// The opaque pass rescales the diffuse by its own full-res N . L over this w.
layout(rgba16f, set = 0, binding = 9) uniform restrict writeonly image2D out_direction;

#ifdef USE_RAY_QUERY_SHADOWS
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_EXT_nonuniform_qualifier : require

#include "../raytracing/raytracing_inc.glsl"

#include "../raytracing/raytracing_hit_inc.glsl"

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

// BindlessBlock::TEXTURE_KIND_2D; the typed tables at bindings 0-3 are not used here.
layout(set = 2, binding = 4) uniform texture2D bindless_textures[];

#include "../raytracing/raytracing_shadow_query_inc.glsl"

#define RQ_ALPHA_LOD 2.0

// Visibility of the light at view-space to_light (length light_length) from vertex: one ray,
// from just off the surface (normal offset grows with distance, like a depth bias) to just short
// of the light.
float ray_shadow(LightData l, vec3 vertex, vec3 normal, vec3 L, float light_length, inout uint rng) {
	if (l.rt_shadow_opacity <= 0.001) {
		return 1.0;
	}
	float offset = max(0.01, 0.002 * length(vertex));
	vec3 o = vertex + normal * offset;
	vec3 origin = (rq_params.view_to_world * vec4(o, 1.0)).xyz;
	vec3 direction = normalize(mat3(rq_params.view_to_world) * L);
	float t_max = max(light_length - offset - 0.02, 0.0);
	if (t_max <= 0.001) {
		return 1.0;
	}
	// Front faces culled: only surfaces facing the light block it, as in the shadow atlas (rendered from the
	// light with back faces culled). Quake rtlights sit inside or against their fixture brushes; without
	// this the fixture shadows the lamp's own ceiling (START v1 ceiling 0.57 of the atlas, #261).
	vec3 t = ray_query_shadow_transmittance_ex(origin, direction, 0.001, t_max, rq_params.shadow_mask, RQ_ALPHA_LOD, gl_RayFlagsCullFrontFacingTrianglesEXT, rng);
	return mix(1.0, dot(t, vec3(0.2126, 0.7152, 0.0722)), l.rt_shadow_opacity);
}
#endif

layout(push_constant, std430) uniform Params {
	mat4 inv_projection;
	ivec2 screen_size;
	ivec2 half_size;
	uint tiles_x;
	uint frame;
	uint samples;
	uint pad;
	vec2 shadow_atlas_pixel_size;
	vec2 pad2;
}
params;

uint pcg(uint v) {
	v = v * 747796405u + 2891336453u;
	v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
	return (v >> 22u) ^ v;
}

float falloff(float distance, float inv_radius, float decay) {
	// get_omni_attenuation() in float (the half version overflows near the light).
	float nd = distance * inv_radius;
	nd *= nd;
	nd *= nd;
	nd = max(1.0 - nd, 0.0);
	nd *= nd;
	return nd * pow(max(distance, 0.0001), -decay);
}

float schlick(float u) {
	float m = 1.0 - u;
	float m2 = m * m;
	return m2 * m2 * m;
}

// Hard shadow, one hardware-PCF tap (the forward path's sc_soft_shadow_samples() == 0 branch).
float omni_shadow(LightData l, vec3 vertex, vec3 normal) {
	if (l.shadow_opacity <= 0.001) {
		return 1.0;
	}
	vec4 base_uv_rect = l.atlas_rect;
	base_uv_rect.xy += params.shadow_atlas_pixel_size;
	base_uv_rect.zw -= params.shadow_atlas_pixel_size * 2.0;
	vec2 flip_offset = l.direction.xy;
	vec3 local_vert = (l.shadow_matrix * vec4(vertex, 1.0)).xyz;
	float shadow_len = length(local_vert);
	vec3 shadow_dir = normalize(local_vert);
	vec3 local_normal = normalize(mat3(l.shadow_matrix) * normal);
	vec3 normal_bias = local_normal * l.shadow_normal_bias * (1.0 - abs(dot(local_normal, shadow_dir)));

	vec4 uv_rect = base_uv_rect;
	vec3 s = normalize(shadow_dir + normal_bias);
	if (s.z >= 0.0) {
		uv_rect.xy += flip_offset;
	}
	s.z = 1.0 + abs(s.z);
	vec2 pos = s.xy / s.z;
	float depth = 1.0 - (shadow_len - l.shadow_bias) * l.inv_radius;
	pos = pos * 0.5 + 0.5;
	pos = uv_rect.xy + pos * uv_rect.zw;
	float sh = texture(shadow_atlas, vec3(pos, depth));
	return mix(1.0, sh, l.shadow_opacity);
}

float spot_shadow(LightData l, vec3 vertex, vec3 normal, vec3 L, float light_length) {
	if (l.shadow_opacity <= 0.001) {
		return 1.0;
	}
	vec3 normal_bias = normal * light_length * l.shadow_normal_bias * (1.0 - abs(dot(normal, L)));
	vec4 splane = l.shadow_matrix * vec4(vertex + normal_bias, 1.0);
	splane.z += l.shadow_bias;
	splane /= splane.w;
	vec3 uv = vec3(splane.xy * l.atlas_rect.zw + l.atlas_rect.xy, splane.z);
	float sh = texture(shadow_atlas, uv);
	return mix(1.0, sh, l.shadow_opacity);
}

void main() {
	const ivec2 hp = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(hp, params.half_size))) {
		return;
	}

	// Which full-res pixel of the 2x2 block this frame (rotates over 4 frames).
	const uint f4 = params.frame & 3u;
	const ivec2 jitter = ivec2(f4 & 1u, f4 >> 1u);
	const ivec2 fp = min(hp * 2 + jitter, params.screen_size - 1);

	float depth = texelFetch(depth_buffer, fp, 0).r;
	if (depth <= 0.0) {
		// Sky: nothing to light. z = 0 marks it for the upsample.
		imageStore(out_diffuse, hp, vec4(0.0));
		imageStore(out_spec_f0, hp, vec4(0.0));
		imageStore(out_spec_f90, hp, vec4(0.0));
		imageStore(out_direction, hp, vec4(0.0));
		return;
	}

	vec2 uv = (vec2(fp) + 0.5) / vec2(params.screen_size);
	vec4 pv = params.inv_projection * vec4(uv * 2.0 - 1.0, depth, 1.0);
	vec3 vertex = pv.xyz / pv.w;
	vec3 V = normalize(-vertex);

	vec4 nr = texelFetch(normal_roughness_buffer, fp, 0);
	float roughness = nr.w;
	if (roughness > 0.5) {
		roughness = 1.0 - roughness;
	}
	roughness /= (127.0 / 255.0);
	vec3 N = normalize(nr.xyz * 2.0 - 1.0);

	uint rng = pcg(uint(fp.x) + uint(fp.y) * 65536u + params.frame * 0x9E3779B9u);
	// Stochastic tile lookup: shift by up to TILE_SIZE / 2 each way (see many_lights_candidates.glsl).
	uint jr = pcg(rng);
	ivec2 tile_jitter = ivec2(int(jr & 127u), int((jr >> 7u) & 127u)) - int(TILE_SIZE / 2u);
	ivec2 tile_count = (params.screen_size + int(TILE_SIZE) - 1) / int(TILE_SIZE);
	uvec2 tile = uvec2(clamp((fp + tile_jitter) / int(TILE_SIZE), ivec2(0), tile_count - 1));
	uint set = rng & (SETS - 1u);
	uint tile_base = (tile.y * params.tiles_x + tile.x) * TILE_STRIDE;
	uint slab = -vertex.z > uintBitsToFloat(candidates.data[tile_base].x) ? 1u : 0u;
	uint base = tile_base + 1u + (slab * SETS + set) * STRATA;
	rng |= 1u;

	float p_hat[STRATA];
	float total = 0.0;
	for (uint s = 0u; s < STRATA; s++) {
		uvec2 c = candidates.data[base + s];
		float ph = 0.0;
		if (c.x != EMPTY_SLOT) {
			uint li = c.x & ~SPOT_BIT;
			bool is_spot = (c.x & SPOT_BIT) != 0u;
			vec3 lpos = is_spot ? spot_lights.data[li].position : omni_lights.data[li].position;
			float inv_radius = is_spot ? spot_lights.data[li].inv_radius : omni_lights.data[li].inv_radius;
			float decay = is_spot ? spot_lights.data[li].attenuation : omni_lights.data[li].attenuation;
			vec3 lcol = is_spot ? spot_lights.data[li].color : omni_lights.data[li].color;
			vec3 to_light = lpos - vertex;
			float dist = length(to_light);
			if (dist * inv_radius < 1.0) {
				float ndl = max(dot(N, to_light / max(dist, 0.0001)), 0.05);
				ph = abs(dot(lcol, vec3(0.2126, 0.7152, 0.0722))) * falloff(dist, inv_radius, decay) * ndl * uintBitsToFloat(c.y);
			}
		}
		p_hat[s] = ph;
		total += ph;
	}

	vec3 diffuse = vec3(0.0);
	vec3 spec_f0 = vec3(0.0);
	vec3 spec_f90 = vec3(0.0);
	vec3 dir_sum = vec3(0.0);
	float dir_weight = 0.0;

	if (total > 0.0) {
		float alpha_ggx = roughness * roughness;
		float cNdotV = max(dot(N, V), 1e-4);
		for (uint k = 0u; k < params.samples; k++) {
			rng ^= rng << 13u;
			rng ^= rng >> 17u;
			rng ^= rng << 5u;
			float u = float(rng >> 8u) * (1.0 / 16777216.0) * total;
			uint pick = 0u;
			float acc = p_hat[0];
			while (pick + 1u < STRATA && acc <= u) {
				pick++;
				acc += p_hat[pick];
			}
			if (p_hat[pick] <= 0.0) {
				continue;
			}
			uvec2 c = candidates.data[base + pick];
			uint li = c.x & ~SPOT_BIT;
			bool is_spot = (c.x & SPOT_BIT) != 0u;
			LightData l = is_spot ? spot_lights.data[li] : omni_lights.data[li];
			float weight = uintBitsToFloat(c.y) * total / (p_hat[pick] * float(params.samples));

			vec3 to_light = l.position - vertex;
			float light_length = length(to_light);
			vec3 L = to_light / max(light_length, 0.0001);
			float att = falloff(light_length, l.inv_radius, l.attenuation);
			if (is_spot) {
				float scos = max(dot(-L, l.direction), l.cone_angle);
				float spot_rim = max(1e-4, (1.0 - scos) / (1.0 - l.cone_angle));
				att *= 1.0 - pow(spot_rim, l.cone_attenuation);
			}
			float NdotL = min(dot(N, L), 1.0);
			if (att <= 0.0 || NdotL <= 0.0) {
				continue;
			}
#ifdef USE_RAY_QUERY_SHADOWS
			// Own RNG stream: rand() is a pcg hash, the picks above use xorshift on rng.
			uint srng = rng ^ 0x68E31DA4u;
			att *= ray_shadow(l, vertex, N, L, light_length, srng);
#else
			att *= is_spot ? spot_shadow(l, vertex, N, L, light_length) : omni_shadow(l, vertex, N);
#endif
			if (att <= 0.0) {
				continue;
			}

			vec3 radiance = l.color * att * weight;
			float cNdotL = NdotL;
			vec3 H = normalize(V + L);
			float cLdotH = clamp(dot(L, H), 0.0, 1.0);
			float cNdotH = clamp(dot(N, H), 0.0, 1.0);

			// Lambert: the scene shaders' default diffuse mode (scene_shader_forward_clustered.cpp,
			// diffuse_modei = DIFFUSE_LAMBERT). Materials with diffuse_burley / _lambert_wrap / _toon
			// get Lambert here (not in the pre-pass, so not knowable per pixel).
			vec3 d = radiance * ((1.0 / M_PI) * cNdotL);
			diffuse += d;
			float dl = dot(d, vec3(0.2126, 0.7152, 0.0722));
			dir_sum += L * dl;
			dir_weight += dl;

			if (roughness > 0.0) {
				// D_GGX + V_GGX as in light_compute() (float path).
				float a = cNdotH * alpha_ggx;
				float kd = alpha_ggx / (1.0 - cNdotH * cNdotH + a * a);
				float D = min(kd * kd * (1.0 / M_PI), 65504.0);
				float G = min(0.5 / mix(2.0 * cNdotL * cNdotV, cNdotL + cNdotV, alpha_ggx), 65504.0);
				float fc = schlick(cLdotH);
				vec3 s = radiance * (cNdotL * D * G * l.specular_amount);
				spec_f0 += s * (1.0 - fc);
				spec_f90 += s * fc;
			}
		}
	}

	imageStore(out_diffuse, hp, vec4(diffuse, vertex.z));
	imageStore(out_spec_f0, hp, vec4(spec_f0, 0.0));
	imageStore(out_spec_f90, hp, vec4(spec_f90, 0.0));
	vec3 dir_mean = dir_weight > 0.0 ? dir_sum / dir_weight : vec3(0.0);
	float dir_len = length(dir_mean);
	float shaded_ndl = dir_len > 1e-4 ? max(dot(N, dir_mean / dir_len), 0.0) : 0.0;
	imageStore(out_direction, hp, vec4(dir_mean, shaded_ndl));
}
