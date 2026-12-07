/**************************************************************************/
/*  many_lights.h                                                         */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#pragma once

#include "core/math/projection.h"
#include "servers/rendering/renderer_rd/shaders/effects/many_lights_candidates.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/many_lights_shade.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/many_lights_spatial.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/many_lights_temporal.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/rt_sun_shadow.glsl.gen.h"

namespace RendererRD {

// hyper-games #261 M1: per 128 px tile, 16 light candidates (one per stratum of the
// omni + spot light list) with their inverse pick probabilities. The opaque pass
// resamples 1..4 of them per pixel instead of looping every light in the cluster.
class ManyLights {
public:
	static constexpr uint32_t TILE_SIZE = 128;
	static constexpr uint32_t STRATA = 16;
	static constexpr uint32_t SETS = 4; // independent candidate sets per tile
	static constexpr uint32_t SLABS = 2; // per-tile depth slabs (+1 header entry per tile)
	static constexpr uint32_t ENTRY_SIZE = 8; // uvec2

	static Size2i tile_count(const Size2i &p_screen_size);
	static uint32_t buffer_size(const Size2i &p_screen_size);

private:
	struct PushConstant {
		float inv_projection[16];
		int32_t screen_size[2];
		int32_t tile_count[2];
		uint32_t omni_count;
		uint32_t spot_count;
		uint32_t frame;
		uint32_t area_count;
		uint32_t fixed_lamps; // strongest lamps per slab that are never sampled (0 = off, max 15)
		uint32_t pad[3];
	};
	static_assert(sizeof(PushConstant) == 112);

	ManyLightsCandidatesShaderRD shader;
	RID shader_version;
	RID pipeline;

	// hyper-games #261 M2: half-res demodulated shading (many_lights_shade.glsl).
	struct ShadePushConstant {
		float inv_projection[16];
		int32_t screen_size[2];
		int32_t half_size[2];
		uint32_t tiles_x;
		uint32_t frame;
		uint32_t samples;
		uint32_t pad;
		float shadow_atlas_pixel_size[2];
		float pad2[2];
	};
	static_assert(sizeof(ShadePushConstant) == 112);

	ManyLightsShadeShaderRD shade_shader;
	RID shade_shader_version;
	RID shade_pipeline;

	// The USE_RAY_QUERY_SHADOWS build of the shade shader, in its own ShaderRD (like RTFogShadows) so a
	// device or driver that fails it cannot take the atlas build down. Only on SUPPORTS_RAY_QUERY.
	ManyLightsShadeShaderRD shade_rq_shader;
	RID shade_rq_shader_version;
	RID shade_rq_pipeline;

	struct TemporalPushConstant {
		float reproject[16];
		float inv_projection_w[4];
		int32_t screen_size[2];
		int32_t half_size[2];
		uint32_t frame;
		uint32_t reset;
		float max_frames;
		float depth_tolerance;
		uint32_t debug;
		float clamp_gamma;
		float dynamic_max_frames;
		float spatial_frames;
	};
	static_assert(sizeof(TemporalPushConstant) == 128);

	ManyLightsTemporalShaderRD temporal_shader;
	RID temporal_shader_version;
	RID temporal_pipeline;

	// #261 step 2c: 5x5 cross-bilateral filter of the accumulated history on low-history texels.
	struct SpatialPushConstant {
		int32_t screen_size[2];
		int32_t half_size[2];
		uint32_t frame;
		float spatial_frames;
		float depth_tolerance;
		float normal_power;
	};
	static_assert(sizeof(SpatialPushConstant) == 32);

	ManyLightsSpatialShaderRD spatial_shader;
	RID spatial_shader_version;
	RID spatial_pipeline;

	// hyper-games #261 (user 2026-12-05): the ray-traced sun shadow mask (rt_sun_shadow.glsl). Only on
	// SUPPORTS_RAY_QUERY; its sets 1 and 2 have the layout of the ray-query shade shader's.
	struct SunPushConstant {
		float inv_projection[16];
		float to_sun[4];
		int32_t screen_size[2];
		uint32_t frame;
		float t_max;
		int32_t lowres_size[2];
		uint32_t scale;
		uint32_t pad;
	};
	static_assert(sizeof(SunPushConstant) == 112);

	// Mode 0: trace; mode 1 (MODE_UPSAMPLE): low-res mask -> full res.
	RtSunShadowShaderRD sun_shader;
	RID sun_shader_version;
	RID sun_pipeline;
	RID sun_upsample_pipeline;

public:
	// p_depth: single-sample depth (reverse-Z) of the finished pre-pass.
	// p_projection: the camera projection WITHOUT depth correction (it is applied here).
	// p_area_lights / p_area_count: area lights join the pool (encoded with AREA_BIT); pass 0 when the
	// half-res shade pass reads the candidates (it has no area-light shading).
	void build_candidates(RID p_depth, Size2i p_screen_size, RID p_omni_lights, uint32_t p_omni_count, RID p_spot_lights, uint32_t p_spot_count, RID p_area_lights, uint32_t p_area_count, const Projection &p_projection, uint32_t p_frame, RID p_candidates, uint32_t p_fixed_lamps = 4);

	static Size2i half_size(const Size2i &p_screen_size) { return Size2i((p_screen_size.width + 1) / 2, (p_screen_size.height + 1) / 2); }

	// M2: shade the candidates at half resolution into three RGBA16F storage images of half_size():
	// diffuse (rgb, view z in a), specular f0 part, specular f90 part. p_shadow_atlas is the depth
	// texture of the positional shadow atlas (or a default depth texture), p_shadow_sampler the
	// scene shader's comparison sampler.
	// p_rq_set / p_rq_bindless_set: sets 1 and 2 of get_ray_query_shade_shader() (TLAS, geometry and
	// material tables, params; bindless textures). Both valid = ray-traced shadows, else the atlas tap.
	void shade(RID p_depth, RID p_normal_roughness, Size2i p_screen_size, RID p_omni_lights, RID p_spot_lights, RID p_candidates, RID p_shadow_atlas, RID p_shadow_sampler, const Vector2 &p_shadow_atlas_pixel_size, const Projection &p_projection, uint32_t p_frame, uint32_t p_samples, RID p_diffuse, RID p_spec_f0, RID p_spec_f90, RID p_direction, RID p_rq_set = RID(), RID p_rq_bindless_set = RID());

	// The ray-query build of the shade shader, or a null RID when the device has no ray queries or it
	// failed to compile.
	RID get_ray_query_shade_shader() { return shade_rq_pipeline.is_valid() ? shade_rq_shader.version_get_shader(shade_rq_shader_version, 0) : RID(); }

	// M2: accumulate this frame's shade() output (p_current[4]: diffuse, spec f0, spec f90,
	// direction) with last frame's accumulation (p_history[4], ignored when p_reset) into p_out[4]. Projections WITHOUT depth correction.
	// p_normal_roughness: the pre-pass's (full res; a > 0.5 = moving object). p_clamp_gamma: history clamp
	// width in neighbourhood sigmas (0 = off); p_dynamic_max_frames: history cap on moving objects;
	// p_spatial_frames: texels with fewer frames than this mix in an edge-aware 3x3 mean (0 = off).
	// #261 step 2c: filter the accumulated history p_in (temporal()'s output) into p_out (the
	// other history buffer, which then becomes this frame's): 5x5 cross-bilateral on texels with
	// fewer than p_spatial_frames frames, a copy elsewhere.
	void spatial(RID p_normal_roughness, float p_spatial_frames, Size2i p_screen_size, const RID *p_in, const RID *p_out, uint32_t p_frame);
	void temporal(RID p_depth, RID p_normal_roughness, float p_clamp_gamma, float p_dynamic_max_frames, float p_spatial_frames, Size2i p_screen_size, const RID *p_current, const RID *p_history, const RID *p_out, const Projection &p_projection, const Transform3D &p_cam_transform, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform, uint32_t p_frame, bool p_reset, float p_max_frames);

	// Ray-traced sun shadow: p_visibility (RG16F, p_screen_size; r = visibility) = the sun's visibility per pixel of
	// the depth pre-pass (its normal is rebuilt from depth). p_to_sun: view-space unit direction toward the sun;
	// p_tan_half_angle: the sun disc's half angle (0 = hard). p_rq_set / p_rq_bindless_set as for
	// shade(). False when the device has no ray queries or the shader failed to compile.
	// p_scale 2 / 4 (directional_shadow/ray_traced_resolution): one ray per 2x2 / 4x4 block into
	// p_lowres (RG16F, sun_lowres_size()), then a depth-aware upsample into p_visibility.
	bool has_ray_traced_sun() const { return sun_pipeline.is_valid() && sun_upsample_pipeline.is_valid(); }
	static Size2i sun_lowres_size(const Size2i &p_screen_size, uint32_t p_scale) { return Size2i(Math::division_round_up(uint32_t(MAX(1, p_screen_size.width)), p_scale), Math::division_round_up(uint32_t(MAX(1, p_screen_size.height)), p_scale)); }
	void sun_shadow(RID p_depth, Size2i p_screen_size, uint32_t p_scale, RID p_lowres, const Projection &p_projection, const Vector3 &p_to_sun, float p_tan_half_angle, float p_t_max, uint32_t p_frame, RID p_visibility, RID p_rq_set, RID p_rq_bindless_set);

	ManyLights();
	~ManyLights();
};

} // namespace RendererRD
