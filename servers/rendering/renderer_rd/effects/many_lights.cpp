/**************************************************************************/
/*  many_lights.cpp                                                       */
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

#include "many_lights.h"

#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "core/config/project_settings.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererRD;

ManyLights::ManyLights() {
	Vector<String> modes;
	modes.push_back("\n");
	shader.initialize(modes);
	shader_version = shader.version_create();
	pipeline = RD::get_singleton()->compute_pipeline_create(shader.version_get_shader(shader_version, 0));

	shade_shader.initialize(modes);
	shade_shader_version = shade_shader.version_create();
	shade_pipeline = RD::get_singleton()->compute_pipeline_create(shade_shader.version_get_shader(shade_shader_version, 0));

	if (RD::get_singleton()->has_feature(RD::SUPPORTS_RAY_QUERY)) {
		Vector<String> rq_modes;
		rq_modes.push_back("\n#define USE_RAY_QUERY_SHADOWS\n");
		shade_rq_shader.initialize(rq_modes);
		shade_rq_shader_version = shade_rq_shader.version_create();
		RID rq_shader = shade_rq_shader.version_get_shader(shade_rq_shader_version, 0);
		if (rq_shader.is_valid()) {
			shade_rq_pipeline = RD::get_singleton()->compute_pipeline_create(rq_shader);
		} else {
			WARN_PRINT("Many lights: the ray-traced shadow shader did not compile; using the shadow atlas.");
		}
	}

	temporal_shader.initialize(modes);
	temporal_shader_version = temporal_shader.version_create();
	temporal_pipeline = RD::get_singleton()->compute_pipeline_create(temporal_shader.version_get_shader(temporal_shader_version, 0));

	spatial_shader.initialize(modes);
	spatial_shader_version = spatial_shader.version_create();
	spatial_pipeline = RD::get_singleton()->compute_pipeline_create(spatial_shader.version_get_shader(spatial_shader_version, 0));

	if (RD::get_singleton()->has_feature(RD::SUPPORTS_RAY_QUERY)) {
		Vector<String> sun_modes;
		sun_modes.push_back("\n");
		sun_modes.push_back("\n#define MODE_UPSAMPLE\n");
		sun_shader.initialize(sun_modes);
		sun_shader_version = sun_shader.version_create();
		RID sun = sun_shader.version_get_shader(sun_shader_version, 0);
		RID sun_upsample = sun_shader.version_get_shader(sun_shader_version, 1);
		if (sun.is_valid() && sun_upsample.is_valid()) {
			sun_pipeline = RD::get_singleton()->compute_pipeline_create(sun);
			sun_upsample_pipeline = RD::get_singleton()->compute_pipeline_create(sun_upsample);
		} else {
			WARN_PRINT("Ray-traced sun shadow shader did not compile; the sun keeps its shadow map.");
		}
	}
}

ManyLights::~ManyLights() {
	// The pipeline is owned by the shader version.
	shader.version_free(shader_version);
	shade_shader.version_free(shade_shader_version);
	if (shade_rq_shader_version.is_valid()) {
		shade_rq_shader.version_free(shade_rq_shader_version);
	}
	temporal_shader.version_free(temporal_shader_version);
	spatial_shader.version_free(spatial_shader_version);
	if (sun_shader_version.is_valid()) {
		sun_shader.version_free(sun_shader_version);
	}
}

void ManyLights::sun_shadow(RID p_depth, Size2i p_screen_size, uint32_t p_scale, RID p_lowres, const Projection &p_projection, const Vector3 &p_to_sun, float p_tan_half_angle, float p_t_max, uint32_t p_frame, RID p_visibility, RID p_rq_set, RID p_rq_bindless_set) {
	ERR_FAIL_COND(!has_ray_traced_sun());
	const bool scaled = p_scale > 1;
	ERR_FAIL_COND(scaled && p_lowres.is_null());
	ERR_FAIL_COND(p_depth.is_null() || p_visibility.is_null() || p_rq_set.is_null() || p_rq_bindless_set.is_null());
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);
	RID shader_rid = sun_shader.version_get_shader(sun_shader_version, 0);
	ERR_FAIL_COND(shader_rid.is_null());

	RID nearest_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest_sampler, p_depth }));
	RD::Uniform u_trace_out(RD::UNIFORM_TYPE_IMAGE, 2, scaled ? p_lowres : p_visibility);

	Projection correction;
	correction.set_depth_correction(true);
	const Projection inv_projection = (correction * p_projection).inverse();

	SunPushConstant push_constant = {};
	MaterialStorage::store_camera(inv_projection, push_constant.inv_projection);
	push_constant.to_sun[0] = p_to_sun.x;
	push_constant.to_sun[1] = p_to_sun.y;
	push_constant.to_sun[2] = p_to_sun.z;
	push_constant.to_sun[3] = p_tan_half_angle;
	push_constant.screen_size[0] = p_screen_size.width;
	push_constant.screen_size[1] = p_screen_size.height;
	push_constant.frame = p_frame;
	push_constant.t_max = p_t_max;
	const Size2i lowres_size = scaled ? sun_lowres_size(p_screen_size, p_scale) : p_screen_size;
	push_constant.lowres_size[0] = lowres_size.width;
	push_constant.lowres_size[1] = lowres_size.height;
	push_constant.scale = scaled ? p_scale : 1;

	RD::get_singleton()->draw_command_begin_label("Ray Traced Sun Shadow");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, sun_pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_depth, u_trace_out), 0);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, p_rq_set, 1);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, p_rq_bindless_set, 2);
	RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(SunPushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(compute_list, lowres_size.width, lowres_size.height, 1);
	if (scaled) {
		RID upsample_rid = sun_shader.version_get_shader(sun_shader_version, 1);
		RD::Uniform u_lowres(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest_sampler, p_lowres }));
		RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 2, p_visibility);
		RD::get_singleton()->compute_list_add_barrier(compute_list);
		RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, sun_upsample_pipeline);
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(upsample_rid, 0, u_depth, u_lowres, u_out), 0);
		RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(SunPushConstant));
		RD::get_singleton()->compute_list_dispatch_threads(compute_list, p_screen_size.width, p_screen_size.height, 1);
	}
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}

Size2i ManyLights::tile_count(const Size2i &p_screen_size) {
	return Size2i(Math::division_round_up(uint32_t(MAX(1, p_screen_size.width)), TILE_SIZE), Math::division_round_up(uint32_t(MAX(1, p_screen_size.height)), TILE_SIZE));
}

uint32_t ManyLights::buffer_size(const Size2i &p_screen_size) {
	const Size2i tiles = tile_count(p_screen_size);
	return uint32_t(tiles.width * tiles.height) * (1 + SLABS * SETS * STRATA) * ENTRY_SIZE;
}

void ManyLights::build_candidates(RID p_depth, Size2i p_screen_size, RID p_omni_lights, uint32_t p_omni_count, RID p_spot_lights, uint32_t p_spot_count, RID p_area_lights, uint32_t p_area_count, const Projection &p_projection, uint32_t p_frame, RID p_candidates, uint32_t p_fixed_lamps) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);
	ERR_FAIL_COND(p_depth.is_null() || p_candidates.is_null() || p_omni_lights.is_null() || p_spot_lights.is_null() || p_area_lights.is_null());

	RID shader_rid = shader.version_get_shader(shader_version, 0);
	ERR_FAIL_COND(shader_rid.is_null());

	RID nearest_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);

	RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest_sampler, p_depth }));
	RD::Uniform u_omni(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, p_omni_lights);
	RD::Uniform u_spot(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, p_spot_lights);
	RD::Uniform u_out(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, p_candidates);
	RD::Uniform u_area(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, p_area_lights);

	// Same reconstruction as the SSR effect: uv * 2 - 1 and raw depth through the
	// inverse of the depth-corrected (Vulkan 0..1, flipped Y) projection.
	Projection correction;
	correction.set_depth_correction(true);
	const Projection inv_projection = (correction * p_projection).inverse();

	const Size2i tiles = tile_count(p_screen_size);

	PushConstant push_constant = {};
	MaterialStorage::store_camera(inv_projection, push_constant.inv_projection);
	push_constant.screen_size[0] = p_screen_size.width;
	push_constant.screen_size[1] = p_screen_size.height;
	push_constant.tile_count[0] = tiles.width;
	push_constant.tile_count[1] = tiles.height;
	push_constant.omni_count = p_omni_count;
	push_constant.spot_count = p_spot_count;
	push_constant.frame = p_frame;
	push_constant.area_count = p_area_count;
	push_constant.fixed_lamps = MIN(p_fixed_lamps, 15u);

	RD::get_singleton()->draw_command_begin_label("Many Lights Candidates");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_depth, u_omni, u_spot, u_out, u_area), 0);
	RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(PushConstant));
	RD::get_singleton()->compute_list_dispatch(compute_list, tiles.width, tiles.height, 1);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}

void ManyLights::shade(RID p_depth, RID p_normal_roughness, Size2i p_screen_size, RID p_omni_lights, RID p_spot_lights, RID p_candidates, RID p_shadow_atlas, RID p_shadow_sampler, const Vector2 &p_shadow_atlas_pixel_size, const Projection &p_projection, uint32_t p_frame, uint32_t p_samples, RID p_diffuse, RID p_spec_f0, RID p_spec_f90, RID p_direction, RID p_rq_set, RID p_rq_bindless_set) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);
	ERR_FAIL_COND(p_depth.is_null() || p_normal_roughness.is_null() || p_candidates.is_null() || p_shadow_atlas.is_null() || p_shadow_sampler.is_null());
	ERR_FAIL_COND(p_diffuse.is_null() || p_spec_f0.is_null() || p_spec_f90.is_null());

	const bool use_rq = p_rq_set.is_valid() && p_rq_bindless_set.is_valid() && shade_rq_pipeline.is_valid();
	RID shader_rid = use_rq ? shade_rq_shader.version_get_shader(shade_rq_shader_version, 0) : shade_shader.version_get_shader(shade_shader_version, 0);
	ERR_FAIL_COND(shader_rid.is_null());

	RID nearest_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);

	RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest_sampler, p_depth }));
	RD::Uniform u_normal(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest_sampler, p_normal_roughness }));
	RD::Uniform u_omni(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, p_omni_lights);
	RD::Uniform u_spot(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, p_spot_lights);
	RD::Uniform u_candidates(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, p_candidates);
	RD::Uniform u_shadow(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 5, Vector<RID>({ p_shadow_sampler, p_shadow_atlas }));
	RD::Uniform u_diffuse(RD::UNIFORM_TYPE_IMAGE, 6, p_diffuse);
	RD::Uniform u_spec_f0(RD::UNIFORM_TYPE_IMAGE, 7, p_spec_f0);
	RD::Uniform u_spec_f90(RD::UNIFORM_TYPE_IMAGE, 8, p_spec_f90);
	RD::Uniform u_direction(RD::UNIFORM_TYPE_IMAGE, 9, p_direction);

	Projection correction;
	correction.set_depth_correction(true);
	const Projection inv_projection = (correction * p_projection).inverse();

	const Size2i half = half_size(p_screen_size);

	ShadePushConstant push_constant = {};
	MaterialStorage::store_camera(inv_projection, push_constant.inv_projection);
	push_constant.screen_size[0] = p_screen_size.width;
	push_constant.screen_size[1] = p_screen_size.height;
	push_constant.half_size[0] = half.width;
	push_constant.half_size[1] = half.height;
	push_constant.tiles_x = tile_count(p_screen_size).width;
	push_constant.frame = p_frame;
	push_constant.samples = MAX(1u, p_samples);
	push_constant.shadow_atlas_pixel_size[0] = p_shadow_atlas_pixel_size.x;
	push_constant.shadow_atlas_pixel_size[1] = p_shadow_atlas_pixel_size.y;

	RD::get_singleton()->draw_command_begin_label("Many Lights Shade");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, use_rq ? shade_rq_pipeline : shade_pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_depth, u_normal, u_omni, u_spot, u_candidates, u_shadow, u_diffuse, u_spec_f0, u_spec_f90, u_direction), 0);
	if (use_rq) {
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, p_rq_set, 1);
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, p_rq_bindless_set, 2);
	}
	RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(ShadePushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(compute_list, half.width, half.height, 1);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}

void ManyLights::temporal(RID p_depth, RID p_normal_roughness, float p_clamp_gamma, float p_dynamic_max_frames, float p_spatial_frames, Size2i p_screen_size, const RID *p_current, const RID *p_history, const RID *p_out, const Projection &p_projection, const Transform3D &p_cam_transform, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform, uint32_t p_frame, bool p_reset, float p_max_frames) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);
	ERR_FAIL_COND(p_depth.is_null());

	RID shader_rid = temporal_shader.version_get_shader(temporal_shader_version, 0);
	ERR_FAIL_COND(shader_rid.is_null());

	RID nearest_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);

	RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest_sampler, p_depth }));
	RD::Uniform u_cur_d(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest_sampler, p_current[0] }));
	RD::Uniform u_cur_s0(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 2, Vector<RID>({ nearest_sampler, p_current[1] }));
	RD::Uniform u_cur_s90(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 3, Vector<RID>({ nearest_sampler, p_current[2] }));
	RD::Uniform u_his_d(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 4, Vector<RID>({ nearest_sampler, p_history[0] }));
	RD::Uniform u_his_s0(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 5, Vector<RID>({ nearest_sampler, p_history[1] }));
	RD::Uniform u_his_s90(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 6, Vector<RID>({ nearest_sampler, p_history[2] }));
	RD::Uniform u_out_d(RD::UNIFORM_TYPE_IMAGE, 7, p_out[0]);
	RD::Uniform u_out_s0(RD::UNIFORM_TYPE_IMAGE, 8, p_out[1]);
	RD::Uniform u_out_s90(RD::UNIFORM_TYPE_IMAGE, 9, p_out[2]);
	RD::Uniform u_cur_dir(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 10, Vector<RID>({ nearest_sampler, p_current[3] }));
	RD::Uniform u_his_dir(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 11, Vector<RID>({ nearest_sampler, p_history[3] }));
	RD::Uniform u_out_dir(RD::UNIFORM_TYPE_IMAGE, 12, p_out[3]);
	RD::Uniform u_nr(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 13, Vector<RID>({ nearest_sampler, p_normal_roughness }));

	// (uv * 2 - 1, raw depth) of this frame -> view -> world -> last frame's view -> last frame's clip.
	Projection correction;
	correction.set_depth_correction(true);
	const Projection inv_projection = (correction * p_projection).inverse();
	const Projection prev_projection = correction * p_prev_projection;
	const Projection reproject = prev_projection * Projection(p_prev_cam_transform.affine_inverse() * p_cam_transform) * inv_projection;

	const Size2i half = half_size(p_screen_size);

	TemporalPushConstant push_constant = {};
	MaterialStorage::store_camera(reproject, push_constant.reproject);
	for (int i = 0; i < 4; i++) {
		push_constant.inv_projection_w[i] = inv_projection.columns[i][3];
	}
	push_constant.screen_size[0] = p_screen_size.width;
	push_constant.screen_size[1] = p_screen_size.height;
	push_constant.half_size[0] = half.width;
	push_constant.half_size[1] = half.height;
	push_constant.frame = p_frame;
	push_constant.reset = p_reset ? 1 : 0;
	push_constant.max_frames = MAX(1.0f, p_max_frames);
	push_constant.depth_tolerance = 0.05f;
	push_constant.debug = GLOBAL_GET_CACHED(bool, "rendering/lights_and_shadows/stochastic_lights_debug") ? 1 : 0;
	push_constant.clamp_gamma = MAX(0.0f, p_clamp_gamma);
	push_constant.dynamic_max_frames = MAX(1.0f, p_dynamic_max_frames);
	push_constant.spatial_frames = MAX(0.0f, p_spatial_frames);

	RD::get_singleton()->draw_command_begin_label("Many Lights Temporal");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, temporal_pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_depth, u_cur_d, u_cur_s0, u_cur_s90, u_his_d, u_his_s0, u_his_s90, u_out_d, u_out_s0, u_out_s90, u_cur_dir, u_his_dir, u_out_dir, u_nr), 0);
	RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(TemporalPushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(compute_list, half.width, half.height, 1);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}

void ManyLights::spatial(RID p_normal_roughness, float p_spatial_frames, Size2i p_screen_size, const RID *p_in, const RID *p_out, uint32_t p_frame) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);
	ERR_FAIL_COND(p_normal_roughness.is_null());

	RID shader_rid = spatial_shader.version_get_shader(spatial_shader_version, 0);
	ERR_FAIL_COND(shader_rid.is_null());

	RID nearest_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);

	RD::Uniform u_nr(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest_sampler, p_normal_roughness }));
	RD::Uniform u_in_d(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest_sampler, p_in[0] }));
	RD::Uniform u_in_s0(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 2, Vector<RID>({ nearest_sampler, p_in[1] }));
	RD::Uniform u_in_s90(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 3, Vector<RID>({ nearest_sampler, p_in[2] }));
	RD::Uniform u_in_dir(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 4, Vector<RID>({ nearest_sampler, p_in[3] }));
	RD::Uniform u_out_d(RD::UNIFORM_TYPE_IMAGE, 5, p_out[0]);
	RD::Uniform u_out_s0(RD::UNIFORM_TYPE_IMAGE, 6, p_out[1]);
	RD::Uniform u_out_s90(RD::UNIFORM_TYPE_IMAGE, 7, p_out[2]);
	RD::Uniform u_out_dir(RD::UNIFORM_TYPE_IMAGE, 8, p_out[3]);

	const Size2i half = half_size(p_screen_size);

	SpatialPushConstant push_constant = {};
	push_constant.screen_size[0] = p_screen_size.width;
	push_constant.screen_size[1] = p_screen_size.height;
	push_constant.half_size[0] = half.width;
	push_constant.half_size[1] = half.height;
	push_constant.frame = p_frame;
	push_constant.spatial_frames = MAX(0.0f, p_spatial_frames);
	push_constant.depth_tolerance = 0.05f; // as temporal()
	push_constant.normal_power = 16.0f; // weight 0.5 at ~17 degrees

	RD::get_singleton()->draw_command_begin_label("Many Lights Spatial");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, spatial_pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_nr, u_in_d, u_in_s0, u_in_s90, u_in_dir, u_out_d, u_out_s0, u_out_s90, u_out_dir), 0);
	RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(SpatialPushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(compute_list, half.width, half.height, 1);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}
