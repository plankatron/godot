/**************************************************************************/
/*  hzb.cpp                                                               */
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

#include "hzb.h"

#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererRD;

HZB::HZB() {
	Vector<String> modes;
	modes.push_back("\n#define MODE_LEVEL0\n"); // MODE_LEVEL0
	modes.push_back("\n#define MODE_LEVEL0_MSAA\n"); // MODE_LEVEL0_MSAA
	modes.push_back("\n#define MODE_REDUCE\n"); // MODE_REDUCE
	modes.push_back("\n#define MODE_DEBUG\n"); // MODE_DEBUG

	shader.initialize(modes);
	shader_version = shader.version_create();

	for (int i = 0; i < MODE_MAX; i++) {
		pipelines[i] = RD::get_singleton()->compute_pipeline_create(shader.version_get_shader(shader_version, i));
	}
}

HZB::~HZB() {
	// Pipelines are owned by the shader version.
	shader.version_free(shader_version);
}

Size2i HZB::level0_size(const Size2i &p_size) {
	Size2i size;
	size.width = MAX(1, int(Math::nearest_power_of_2_templated(uint32_t(MAX(1, p_size.width)))));
	size.height = MAX(1, int(Math::nearest_power_of_2_templated(uint32_t(MAX(1, p_size.height)))));
	// nearest_power_of_2 rounds UP; level 0 must not be larger than the source.
	if (size.width > p_size.width) {
		size.width = MAX(1, size.width / 2);
	}
	if (size.height > p_size.height) {
		size.height = MAX(1, size.height / 2);
	}
	return size;
}

uint32_t HZB::mip_count(const Size2i &p_level0_size) {
	uint32_t count = 1;
	int largest = MAX(p_level0_size.width, p_level0_size.height);
	while (largest > 1) {
		largest >>= 1;
		count++;
	}
	return count;
}

void HZB::_dispatch(Mode p_mode, RID p_source, RID p_dest, const PushConstant &p_push_constant) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);

	RID nearest_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID shader_rid = shader.version_get_shader(shader_version, p_mode);
	ERR_FAIL_COND(shader_rid.is_null());

	RD::Uniform u_source(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest_sampler, p_source }));
	RD::Uniform u_dest(RD::UNIFORM_TYPE_IMAGE, 1, p_dest);

	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, pipelines[p_mode]);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_source, u_dest), 0);
	RD::get_singleton()->compute_list_set_push_constant(compute_list, &p_push_constant, sizeof(PushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(compute_list, p_push_constant.dest_size[0], p_push_constant.dest_size[1], 1);
	RD::get_singleton()->compute_list_end();
}

void HZB::build(Ref<RenderSceneBuffersRD> p_render_buffers, RID p_depth, Size2i p_depth_size, int p_samples) {
	ERR_FAIL_COND(p_render_buffers.is_null());
	ERR_FAIL_COND(p_depth.is_null());

	const Size2i size0 = level0_size(p_depth_size);
	const uint32_t mips = mip_count(size0);

	// Named textures are dropped when the render buffers are reconfigured (resize, MSAA, scale),
	// so this re-creates the pyramid at the new size.
	if (!p_render_buffers->has_texture(RB_SCOPE_GPU_CULLING, RB_HZB)) {
		p_render_buffers->create_texture(RB_SCOPE_GPU_CULLING, RB_HZB, RD::DATA_FORMAT_R32_SFLOAT, RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT, RD::TEXTURE_SAMPLES_1, size0, 1, mips);
	}

	RD::get_singleton()->draw_command_begin_label("GPU Culling HZB");

	PushConstant push_constant = {};
	push_constant.source_size[0] = p_depth_size.width;
	push_constant.source_size[1] = p_depth_size.height;
	push_constant.dest_size[0] = size0.width;
	push_constant.dest_size[1] = size0.height;
	push_constant.sample_count = MAX(1, p_samples);
	_dispatch(p_samples > 1 ? MODE_LEVEL0_MSAA : MODE_LEVEL0, p_depth, p_render_buffers->get_texture_slice(RB_SCOPE_GPU_CULLING, RB_HZB, 0, 0), push_constant);

	for (uint32_t m = 1; m < mips; m++) {
		push_constant.source_size[0] = MAX(1, size0.width >> (m - 1));
		push_constant.source_size[1] = MAX(1, size0.height >> (m - 1));
		push_constant.dest_size[0] = MAX(1, size0.width >> m);
		push_constant.dest_size[1] = MAX(1, size0.height >> m);
		_dispatch(MODE_REDUCE, p_render_buffers->get_texture_slice(RB_SCOPE_GPU_CULLING, RB_HZB, 0, m - 1), p_render_buffers->get_texture_slice(RB_SCOPE_GPU_CULLING, RB_HZB, 0, m), push_constant);
	}

	RD::get_singleton()->draw_command_end_label();
}

RID HZB::debug_texture(Ref<RenderSceneBuffersRD> p_render_buffers, int p_mip, float p_z_near, float p_z_far) {
	ERR_FAIL_COND_V(p_render_buffers.is_null(), RID());
	if (!p_render_buffers->has_texture(RB_SCOPE_GPU_CULLING, RB_HZB)) {
		return RID();
	}

	const RD::TextureFormat format = p_render_buffers->get_texture_format(RB_SCOPE_GPU_CULLING, RB_HZB);
	const Size2i size0(format.width, format.height);
	const int mip = CLAMP(p_mip, 0, int(format.mipmaps) - 1);
	const Size2i out_size = p_render_buffers->get_internal_size();

	if (!p_render_buffers->has_texture(RB_SCOPE_GPU_CULLING, RB_HZB_DEBUG)) {
		p_render_buffers->create_texture(RB_SCOPE_GPU_CULLING, RB_HZB_DEBUG, RD::DATA_FORMAT_R8G8B8A8_UNORM, RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT, RD::TEXTURE_SAMPLES_1, out_size, 1, 1);
	}

	PushConstant push_constant = {};
	push_constant.source_size[0] = size0.width;
	push_constant.source_size[1] = size0.height;
	push_constant.dest_size[0] = out_size.width;
	push_constant.dest_size[1] = out_size.height;
	push_constant.sample_count = 1;
	push_constant.source_mip = mip;
	push_constant.z_near = p_z_near;
	push_constant.z_far = p_z_far;

	RID all_mips = p_render_buffers->get_texture_slice(RB_SCOPE_GPU_CULLING, RB_HZB, 0, 0, 1, format.mipmaps);
	RID dest = p_render_buffers->get_texture(RB_SCOPE_GPU_CULLING, RB_HZB_DEBUG);
	_dispatch(MODE_DEBUG, all_mips, dest, push_constant);
	return dest;
}

GPUOcclusionCull::GPUOcclusionCull() {
	Vector<String> modes;
	modes.push_back("\n#define MODE_EARLY\n"); // MODE_EARLY
	modes.push_back("\n#define MODE_LATE\n"); // MODE_LATE

	// src_args (0) and elements (2) are CPU-written MultiUmaBuffers (BUFFER_CREATION_DYNAMIC_PERSISTENT_BIT),
	// which must be bound as STORAGE_BUFFER_DYNAMIC; SPIR-V cannot say so, the pipeline layout must.
	Vector<uint64_t> dynamic_buffers;
	dynamic_buffers.push_back(ShaderRD::DynamicBuffer::encode(0, 0));
	dynamic_buffers.push_back(ShaderRD::DynamicBuffer::encode(0, 2));
	shader.initialize(modes, String(), Vector<RD::PipelineImmutableSampler>(), dynamic_buffers);
	shader_version = shader.version_create();

	for (int i = 0; i < MODE_MAX; i++) {
		pipelines[i] = RD::get_singleton()->compute_pipeline_create(shader.version_get_shader(shader_version, i));
	}
}

GPUOcclusionCull::~GPUOcclusionCull() {
	shader.version_free(shader_version);
}

void GPUOcclusionCull::early(const Buffers &p_buffers) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	ERR_FAIL_COND(p_buffers.element_count == 0);

	RID shader_rid = shader.version_get_shader(shader_version, MODE_EARLY);
	ERR_FAIL_COND(shader_rid.is_null());

	RD::Uniform u_src(RD::UNIFORM_TYPE_STORAGE_BUFFER_DYNAMIC, 0, p_buffers.src_args);
	RD::Uniform u_dst(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, p_buffers.dst_args);
	RD::Uniform u_elements(RD::UNIFORM_TYPE_STORAGE_BUFFER_DYNAMIC, 2, p_buffers.elements);
	RD::Uniform u_history(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, p_buffers.history);
	RD::Uniform u_stats(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, p_buffers.stats);

	PushConstant push_constant = {};
	push_constant.element_count = p_buffers.element_count;

	RD::get_singleton()->draw_command_begin_label("GPU Occlusion Cull (early)");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, pipelines[MODE_EARLY]);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_src, u_dst, u_elements, u_history, u_stats), 0);
	RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(PushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(compute_list, p_buffers.element_count, 1, 1);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}

void GPUOcclusionCull::late(const Buffers &p_buffers, RID p_hzb, Size2i p_hzb_size, uint32_t p_hzb_mips, const Projection &p_view_projection, float p_pad_texels) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);
	ERR_FAIL_COND(p_buffers.element_count == 0);
	ERR_FAIL_COND(p_hzb.is_null());

	RID shader_rid = shader.version_get_shader(shader_version, MODE_LATE);
	ERR_FAIL_COND(shader_rid.is_null());

	RID nearest_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST_WITH_MIPMAPS, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);

	RD::Uniform u_src(RD::UNIFORM_TYPE_STORAGE_BUFFER_DYNAMIC, 0, p_buffers.src_args);
	RD::Uniform u_dst(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, p_buffers.dst_args);
	RD::Uniform u_elements(RD::UNIFORM_TYPE_STORAGE_BUFFER_DYNAMIC, 2, p_buffers.elements);
	RD::Uniform u_history(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, p_buffers.history);
	RD::Uniform u_stats(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, p_buffers.stats);
	RD::Uniform u_hzb(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 5, Vector<RID>({ nearest_sampler, p_hzb }));

	PushConstant push_constant = {};
	MaterialStorage::store_camera(p_view_projection, push_constant.view_projection);
	push_constant.hzb_size[0] = p_hzb_size.width;
	push_constant.hzb_size[1] = p_hzb_size.height;
	push_constant.element_count = p_buffers.element_count;
	push_constant.hzb_mips = p_hzb_mips;
	push_constant.pad_texels = p_pad_texels;

	RD::get_singleton()->draw_command_begin_label("GPU Occlusion Cull (late)");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, pipelines[MODE_LATE]);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_src, u_dst, u_elements, u_history, u_stats, u_hzb), 0);
	RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(PushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(compute_list, p_buffers.element_count, 1, 1);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}
