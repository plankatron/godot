/**************************************************************************/
/*  hzb.h                                                                 */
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

#include "servers/rendering/renderer_rd/shaders/effects/gpu_occlusion_cull.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/hzb_build.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"

#define RB_SCOPE_GPU_CULLING SNAME("gpu_culling")
#define RB_HZB SNAME("hzb")
#define RB_HZB_DEBUG SNAME("hzb_debug")

namespace RendererRD {

// hyper-games #259 S2: MIN depth pyramid (reverse-Z: farthest depth per texel),
// built from the depth pre-pass and kept in the render buffers across frames
// (S3 tests last frame's pyramid before the pre-pass, this frame's after it).
class HZB {
private:
	enum Mode {
		MODE_LEVEL0,
		MODE_LEVEL0_MSAA,
		MODE_REDUCE,
		MODE_DEBUG,
		MODE_MAX
	};

	struct PushConstant {
		int32_t source_size[2];
		int32_t dest_size[2];
		int32_t sample_count;
		int32_t source_mip;
		float z_near;
		float z_far;
	};

	HzbBuildShaderRD shader;
	RID shader_version;
	RID pipelines[MODE_MAX];

	void _dispatch(Mode p_mode, RID p_source, RID p_dest, const PushConstant &p_push_constant);

public:
	// Power-of-two size at or below p_size, per axis.
	static Size2i level0_size(const Size2i &p_size);
	static uint32_t mip_count(const Size2i &p_level0_size);

	// p_depth: the single-sample depth texture, or the MSAA depth when p_samples > 1.
	void build(Ref<RenderSceneBuffersRD> p_render_buffers, RID p_depth, Size2i p_depth_size, int p_samples);
	// Writes mip p_mip of the pyramid, as log distance, into RB_HZB_DEBUG (internal size) and returns it.
	RID debug_texture(Ref<RenderSceneBuffersRD> p_render_buffers, int p_mip, float p_z_near, float p_z_far);

	HZB();
	~HZB();
};

// hyper-games #259 S3: the early/late compute passes of two-pass occlusion culling
// (shaders/effects/gpu_occlusion_cull.glsl). Buffers are owned by the caller.
class GPUOcclusionCull {
public:
	struct Buffers {
		RID src_args; // CPU-written records (2 per element)
		RID dst_args; // GPU-written records the draws read
		RID elements; // CullElement per element
		RID history; // uint per slot
		RID stats; // {tested, culled}
		uint32_t element_count = 0;
	};

private:
	enum Mode {
		MODE_EARLY,
		MODE_LATE,
		MODE_MAX
	};

	struct PushConstant {
		float view_projection[16];
		float hzb_size[2];
		uint32_t element_count;
		uint32_t hzb_mips;
		float pad_texels;
		uint32_t pad[3];
	};
	static_assert(sizeof(PushConstant) == 96);

	GpuOcclusionCullShaderRD shader;
	RID shader_version;
	RID pipelines[MODE_MAX];

public:
	void early(const Buffers &p_buffers);
	// p_hzb: all mips of the pyramid; p_view_projection: depth-corrected world -> clip.
	void late(const Buffers &p_buffers, RID p_hzb, Size2i p_hzb_size, uint32_t p_hzb_mips, const Projection &p_view_projection, float p_pad_texels);

	GPUOcclusionCull();
	~GPUOcclusionCull();
};

} // namespace RendererRD
