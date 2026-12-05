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

namespace RendererRD {

// hyper-games #261 M1: per 128 px tile, 16 light candidates (one per stratum of the
// omni + spot light list) with their inverse pick probabilities. The opaque pass
// resamples 1..4 of them per pixel instead of looping every light in the cluster.
class ManyLights {
public:
	static constexpr uint32_t TILE_SIZE = 128;
	static constexpr uint32_t STRATA = 16;
	static constexpr uint32_t SETS = 4; // independent candidate sets per tile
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
		uint32_t pad;
	};
	static_assert(sizeof(PushConstant) == 96);

	ManyLightsCandidatesShaderRD shader;
	RID shader_version;
	RID pipeline;

public:
	// p_depth: single-sample depth (reverse-Z) of the finished pre-pass.
	// p_projection: the camera projection WITHOUT depth correction (it is applied here).
	void build_candidates(RID p_depth, Size2i p_screen_size, RID p_omni_lights, uint32_t p_omni_count, RID p_spot_lights, uint32_t p_spot_count, const Projection &p_projection, uint32_t p_frame, RID p_candidates);

	ManyLights();
	~ManyLights();
};

} // namespace RendererRD
