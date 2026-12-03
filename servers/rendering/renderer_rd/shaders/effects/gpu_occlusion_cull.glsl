#[compute]

#version 450

#VERSION_DEFINES

// hyper-games #259 S3: two-pass GPU occlusion culling of the Forward+ OPAQUE list.
// Records per element (same order as the list): [2i] colour-surface draw (opaque pass),
// [2i+1] depth-surface draw (depth pre-pass). The CPU writes src_args (S1); this shader
// writes dst_args, which the draws read.
//   MODE_EARLY (before the pre-pass): copy every record; a cullable element is drawn in
//     BOTH passes only if its instance was visible after last frame's late test.
//   MODE_LATE (after the HZB of this frame's pre-pass): test every cullable element
//     against the HZB; visible and not drawn early => draw it in the opaque pass AND in the
//     late depth pre-pass (depth records now hold only those late draws).
//     History = this test's result.
// Conservative: anything touching or behind the near plane, or not provably behind
// the farthest depth under its screen rectangle, is visible.

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct DrawArgs {
	uint index_count;
	uint instance_count;
	uint first_index;
	int vertex_offset;
	uint first_instance;
};

struct CullElement {
	vec3 aabb_min;
	uint slot;
	vec3 aabb_max;
	uint flags;
};

#define CULL_ELEMENT_FLAG_CULLABLE 1u

layout(set = 0, binding = 0, std430) restrict readonly buffer SrcArgs {
	DrawArgs data[];
}
src_args;

layout(set = 0, binding = 1, std430) restrict buffer DstArgs {
	DrawArgs data[];
}
dst_args;

layout(set = 0, binding = 2, std430) restrict readonly buffer Elements {
	CullElement data[];
}
elements;

layout(set = 0, binding = 3, std430) restrict buffer History {
	uint data[];
}
history;

layout(set = 0, binding = 4, std430) restrict buffer Stats {
	uint tested;
	uint culled; // hidden and not drawn early: skipped this frame
	uint hidden; // found hidden by this test (would be culled next frame); the idle skip reads this
	// visible but not drawn early, so drawn by the late pass only and ABSENT from the pre-pass depth this
	// test read: anything behind them was not seen as hidden. hidden == 0 proves nothing unless late == 0.
	uint late;
}
stats;

#ifdef MODE_LATE
layout(set = 0, binding = 5) uniform sampler2D hzb;
#endif

layout(push_constant, std430) uniform Params {
	mat4 view_projection; // depth-corrected (Vulkan clip space, reverse-Z), world -> clip
	vec2 hzb_size; // level-0 size in texels
	uint element_count;
	uint hzb_mips;
	float pad_texels; // grow the screen rectangle by this many level-0 texels each side
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

#ifdef MODE_LATE
bool is_visible(CullElement e) {
	vec2 rect_min = vec2(1e30);
	vec2 rect_max = vec2(-1e30);
	float nearest = 0.0; // reverse-Z: larger is nearer

	for (uint c = 0u; c < 8u; c++) {
		vec3 corner = vec3((c & 1u) != 0u ? e.aabb_max.x : e.aabb_min.x,
				(c & 2u) != 0u ? e.aabb_max.y : e.aabb_min.y,
				(c & 4u) != 0u ? e.aabb_max.z : e.aabb_min.z);
		vec4 clip = params.view_projection * vec4(corner, 1.0);
		if (clip.w <= 1e-5) {
			return true; // touches or crosses the camera plane
		}
		vec3 ndc = clip.xyz / clip.w;
		if (ndc.z >= 1.0) {
			return true; // in front of the near plane
		}
		vec2 uv = ndc.xy * 0.5 + 0.5;
		rect_min = min(rect_min, uv);
		rect_max = max(rect_max, uv);
		nearest = max(nearest, ndc.z);
	}

	if (any(greaterThan(rect_min, vec2(1.0))) || any(lessThan(rect_max, vec2(0.0)))) {
		return true; // off screen: the CPU frustum cull keeps it; do not guess
	}

	vec2 lo = clamp(rect_min, vec2(0.0), vec2(1.0)) * params.hzb_size - params.pad_texels;
	vec2 hi = clamp(rect_max, vec2(0.0), vec2(1.0)) * params.hzb_size + params.pad_texels;
	vec2 extent = max(hi - lo, vec2(1.0));
	// At this mip the rectangle spans at most 2 texels per axis.
	int mip = clamp(int(ceil(log2(max(extent.x, extent.y)))), 0, int(params.hzb_mips) - 1);
	ivec2 mip_size = max(ivec2(params.hzb_size) >> mip, ivec2(1));
	ivec2 a = clamp(ivec2(floor(lo / float(1 << mip))), ivec2(0), mip_size - 1);
	ivec2 b = clamp(ivec2(floor(hi / float(1 << mip))), ivec2(0), mip_size - 1);

	float farthest = 1.0;
	for (int y = a.y; y <= b.y; y++) {
		for (int x = a.x; x <= b.x; x++) {
			farthest = min(farthest, texelFetch(hzb, ivec2(x, y), mip).r);
		}
	}
	// Hidden only if its nearest point is strictly behind the farthest occluder depth there.
	return nearest >= farthest;
}
#endif

void main() {
	uint i = gl_GlobalInvocationID.x;
	if (i >= params.element_count) {
		return;
	}
	CullElement e = elements.data[i];
	bool cullable = (e.flags & CULL_ELEMENT_FLAG_CULLABLE) != 0u;

#ifdef MODE_EARLY
	if (i == 0u) {
		// Reset the counters each frame (the late pass is a later dispatch, so this lands first).
		stats.tested = 0u;
		stats.culled = 0u;
		stats.hidden = 0u;
		stats.late = 0u;
	}
	DrawArgs color = src_args.data[i * 2u];
	DrawArgs depth = src_args.data[i * 2u + 1u];
	if (cullable && history.data[e.slot] == 0u) {
		color.instance_count = 0u;
		depth.instance_count = 0u;
	}
	dst_args.data[i * 2u] = color;
	dst_args.data[i * 2u + 1u] = depth;
#endif

#ifdef MODE_LATE
	// The depth records are re-used for the LATE depth pre-pass, which draws only what this test adds
	// (so the opaque pass, which tests EQUAL against the pre-pass depth, finds those objects' depth).
	// Everything drawn early is already in the depth buffer: its late depth record is 0.
	if (!cullable) {
		dst_args.data[i * 2u + 1u].instance_count = 0u;
		return;
	}
	bool visible = is_visible(e);
	// Drawn early <=> its pre-pass record still has instances (set by MODE_EARLY for THIS element;
	// the shared per-instance history slot is not used here, other surfaces may be writing it).
	bool drawn_early = dst_args.data[i * 2u + 1u].instance_count != 0u;
	if (visible && !drawn_early) {
		dst_args.data[i * 2u].instance_count = src_args.data[i * 2u].instance_count;
		dst_args.data[i * 2u + 1u].instance_count = src_args.data[i * 2u + 1u].instance_count;
		atomicAdd(stats.late, 1u);
	} else {
		dst_args.data[i * 2u + 1u].instance_count = 0u;
	}
	history.data[e.slot] = visible ? 1u : 0u;
	atomicAdd(stats.tested, 1u);
	if (!visible) {
		atomicAdd(stats.hidden, 1u);
		if (!drawn_early) {
			atomicAdd(stats.culled, 1u);
		}
	}
#endif
}
