#[compute]

#version 450

#VERSION_DEFINES

// hyper-games #261 M2: temporal accumulation of the half-res demodulated lighting
// (many_lights_shade.glsl). Per half-res texel: reproject the surface it shaded this frame into
// last frame's view, bilinearly fetch last frame's accumulated lighting there (taps whose view z
// does not match are dropped: disocclusion), and blend with an exponential moving average whose
// weight follows the number of frames accumulated (1 / n, n capped at max_frames).
// History lives in the alpha channels: diffuse.a = view z, spec_f90.a = frames accumulated.
// HISTORY CLAMP (#261 step 2): the reprojection is camera-only, so where the lighting itself
// changed (a moving object, its shadow, a light switched or moved) the history is wrong while
// its depth still matches. History is clamped per channel to mean +- clamp_gamma * sigma of this
// frame's 3x3 half-res neighbourhood, and pixels of moving objects (the pre-pass's DYNAMIC bit
// in normal_roughness.a) keep at most dynamic_max_frames frames. clamp_gamma 0 = off.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D depth_buffer;
layout(set = 0, binding = 1) uniform sampler2D current_diffuse;
layout(set = 0, binding = 2) uniform sampler2D current_spec_f0;
layout(set = 0, binding = 3) uniform sampler2D current_spec_f90;
layout(set = 0, binding = 4) uniform sampler2D history_diffuse;
layout(set = 0, binding = 5) uniform sampler2D history_spec_f0;
layout(set = 0, binding = 6) uniform sampler2D history_spec_f90;

layout(rgba16f, set = 0, binding = 7) uniform restrict writeonly image2D out_diffuse;
layout(rgba16f, set = 0, binding = 8) uniform restrict writeonly image2D out_spec_f0;
layout(rgba16f, set = 0, binding = 9) uniform restrict writeonly image2D out_spec_f90;

// Mean light direction + shaded N.L (many_lights_shade.glsl out_direction), averaged the same way.
layout(set = 0, binding = 10) uniform sampler2D current_direction;
layout(set = 0, binding = 11) uniform sampler2D history_direction;
layout(rgba16f, set = 0, binding = 12) uniform restrict writeonly image2D out_direction;
// Full res; a > 0.5 = a DYNAMIC instance (scene_forward_clustered.glsl MODE_RENDER_NORMAL_ROUGHNESS).
layout(set = 0, binding = 13) uniform sampler2D normal_roughness_buffer;

layout(push_constant, std430) uniform Params {
	mat4 reproject; // (this frame's uv * 2 - 1, raw depth, 1) -> last frame's clip space, homogeneous
	// The w row of this frame's inverse projection: the homogeneous scale s of view = P^-1 (ndc, 1),
	// which the reprojected clip carries too (last frame's view z = -clip.w / s).
	vec4 inv_projection_w;
	ivec2 screen_size;
	ivec2 half_size;
	uint frame;
	uint reset;
	float max_frames;
	float depth_tolerance; // relative view-z mismatch that still counts as the same surface
	uint debug; // 1: diffuse = (reset, valid footprint, frames / max_frames) * 4, no specular
	float clamp_gamma; // history clamp width in neighbourhood sigmas; 0 = no clamp
	float dynamic_max_frames; // history cap on pixels of moving objects (with the clamp on)
	float spatial_frames; // texels with fewer frames mix in spatial_mean(); 0 = off (#261 step 2b)
}
params;

// #261 step 2b, the grain on texels with little history (new surfaces, moving objects capped at
// dynamic_max_frames): an edge-aware 3x3 mean of THIS frame's lighting. A neighbour's weight falls
// linearly to 0 at a view-z difference of depth_tolerance (relative), so the mean does not cross
// depth edges; sky texels (a == 0) are skipped. The centre always has weight 1.
void spatial_mean(ivec2 hp, float cz, out vec3 d, out vec3 s0, out vec3 s90, out vec4 dir) {
	d = vec3(0.0);
	s0 = vec3(0.0);
	s90 = vec3(0.0);
	dir = vec4(0.0);
	float ws = 0.0;
	float tol = max(abs(cz) * params.depth_tolerance, 0.01);
	for (int y = -1; y <= 1; y++) {
		for (int x = -1; x <= 1; x++) {
			ivec2 q = clamp(hp + ivec2(x, y), ivec2(0), params.half_size - 1);
			vec4 qd = texelFetch(current_diffuse, q, 0);
			if (qd.a == 0.0) {
				continue;
			}
			float w = max(0.0, 1.0 - abs(qd.a - cz) / tol);
			if (w <= 0.0) {
				continue;
			}
			d += qd.rgb * w;
			s0 += texelFetch(current_spec_f0, q, 0).rgb * w;
			s90 += texelFetch(current_spec_f90, q, 0).rgb * w;
			dir += texelFetch(current_direction, q, 0) * w;
			ws += w;
		}
	}
	d /= ws;
	s0 /= ws;
	s90 /= ws;
	dir /= ws;
}

// How much of spatial_mean() replaces this frame's own value, for a texel that will hold n frames:
// all of it at n = 1, none from n = spatial_frames on.
float spatial_weight(float n) {
	if (params.spatial_frames <= 1.0) {
		return 0.0;
	}
	return clamp((params.spatial_frames - n) / (params.spatial_frames - 1.0), 0.0, 1.0);
}

// Replace this frame's lighting with its spatial mean by spatial_weight(n).
void apply_spatial(ivec2 hp, float n, inout vec4 cur_d, inout vec3 cur_s0, inout vec3 cur_s90, inout vec4 cur_dir) {
	float sw = spatial_weight(n);
	if (sw <= 0.0) {
		return;
	}
	vec3 md, m0, m90;
	vec4 mdir;
	spatial_mean(hp, cur_d.a, md, m0, m90, mdir);
	cur_d.rgb = mix(cur_d.rgb, md, sw);
	cur_s0 = mix(cur_s0, m0, sw);
	cur_s90 = mix(cur_s90, m90, sw);
	cur_dir = mix(cur_dir, mdir, sw);
}

void main() {
	const ivec2 hp = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(hp, params.half_size))) {
		return;
	}

	vec4 cur_d = texelFetch(current_diffuse, hp, 0);
	vec3 cur_s0 = texelFetch(current_spec_f0, hp, 0).rgb;
	vec3 cur_s90 = texelFetch(current_spec_f90, hp, 0).rgb;
	vec4 cur_dir = texelFetch(current_direction, hp, 0);

	if (params.debug != 0u && cur_d.a != 0.0 && params.reset != 0u) {
		imageStore(out_diffuse, hp, vec4(4.0, 0.0, 0.0, cur_d.a));
		imageStore(out_spec_f0, hp, vec4(0.0));
		imageStore(out_spec_f90, hp, vec4(0.0, 0.0, 0.0, 1.0));
		imageStore(out_direction, hp, cur_dir);
		return;
	}
	if (cur_d.a == 0.0 || params.reset != 0u) {
		// Sky, or no usable history (1 frame: the full spatial mean, not on sky).
		if (cur_d.a != 0.0) {
			apply_spatial(hp, 1.0, cur_d, cur_s0, cur_s90, cur_dir);
		}
		imageStore(out_diffuse, hp, cur_d);
		imageStore(out_spec_f0, hp, vec4(cur_s0, 0.0));
		imageStore(out_spec_f90, hp, vec4(cur_s90, cur_d.a == 0.0 ? 0.0 : 1.0));
		imageStore(out_direction, hp, cur_dir);
		return;
	}

	// The full-res pixel this texel shaded this frame (same rotation as the shade pass).
	const uint f4 = params.frame & 3u;
	const ivec2 fp = min(hp * 2 + ivec2(f4 & 1u, f4 >> 1u), params.screen_size - 1);
	float depth = texelFetch(depth_buffer, fp, 0).r;
	// Reproject the CENTRE of the 2x2 block (with this frame's depth), not the jittered pixel: the
	// history texels hold a blend of all four positions, i.e. sit at the block centre. Reprojecting
	// the jittered pixel offsets a still camera by +-1/4 texel every frame, and the bilinear
	// history fetch then blurs a little more each frame.
	vec2 uv = vec2(hp * 2 + 1) / vec2(params.screen_size);
	vec4 ndc = vec4(uv * 2.0 - 1.0, depth, 1.0);
	vec4 prev_clip = params.reproject * ndc;
	float s = dot(params.inv_projection_w, ndc);
	prev_clip /= s; // now the clip of the view-space point with w = 1

	vec3 hist_d = vec3(0.0);
	vec3 hist_s0 = vec3(0.0);
	vec3 hist_s90 = vec3(0.0);
	vec4 hist_dir = vec4(0.0);
	float hist_n = 0.0;
	float wsum = 0.0;

	if (prev_clip.w > 0.0) {
		vec2 prev_uv = (prev_clip.xy / prev_clip.w) * 0.5 + 0.5;
		float prev_z = -prev_clip.w; // view-space z of this surface in last frame's view
		// Last frame's texels sit (on average) at the centre of their 2x2 blocks.
		vec2 t = prev_uv * vec2(params.half_size) - 0.5;
		ivec2 i0 = ivec2(floor(t));
		vec2 f = t - vec2(i0);
		float tolerance = max(abs(prev_z) * params.depth_tolerance, 0.01);
		for (int k = 0; k < 4; k++) {
			ivec2 o = ivec2(k & 1, k >> 1);
			ivec2 tc = i0 + o;
			if (any(lessThan(tc, ivec2(0))) || any(greaterThanEqual(tc, params.half_size))) {
				continue;
			}
			vec4 hd = texelFetch(history_diffuse, tc, 0);
			if (hd.a == 0.0 || abs(hd.a - prev_z) > tolerance) {
				continue;
			}
			float w = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
			vec4 h90 = texelFetch(history_spec_f90, tc, 0);
			hist_d += hd.rgb * w;
			hist_s0 += texelFetch(history_spec_f0, tc, 0).rgb * w;
			hist_s90 += h90.rgb * w;
			hist_dir += texelFetch(history_direction, tc, 0) * w;
			hist_n += h90.a * w;
			wsum += w;
		}
	}

	if (params.debug != 0u) {
		float dn = wsum < 0.01 ? 1.0 : min(hist_n / wsum * min(wsum, 1.0), params.max_frames - 1.0) + 1.0;
		imageStore(out_diffuse, hp, vec4(0.0, 4.0 * min(wsum, 1.0), 4.0 * dn / params.max_frames, cur_d.a));
		imageStore(out_spec_f0, hp, vec4(0.0));
		imageStore(out_spec_f90, hp, vec4(0.0, 0.0, 0.0, dn));
		imageStore(out_direction, hp, vec4(0.0));
		return;
	}
	if (wsum < 0.01) {
		// Disoccluded: 1 frame, the full spatial mean.
		apply_spatial(hp, 1.0, cur_d, cur_s0, cur_s90, cur_dir);
		imageStore(out_diffuse, hp, cur_d);
		imageStore(out_spec_f0, hp, vec4(cur_s0, 0.0));
		imageStore(out_spec_f90, hp, vec4(cur_s90, 1.0));
		imageStore(out_direction, hp, cur_dir);
		return;
	}

	hist_d /= wsum;
	hist_s0 /= wsum;
	hist_s90 /= wsum;
	hist_dir /= wsum;
	// A partly valid footprint carries proportionally less history.
	float max_frames = params.max_frames;
	if (params.clamp_gamma > 0.0) {
		vec3 m1_d = vec3(0.0), m2_d = vec3(0.0);
		vec3 m1_s0 = vec3(0.0), m2_s0 = vec3(0.0);
		vec3 m1_s90 = vec3(0.0), m2_s90 = vec3(0.0);
		float cnt = 0.0;
		for (int y = -1; y <= 1; y++) {
			for (int x = -1; x <= 1; x++) {
				ivec2 q = clamp(hp + ivec2(x, y), ivec2(0), params.half_size - 1);
				vec4 qd = texelFetch(current_diffuse, q, 0);
				if (qd.a == 0.0) {
					continue; // sky
				}
				vec3 q0 = texelFetch(current_spec_f0, q, 0).rgb;
				vec3 q90 = texelFetch(current_spec_f90, q, 0).rgb;
				m1_d += qd.rgb;
				m2_d += qd.rgb * qd.rgb;
				m1_s0 += q0;
				m2_s0 += q0 * q0;
				m1_s90 += q90;
				m2_s90 += q90 * q90;
				cnt += 1.0;
			}
		}
		// cnt >= 1: this texel is not sky.
		m1_d /= cnt;
		m1_s0 /= cnt;
		m1_s90 /= cnt;
		vec3 g_d = params.clamp_gamma * sqrt(max(m2_d / cnt - m1_d * m1_d, vec3(0.0)));
		vec3 g_s0 = params.clamp_gamma * sqrt(max(m2_s0 / cnt - m1_s0 * m1_s0, vec3(0.0)));
		vec3 g_s90 = params.clamp_gamma * sqrt(max(m2_s90 / cnt - m1_s90 * m1_s90, vec3(0.0)));
		hist_d = clamp(hist_d, m1_d - g_d, m1_d + g_d);
		hist_s0 = clamp(hist_s0, m1_s0 - g_s0, m1_s0 + g_s0);
		hist_s90 = clamp(hist_s90, m1_s90 - g_s90, m1_s90 + g_s90);
		if (texelFetch(normal_roughness_buffer, fp, 0).a > 0.5) {
			max_frames = min(max_frames, params.dynamic_max_frames);
		}
	}
	float n = min(hist_n / wsum * min(wsum, 1.0), max_frames - 1.0) + 1.0;
	float a = 1.0 / n;
	// After the clamp (which measures the raw neighbourhood): a short history smooths this frame.
	apply_spatial(hp, n, cur_d, cur_s0, cur_s90, cur_dir);

	imageStore(out_diffuse, hp, vec4(mix(hist_d, cur_d.rgb, a), cur_d.a));
	imageStore(out_spec_f0, hp, vec4(mix(hist_s0, cur_s0, a), 0.0));
	imageStore(out_spec_f90, hp, vec4(mix(hist_s90, cur_s90, a), n));
	imageStore(out_direction, hp, mix(hist_dir, cur_dir, a));
}
