#[compute]

#version 450

#VERSION_DEFINES

// hyper-games #261 step 2c: spatial filter of the ACCUMULATED half-res lamp lighting
// (many_lights_temporal.glsl output), for texels with little history: new surfaces and moving
// objects (capped at dynamic_max_frames). A 5x5 cross-bilateral mean: Gaussian in texels, view z
// (diffuse.a) within depth_tolerance, normals (the pre-pass normal_roughness at each texel's
// shaded pixel) by pow(N.Nq, normal_power), and each neighbour weighted by its own frame count, so
// converged neighbours on the same surface count more. Mixed in by
// (spatial_frames - n) / (spatial_frames - 1); texels with n >= spatial_frames (and sky) are
// copied. The result is written into the OTHER history buffer, which becomes this frame's history
// (the opaque pass reads it, next frame's temporal pass reprojects it): the filter feeds back.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D normal_roughness_buffer;
layout(set = 0, binding = 1) uniform sampler2D in_diffuse;
layout(set = 0, binding = 2) uniform sampler2D in_spec_f0;
layout(set = 0, binding = 3) uniform sampler2D in_spec_f90;
layout(set = 0, binding = 4) uniform sampler2D in_direction;

layout(rgba16f, set = 0, binding = 5) uniform restrict writeonly image2D out_diffuse;
layout(rgba16f, set = 0, binding = 6) uniform restrict writeonly image2D out_spec_f0;
layout(rgba16f, set = 0, binding = 7) uniform restrict writeonly image2D out_spec_f90;
layout(rgba16f, set = 0, binding = 8) uniform restrict writeonly image2D out_direction;

layout(push_constant, std430) uniform Params {
	ivec2 screen_size;
	ivec2 half_size;
	uint frame;
	float spatial_frames;
	float depth_tolerance;
	float normal_power;
}
params;

// The full-res pixel the shade pass shaded for half-res texel q this frame (same rotation).
ivec2 shaded_pixel(ivec2 q) {
	const uint f4 = params.frame & 3u;
	return min(q * 2 + ivec2(f4 & 1u, f4 >> 1u), params.screen_size - 1);
}

vec3 normal_at(ivec2 q) {
	return normalize(texelFetch(normal_roughness_buffer, shaded_pixel(q), 0).xyz * 2.0 - 1.0);
}

void main() {
	const ivec2 hp = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(hp, params.half_size))) {
		return;
	}

	vec4 cd = texelFetch(in_diffuse, hp, 0);
	vec4 c0 = texelFetch(in_spec_f0, hp, 0);
	vec4 c90 = texelFetch(in_spec_f90, hp, 0);
	vec4 cdir = texelFetch(in_direction, hp, 0);

	float sw = 0.0;
	if (cd.a != 0.0 && params.spatial_frames > 1.0) {
		sw = clamp((params.spatial_frames - c90.a) / (params.spatial_frames - 1.0), 0.0, 1.0);
	}
	if (sw <= 0.0) {
		imageStore(out_diffuse, hp, cd);
		imageStore(out_spec_f0, hp, c0);
		imageStore(out_spec_f90, hp, c90);
		imageStore(out_direction, hp, cdir);
		return;
	}

	const vec3 N = normal_at(hp);
	const float cz = cd.a;
	const float tol = max(abs(cz) * params.depth_tolerance, 0.01);

	vec3 d = vec3(0.0);
	vec3 s0 = vec3(0.0);
	vec3 s90 = vec3(0.0);
	vec4 dir = vec4(0.0);
	float ws = 0.0;
	for (int y = -2; y <= 2; y++) {
		for (int x = -2; x <= 2; x++) {
			ivec2 q = hp + ivec2(x, y);
			if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, params.half_size))) {
				continue;
			}
			vec4 qd = texelFetch(in_diffuse, q, 0);
			if (qd.a == 0.0) {
				continue; // sky
			}
			float w = max(0.0, 1.0 - abs(qd.a - cz) / tol);
			if (w <= 0.0) {
				continue;
			}
			if (x != 0 || y != 0) {
				w *= pow(max(dot(N, normal_at(q)), 0.0), params.normal_power);
				if (w <= 1e-4) {
					continue;
				}
			}
			vec4 q90 = texelFetch(in_spec_f90, q, 0);
			// Gaussian (sigma 1.5 texels) x the neighbour's own frame count.
			w *= exp(-float(x * x + y * y) / 4.5) * max(q90.a, 1.0);
			d += qd.rgb * w;
			s0 += texelFetch(in_spec_f0, q, 0).rgb * w;
			s90 += q90.rgb * w;
			dir += texelFetch(in_direction, q, 0) * w;
			ws += w;
		}
	}
	// ws > 0: the centre always passes (depth difference 0, no normal test).
	d /= ws;
	s0 /= ws;
	s90 /= ws;
	dir /= ws;

	imageStore(out_diffuse, hp, vec4(mix(cd.rgb, d, sw), cz));
	imageStore(out_spec_f0, hp, vec4(mix(c0.rgb, s0, sw), c0.a));
	imageStore(out_spec_f90, hp, vec4(mix(c90.rgb, s90, sw), c90.a));
	imageStore(out_direction, hp, mix(cdir, dir, sw));
}
