// 雲層
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_back;

uniform sampler2D u_clouds : filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec3 u_sun;
uniform float u_time;
varying vec3 v_n;

void vertex() {
	v_n = normalize(VERTEX);
}

void fragment() {
	float c = texture(u_clouds, UV + vec2(u_time * 0.0006, 0.0)).r;
	float day = smoothstep(-0.25, 0.45, dot(normalize(v_n), u_sun));
	ALBEDO = vec3(1.0, 0.94, 0.88) * (0.03 + 1.25 * day);
	ALPHA = smoothstep(0.3, 0.95, c) * 0.42;
}
