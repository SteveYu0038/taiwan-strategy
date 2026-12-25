// 穿雲轉場用的雲幕：蓋滿整個畫面
shader_type spatial;
render_mode unshaded, blend_mix, depth_test_disabled, depth_draw_never, cull_disabled, skip_vertex_transform;

uniform sampler2D u_clouds : filter_linear_mipmap, repeat_enable;
uniform float u_fade;
uniform float u_time;

void vertex() {
	POSITION = vec4(VERTEX.xy, 1.0, 1.0);
}

void fragment() {
	float c = texture(u_clouds, vec2(UV.x * 0.25 + u_time * 0.02, 0.2 + 0.5 * UV.y)).r;
	float d = texture(u_clouds, vec2(UV.x * 0.12 - u_time * 0.013, 0.86 + 0.24 * UV.y)).r;
	float a = u_fade * clamp(0.55 + 0.9 * (c * 0.6 + d * 0.4), 0.0, 1.0);
	ALBEDO = vec3(0.9, 0.92, 0.96) * 1.1;
	ALPHA = a * smoothstep(0.0, 0.35, u_fade + c * 0.3);
}
