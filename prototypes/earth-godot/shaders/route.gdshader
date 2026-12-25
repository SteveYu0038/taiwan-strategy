// 航線：沿線流動的光
shader_type spatial;
render_mode unshaded, blend_add, depth_draw_never, cull_back;

uniform vec3 u_color;
uniform float u_time;
uniform float u_repeat;
uniform float u_phase;

void fragment() {
	float f = fract(UV.x * u_repeat - u_time * 0.25 + u_phase);
	float pulse = smoothstep(0.0, 0.1, f) * smoothstep(0.55, 0.1, f);
	float ends = smoothstep(0.0, 0.03, UV.x) * smoothstep(1.0, 0.97, UV.x);
	ALBEDO = u_color * (0.3 + 1.5 * pulse) * ends;
}
