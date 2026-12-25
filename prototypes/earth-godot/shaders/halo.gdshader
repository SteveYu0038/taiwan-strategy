// 大氣光暈：畫在比地球大的球的內側，用加法疊上去
shader_type spatial;
render_mode unshaded, blend_add, depth_draw_never, cull_front;

uniform vec3 u_sun;
uniform float u_radius;
varying vec3 v_w;

void vertex() {
	v_w = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	// 視線離地心最近的距離，決定光暈的強弱
	vec3 cam = CAMERA_POSITION_WORLD;
	vec3 dir = normalize(v_w - cam);
	float closest = length(cross(cam, dir));
	float a = clamp((closest - 1.0) / (u_radius - 1.0), 0.0, 1.0);
	vec3 p = cam - dir * dot(cam, dir);
	float sun_side = smoothstep(-0.5, 0.5, dot(normalize(p), u_sun));
	ALBEDO = vec3(0.25, 0.52, 1.0) * pow(1.0 - a, 4.0) * (0.12 + 1.1 * sun_side);
}
